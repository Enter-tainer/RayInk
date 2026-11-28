# Performance Benchmarks & Acceleration

RayInk is engineered to generate and verify full 25 GB Blu-ray images (381,856 clusters on BD-R; 369,568 clusters on BD-RE) on a single workstation with modest memory usage (~350 MB RSS).

---

## 1. End-to-End Benchmarks

Measured on a 16-thread AMD Zen 3 workstation (`--threads 16`) with an NVIDIA RTX 3060 Ti (optional CUDA verifier):

| Workload | Clusters / Size | Wall Time | Throughput | Memory (RSS) |
|---|---:|---:|---:|---:|
| **Full-disc generation (CPU)** (`rayink generate`) | 381,856 (25.0 GB) | **53.5 min** (3210 s) | **119.2 clusters/s** | ~350 MB |
| **2,048-cluster artwork generation (CPU, 16T)** | 2,048 | **19.7 s** | **104.0 clusters/s** | ~350 MB |
| **2,048-cluster artwork generation (CUDA)** (`--gpu`) | 2,048 | **7.79 s** pipeline (+2.86 s warmup) | **263.0 clusters/s** (**~326 c/s** steady-state, **~3.1×**) | ~2.7 GB VRAM |
| **2,048-cluster artwork generation (CUDA + BIS suffix)** (`--gpu --gpu-bis-suffix`) | 2,048 | **5.71 s** pipeline (+2.92 s warmup, +0.31 s suffix) | **358.5 clusters/s** (**~490 c/s** steady-state, **4.7×**) | ~2.8 GB VRAM |
| **Full-disc verification (CPU)** (`rayink verify`) | 369,568 (22.56 GiB) | **18.1 min** (1084 s) | **341 clusters/s** | ~250 MB |
| **Full-disc verification (CUDA)** (`rayink verify --gpu`) | 369,568 (22.56 GiB) | **4.2 min** (250.7 s) | **1474 clusters/s** (**4.3×**) | ~1.2 GB VRAM |

Generation scales linearly with cluster count: rendering a smaller radial band (e.g., `--r-out 30`, ~44k clusters) takes ~6–7 minutes.

---

## 2. CPU Solver Architecture & Optimizations

The Rust solver (`core/src/block.rs`, `core/src/plan.rs`, `core/src/gen.rs`) achieves ~2.6× speedup over the initial implementation while producing **bit-identical** output:

1. **Precomputed 17PP Transition Tables**: All 128 parser state classes `(prev, level, a, need, fl)` and RDS bound checks are precomputed into bitmasks (`CLASSMASK`, `W_BASE`, `W_END`). Each Viterbi state transition reduces to a bitmask intersection and table lookup (~8–10 instructions).
2. **Compact 8-byte DP Cells**: Score and backpointer are packed into a single 8-byte `Cell` to minimize cache-line traffic.
3. **Sharded Memoization Cache**: Monochrome block transfers are memoized by `(period_bin, phase_bin, block_kind, start_state)` using multiplicative hashing and per-block read locks. On memo hits, transitions are merged directly into the next boundary layer without intermediate allocations.
4. **Arena-Allocated Boundary Sets**: Per-cluster boundary layers reuse a single contiguous arena and a 1024-slot open-addressed deduplication table with generation stamps.
5. **Batched Producer-Consumer Pipeline**: Worker threads design batches of 256 clusters in parallel (~95% 16-thread utilization) while a dedicated finisher thread runs the 4-block inter-cluster bridge, ECC, and modulation.

### Profiling Breakdown (`RAYINK_PROF=1`)

Set `RAYINK_PROF=1` to print per-stage timings to stderr during generation or verification:

```bash
RAYINK_PROF=1 core/target/release/rayink-core gen out/art.img.job.json
```

Typical CPU time breakdown during generation:
- Intra-block Viterbi DP (`solve`): ~63%
- Memoization lookup & boundary merge: ~17%
- Direct-solve endpoint enumeration (`path` + `fail_mask`): ~10%
- Serial finishing (bridge, ECC, modulation): ~4%

### Speed vs. Quality Knobs

Default solver parameters (`keep = 24`, `tkeep = 12`, `beam_in = 5.0`, `g_m = 3`) are chosen to preserve zero bit differences across all 8 block-end greedy DC variants and near-optimal diffraction amplitude. Lowering `beam_in` below `5.0` introduces non-robust DC decisions and is not recommended.

---

## 3. Optional CUDA Generation & Verification Accelerators

### CUDA Generator (`rayink generate --gpu` / `gpugen`)

To accelerate image generation on an NVIDIA GPU (`rds_max <= 12`, `keep <= 24`), `core/src/bin/gpugen.rs` and `cuda/gpugen.cu` restructure `plan_range` and `Finisher` for GPU execution:

- **Spaced Warmup & Read-Only VRAM Memo Table**: Warms up 256 spaced clusters on CPU (~134k entries, ~32 MB VRAM) and runs `memo_span_kernel` with 1 warp per cluster and shared-memory Top-24 merging (~2,320 clusters/s across the 93.7% memo-hit blocks; ~0.14% miss fallback).
- **234-State Shared-Memory Pull-DP (`direct_bis_kernel`)**: Folds the 17PP parser state space down to 18 reachable classes × 13 parity-locked RDS values (`234` states/layer) with 9-group source-state max collapse, running exact in-block trellis (`beam_in = 0.0`) with parallel traceback and `b_clean - beam` filtered inline robustness repair (`0` differing bits across all 16 drive variants on 2,048 real-artwork clusters).
- **Opt-In BIS Suffix Memo (`--bis-suffix` / `--gpu-bis-suffix`)**: Off by default. Precomputes an SoA suffix table (`SuffixKey` + `SuffixPayload`, `0.31 s` once for 4 period bins) after the BIS byte's last fixed bit (`L_split ∈ {9, 7, 6}`), trimming BIS Pull-DP from 23 layers to a 6–9 layer prefix (`direct_bis_kernel` drops from `2,448 ms` to `1,482 ms` per 1024 clusters; extrapolated 25 GB disc drops from `24.5 min` to `18.3 min`, `0/16` variant bit diffs, and `amp_coherent` within `≤ 0.10%` of default GPU), with automatic fallback to exact 23-layer DP whenever uncached or unrepaired.
- **Refactored 3-Stage `Finisher` (~856 clusters/s)**: Overlaps GPU batch solving with parallel CPU baseline ECC (`solve_user` + `ecc_cluster`), then runs a serial finisher with a cached 20-byte frame-0 bridge, GF(2) delta ECC (`apply_bridge_delta`, touching only 5 sectors), and an allocation-free codeword-step tail modulator.

### CUDA Verifier (`rayink verify --gpu` / `vgpu`)

Unlike generation, **verification** is embarrassingly parallel across clusters: every cluster is verified independently from its starting channel state recorded in `<image>.states`.

- **CPU producer (`core/src/bin/vgpu.rs`)**: Reads 8192-cluster batches, computes ECC rows and per-block target phases in parallel via Rayon, and overlaps preparation with GPU execution via a double-buffered channel.
- **GPU consumer (`cuda/vverify.cu`)**: Runs two separate kernels (`vverify_kernel` for 17PP encoding + coherent amplitude + RDS/run-length stats + polar preview accumulation, and `vverify_variants_kernel` for the 16 greedy DC drive variants).
- **Accuracy**: Matches CPU verification on chain breaks (0), RDS range, run-length histogram, and all 16 variant bit counts; coherent amplitudes agree within `≤ 2 × 10⁻⁶` (f32 accumulation).

See [`cuda/README.md`](../cuda/README.md) for Windows and Linux `nvcc` build instructions.
