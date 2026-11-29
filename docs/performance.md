# Performance Benchmarks & Acceleration

RayInk is engineered to generate and verify full 25 GB Blu-ray images (381,856 clusters on BD-R; 369,568 clusters on BD-RE) on a single workstation with modest memory usage (~350 MB RSS).

---

## 1. End-to-End Benchmarks

Measured on a 16-thread AMD Zen 3 workstation (`--threads 16`) with an NVIDIA RTX 3060 Ti (optional CUDA verifier):

| Workload | Clusters / Size | Wall Time | Throughput | Memory (RSS) |
|---|---:|---:|---:|---:|
| **Full-disc generation (CPU baseline)** (`rayink generate`) | 381,856 (25.0 GB) | **53.5 min** (3210 s) | **119.2 clusters/s** | ~350 MB |
| **2,048-cluster artwork generation (CPU, 16T lossless)** | 2,048 | **18.4 s** *(was 19.7 s)* | **111.3 clusters/s** *(was 104.0)* | ~350 MB |
| **2,048-cluster artwork generation (CPU + BIS suffix)** (`--bis-suffix`) | 2,048 | **11.42 s** *(incl. cold warmup)* | **179.5 clusters/s** (**~245 c/s** steady-state, **~2.4×**) | ~450 MB |
| **2,048-cluster artwork generation (CUDA)** (`--gpu`) | 2,048 | **8.22 s** pipeline (+2.74 s warmup) | **249.3 clusters/s** (**~366 c/s** steady-state, **~3.5×**) | ~2.7 GB VRAM |
| **2,048-cluster artwork generation (CUDA + BIS suffix)** (`--gpu --gpu-bis-suffix`) | 2,048 | **6.18 s** pipeline (+2.67 s warmup, +0.35 s suffix) | **331.5 clusters/s** (**~517 c/s** steady-state, **~5.0×**) | ~2.8 GB VRAM |
| **Full-disc verification (CPU)** (`rayink verify`) | 369,568 (22.56 GiB) | **18.1 min** (1084 s) | **341 clusters/s** | ~250 MB |
| **Full-disc verification (CUDA)** (`rayink verify --gpu`) | 369,568 (22.56 GiB) | **4.2 min** (250.7 s) | **1474 clusters/s** (**4.3×**) | ~1.2 GB VRAM |

Generation scales linearly with cluster count: rendering a smaller radial band (e.g., `--r-out 30`, ~44k clusters) takes ~6–7 minutes.

---

## 2. CPU Solver Architecture & Optimizations

The Rust solver (`core/src/block.rs`, `core/src/plan.rs`, `core/src/gen.rs`) achieves ~2.6× speedup over the initial implementation while producing **bit-identical** output:

1. **Precomputed 17PP Transition Tables**: All 128 parser state classes `(prev, level, a, need, fl)` and RDS bound checks are precomputed into bitmasks (`CLASSMASK`, `W_BASE`, `W_END`). Each Viterbi state transition reduces to a bitmask intersection and table lookup (~8–10 instructions).
2. **L1-Resident Compact `BlockSolver` & Generation-Stamped `EndDedup`**: Folds `rds_max <= 12` DP states into 26 reachable classes × 13 parity-locked RDS entries (`338` states/layer, ~21 KiB 8-slot ring fitting in L1d) with a 1,024-slot generation-stamped end-state dedup table (automatically falling back to the wide `2¹⁴` solver for `rds_max > 12` bridge blocks).
3. **Thread-Local Read-Through `Arc<[Trans]>` Memo Cache**: Stores compact `Arc<[Trans]>` slices in 256 sharded `RwLock` maps and mirrors hits into each worker thread's private map so hot blocks run completely lock-free.
4. **Exact Descending Early-Break & Parallel Finisher Prep**: Direct-solve endpoints sort descending and stop at `b_clean - beam` (skipping dead repairs), `sin_cos` angle-addition recurrence fills phase cosines without per-bit `cos()` calls, and worker threads run `solve_user` + `ecc_cluster` in parallel before passing to `Finisher::finish_prepared` (exact frame-0 bridge in lossless mode or 16-bin phase-aware cached bridge with `--bis-suffix`, `apply_bridge_delta`, and allocation-free `pp17::modulate_tail_fast`, with zero coherent-amplitude loss).
5. **Opt-In CPU BIS Suffix Memo (`rayink generate --bis-suffix` / `rayink-core gen --bis-suffix`)**: Off by default. Lazily builds & shares split-layer (`L_split ∈ {9, 7, 6}`) top-8 suffix tables (`BisSuffixTable`) across threads so non-zero BIS blocks solve only a 6–9 layer prefix (`solve` time drops `154.3 s -> 45.6 s` CPU-sum, yielding **~245 c/s** steady-state / **179.5 c/s** incl. cold warmup on 16 threads with `0/16` variant bit differences and `amp_coherent` within `≤ 0.10%` of lossless CPU), falling back to exact 23-layer DP for repairs or unsupported blocks.
6. **Speculative Parallel Cluster Finishing**: On high-core-count machines (enabled automatically at `>= 48` threads, or configurable via `--finish-mode auto|serial|parallel`, `--finish-chain`, and `--batch-clusters`), worker threads also finish independent prepared cluster chains in parallel starting from the nominal channel state. The ordered writer verifies all four components of each candidate's incoming channel state against the actual state from the preceding cluster and recomputes only mismatched prefixes, guaranteeing bit-identical images and state sidecars.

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
- **Refactored 3-Stage `Finisher`**: Overlaps GPU batch solving with parallel CPU baseline ECC (`solve_user` + `ecc_cluster`), then runs a serial finisher with a 16-bin phase-aware cached 20-byte frame-0 bridge, GF(2) delta ECC (`apply_bridge_delta`, touching only 5 sectors), and an allocation-free codeword-step tail modulator.

### CUDA Verifier (`rayink verify --gpu` / `vgpu`)

Unlike generation, **verification** is embarrassingly parallel across clusters: every cluster is verified independently from its starting channel state recorded in `<image>.states`.

- **CPU producer (`core/src/bin/vgpu.rs`)**: Reads 8192-cluster batches, computes ECC rows and per-block target phases in parallel via Rayon, and overlaps preparation with GPU execution via a double-buffered channel.
- **GPU consumer (`cuda/vverify.cu`)**: Runs two separate kernels (`vverify_kernel` for 17PP encoding + coherent amplitude + RDS/run-length stats + polar preview accumulation, and `vverify_variants_kernel` for the 16 greedy DC drive variants).
- **Accuracy**: Matches CPU verification on chain breaks (0), RDS range, run-length histogram, and all 16 variant bit counts; coherent amplitudes agree within `≤ 2 × 10⁻⁶` (f32 accumulation).

See [`cuda/README.md`](../cuda/README.md) for Windows and Linux `nvcc` build instructions.
