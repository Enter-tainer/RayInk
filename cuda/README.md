# Optional CUDA Acceleration (Generator & Verifier)

RayInk supports optional NVIDIA CUDA acceleration for both **disc image generation** (`gpugen`) and **full-disc verification** (`vgpu`). On an RTX 3060 Ti vs. a 16-thread Zen 3 CPU:

- **Generation (`rayink generate --gpu`)**: ~325 clusters/s steady-state (~3.1× speedup) with exact in-block trellis (`0/16` drive-variant bit differences).
- **Verification (`rayink verify --gpu`)**: 1,474 clusters/s (4.3× speedup: 4.2 min vs. 18.1 min).

---

## 1. CUDA Generator (`gpugen.cu`)

Each cluster is designed independently from `LockSpec::canon()` across a 3-stage double-buffered pipeline:

- **CPU Warmup & Target Prep (`core/src/bin/gpugen.rs`)**: Populates the shared monochrome block memo table across spaced clusters on CPU, uploads it to VRAM, and prepares per-block phase targets & BIS bytes via Rayon.
- **GPU Solver (`cuda/gpugen.cu`)**:
  - `memo_span_kernel`: Warp-per-cluster lookup against an open-addressed read-only VRAM memo table and shared-memory Top-24 merge (~2,320 clusters/s on 93.7% of blocks).
  - `direct_bis_kernel`: Shared-memory 234-state Pull-DP with 9-group source-state collapse, parallel traceback, and inline robustness repair for non-zero BIS & boundary blocks (`beam_in = 0.0`).
  - `traceback_pack_kernel`: Walks the per-cluster arena backwards and packs `431 × 152` LDC bytes.
- **Fast Serial `Finisher`**: Overlaps parallel baseline ECC (`solve_user` + `ecc_cluster`) on CPU threads with a cached 20-byte bridge, GF(2) delta ECC (`apply_bridge_delta` updating only the 5 touched sectors), and an allocation-free codeword-step tail modulator.

Exported C ABI symbols: `ri_gpugen_init`, `ri_gpugen_upload_memo`, `ri_gpugen_design_batch`.

---

## 2. CUDA Verifier (`vverify.cu`)

Each Blu-ray cluster (64 KiB user data → 496 ECC frames → 1.9M channel bits) is verified independently given its starting channel state from `<image>.states`:

- **CPU producer (`core/src/bin/vgpu.rs`)**: Reads batches of clusters (default 8192), computes ECC rows and per-block target phases in parallel via Rayon, and feeds a double-buffered queue (`sync_channel(1)`).
- **GPU consumer (`cuda/vverify.cu` + `cuda/vpp_dev.h`)**:
  - `vverify_kernel`: 17PP modulation with greedy DC control, coherent grating amplitude measurement, RDS/run-length statistics, and polar preview map accumulation.
  - `vverify_variants_kernel`: Checks all 16 greedy DC drive variants on sampled clusters.
  - Exported C ABI symbols: `ri_gpu_acc_reset`, `ri_gpu_acc_finish`, `ri_gpu_verify_batch`.

---

## Build

Adjust `-arch=sm_XX` to match your GPU compute capability (e.g., `sm_86` for RTX 30xx, `sm_89` for RTX 40xx, `sm_75` for RTX 20xx).

### Windows (MSVC + CUDA Toolkit)

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
mkdir out 2>nul
nvcc -O3 -arch=sm_86 -shared -Xcompiler /MD cuda\vverify.cu -o out\rayink_cuda.dll
nvcc -O3 -arch=sm_86 -shared -Xcompiler /MD cuda\gpugen.cu -o out\rayink_gpugen.dll
```

### Linux (GCC + CUDA Toolkit)

```bash
mkdir -p out
nvcc -O3 -arch=sm_86 --shared -Xcompiler -fPIC cuda/vverify.cu -o out/librayink_cuda.so
nvcc -O3 -arch=sm_86 --shared -Xcompiler -fPIC cuda/gpugen.cu -o out/librayink_gpugen.so
```

---

## Usage

After building the Rust workspace (`cargo build --release --manifest-path core/Cargo.toml`):

```bash
# Generate with CUDA acceleration
rayink generate --image pic.png --out out/art.img --gpu

# Verify with CUDA acceleration
rayink verify --job out/art.img.job.json --gpu
```

Or invoke the binaries directly:

```bash
# Windows
core\target\release\gpugen.exe out\art.img.job.json --dll out\rayink_gpugen.dll --batch 1024
core\target\release\vgpu.exe out\art.img.job.json --dll out\rayink_cuda.dll --batch 8192

# Linux
core/target/release/gpugen out/art.img.job.json --dll out/librayink_gpugen.so --batch 1024
core/target/release/vgpu out/art.img.job.json --dll out/librayink_cuda.so --batch 8192
```

Set `RAYINK_GTIME=1` to print per-stage kernel timings to stderr.
