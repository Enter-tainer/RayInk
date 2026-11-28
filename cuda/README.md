# Optional CUDA Verification Accelerator

RayInk's full-disc verification can be accelerated ~4.3× using an NVIDIA GPU (4.2 min vs 18.1 min on CPU for a full 22.56 GiB BD-RE image on an RTX 3060 Ti).

## Architecture

Each Blu-ray cluster (64 KiB user data → 496 ECC frames → 1.9M channel bits) is verified independently given its starting channel state from `<image>.states`:

- **CPU producer (`core/src/bin/vgpu.rs`)**: Reads batches of clusters (default 8192), computes ECC rows and per-block target phases in parallel via Rayon, and feeds a double-buffered queue (`sync_channel(1)`).
- **GPU consumer (`cuda/vverify.cu` + `cuda/vpp_dev.h`)**:
  - `vverify_kernel`: 17PP modulation with greedy DC control, coherent grating amplitude measurement, RDS/run-length statistics, and polar preview map accumulation.
  - `vverify_variants_kernel`: Checks all 16 greedy DC drive variants on sampled clusters.
  - Exported C ABI symbols: `ri_gpu_acc_reset`, `ri_gpu_acc_finish`, `ri_gpu_verify_batch`.

## Build

Adjust `-arch=sm_XX` to match your GPU compute capability (e.g., `sm_86` for RTX 30xx, `sm_89` for RTX 40xx, `sm_75` for RTX 20xx).

### Windows (MSVC + CUDA Toolkit)

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
mkdir out 2>nul
nvcc -O3 -arch=sm_86 -shared -Xcompiler /MD cuda\vverify.cu -o out\rayink_cuda.dll
```

### Linux (GCC + CUDA Toolkit)

```bash
mkdir -p out
nvcc -O3 -arch=sm_86 --shared -Xcompiler -fPIC cuda/vverify.cu -o out/librayink_cuda.so
```

## Usage

After building `rayink-core` (`cargo build --release --manifest-path core/Cargo.toml`):

```bash
rayink verify --job out/art.img.job.json --gpu
```

Or invoke `vgpu` directly:

```bash
# Windows
core\target\release\vgpu.exe out\art.img.job.json --dll out\rayink_cuda.dll --batch 8192

# Linux
core/target/release/vgpu out/art.img.job.json --dll out/librayink_cuda.so --batch 8192
```

Set `RAYINK_GTIME=1` to print per-batch kernel timings to stderr.
