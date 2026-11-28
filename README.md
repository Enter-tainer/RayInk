<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/rayink-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/rayink-banner-light.svg" />
    <img src="docs/assets/rayink-banner-light.svg" alt="RayInk" width="100%" />
  </picture>
</p>

<p align="center">
  <em>Paint full-color diffraction artwork onto standard Blu-ray discs using ordinary user data.</em>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  <img src="docs/assets/art_target.png" width="46%" alt="Target artwork" />
  <img src="docs/assets/art_preview.png" width="46%" alt="Simulated Blu-ray burn preview" />
</p>
<p align="center">
  <em>Left: target sRGB artwork. Right: independent full-disc burn simulation reconstructed solely from the generated raw user-data image (BD-RE, 369,568 clusters).</em>
</p>

<p align="center">
  <img src="docs/assets/art_photo.jpg" width="72%" alt="Real photograph of a physically burned BD-RE disc" />
</p>
<p align="center">
  <em>Real photograph of the physically burned BD-RE disc showing the two opposite bright diffraction sectors visible at a fixed viewing angle.</em>
</p>

RayInk synthesizes a standard Blu-ray user-data image (64 KiB per cluster, starting at LBA 0) so that when an ordinary BD-R / BD-RE writer applies the standard Blu-ray channel pipeline—EDC, scrambling, LDC/BIS Reed-Solomon ECC, interleaving, frame sync, greedy DC control, 17PP modulation, and NRZI—the resulting marks form phase-controlled tangential diffraction gratings. Different grating periods diffract red, green, blue, and UV-dark light at the same viewing angle, reproducing full-color sRGB images via track-by-track area mixing.

---

## Key Features

- **100% Standard User Data**: No modified drive firmware or custom writing hardware—burn the generated `.img` raw from LBA 0 on a standard Blu-ray writer.
- **Wide Color Gamut & Contrast**: **99.96% sRGB** chromaticity coverage and **31.5 : 1** white-to-dark contrast at `K = 0.60` (620 / 535 / 458 nm primaries + 313 nm UV-dark pattern).
- **DC-Locked & Drive-Robust**: Locks the drive's greedy DC control bits (`--gm 3`), achieving ~94.8% of the ideal binary grating bound (`2/π`) while remaining bit-identical across all 8 block-end greedy DC drive variants (and within `~10⁻⁶` across all 16 variants including peak/sum-of-squares).
- **Speckle-Suppressed Phase Diversity**: Tangential phase diversity (`--radial free --block-jitter 1 --block-group 4`, verified on real BD-RE burns) produces fine isotropic grain under point-like light sources without requiring track-to-track phase alignment or knowing the drive's exact DC algorithm.
- **Fast Rust Solver + Optional CUDA Acceleration**:
  - Full 25 GB disc generation (381,856 clusters): **~45–53 min** lossless on 16 CPU threads (~350 MB RAM, or **~2.7×** steady-state with `--bis-suffix`), and **~3.1×–4.7× faster** steady-state with optional CUDA generation (`--gpu`, optionally adding `--gpu-bis-suffix`).
  - Independent full-disc burn verifier (reads only the final user-data image): **~18.1 min** on CPU, or **~4.2 min (4.3×)** with optional CUDA acceleration.
- **Diagnostic & Tuning Helpers**: Built-in ring test cards (`rayink card`), optional residual twist fine-tuning (`rayink twist`) on top of [DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio) geometry calibration, and RAW color-calibration charts (`rayink calchart` + `tools/fit_profile.py`).

---

## Quick Start

### Prerequisites

- **Rust** toolchain (`cargo`, stable)
- **Python 3.10+** (`numpy`, `pillow`)
- **[DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio)** — **required** for calibrating the spiral geometry of your target disc batch (and optionally for raw BD-RE writing)
- *(Optional)* NVIDIA CUDA Toolkit (`nvcc`) for GPU-accelerated generation and verification

### 1. Build & Install

With Nix flakes enabled (Linux or Apple Silicon macOS), run `nix build` and use `./result/bin/rayink` for the commands below. The package includes the Python CLI and its compiled Rust core.

```bash
# Build the Rust solver & shared library
cargo build --release --manifest-path core/Cargo.toml

# Create a virtual environment and install RayInk
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Or on Linux/macOS with `make`:

```bash
make venv build
```

### 2. Calibrate Disc Geometry with DiscImageStudio (Required for 2D Artwork)

RayInk does **not** include a standalone full spiral calibrator. Do not burn 2D artwork using RayInk's nominal defaults or another disc batch's example parameters—2D images require `~10⁻⁷` spiral accuracy (a `1 µm` error in `r₀` twists the outer rim by ~1.8 turns).

1. Use **[DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio)** to calibrate your target disc batch (or select and verify a matching preset for your exact disc stamper).
2. Read the calibrated geometry parameters from DiscImageStudio:
   - `innerRadiusMm`, `outerRadiusMm`, `totalSectors`
   - *(Optional)* cubic track-pitch coefficients: `pitchLinear`, `pitchQuadratic`, `pitchCubic`
3. Format them for RayInk's `--inner-outer` flag as `<IN>,<OUT>,<SECTORS>` (or `<IN>,<OUT>,<SECTORS>,<C1>,<C2>,<C3>`).

See [`docs/burning-guide.md`](docs/burning-guide.md) for the full geometry calibration and media-layout guide.

### 3. Preview & Generate a Disc Image

Pass your calibrated `--inner-outer` geometry from Step 2 along with `--media` (`bd-r` or `bd-re`) to every preview and generation command:

```bash
# (Optional) Inspect / calibrate the default diffraction palette
rayink palette

# Fast pre-generation preview: framing, predicted colors, gamut clipping, viewing-angle dispersion & dark arcs
rayink preview --image pic.png --out out/preview.png \
    --media bd-re \
    --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]

# Generate a full-disc BD-R image (unformatted, no spare area, LBA 0 = PSN 0x100000)
rayink generate --image pic.png --out out/art.img \
    --media bd-r \
    --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]

# Generate a BD-RE image (default spare area, LBA 0 = PSN 0x120000)
rayink generate --image pic.png --out out/art.img \
    --media bd-re \
    --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]
```

Replace `<IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]` with the values calibrated in Step 2 (for example, `24.6025323062103,58.246001370414724,12219392` for a specific calibrated disc batch).

### 4. Verify & Burn Raw

```bash
# Independently simulate the burn and render out/art.img.preview.png
rayink verify --job out/art.img.job.json

# With optional CUDA verifier (see cuda/README.md to build rayink_cuda.dll / librayink_cuda.so)
rayink verify --job out/art.img.job.json --gpu
```

Burn `out/art.img` **raw starting at LBA 0** (no filesystem) with the exact `LBA 0 ↔ PSN` layout matching `--media`. See [`docs/burning-guide.md`](docs/burning-guide.md) before burning your first physical disc.

---

## CLI Overview

| Command | Purpose |
|---|---|
| `rayink preview` | Fast pre-generation preview of disc layout, palette/gamut prediction, dark-arc guides, and viewing-angle dispersion |
| `rayink generate` | Render an image (`--image`) or built-in test card (`--testcard` / `--radial-testcard`) to a raw user-data `.img` |
| `rayink verify` | Independently re-encode the generated `.img`, check 16 drive variants, and output simulated burn previews |
| `rayink palette` | Calibrate and print the diffraction palette (amplitudes, gamut coverage, contrast) |
| `rayink card` | Generate a multi-band diagnostic ring test card with 5 geometry index rings (`--kind default` or `red`) |
| `rayink calchart` | Generate a 47-band color-calibration chart (known area fractions + ColorChecker Classic patches) |
| `rayink twist` | Fit spiral geometry corrections from index-ring spoke rotations measured on a burnt test card |

---

## Documentation

- [**Burning & Geometry Calibration Guide**](docs/burning-guide.md) — [DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio) geometry calibration, `--inner-outer` generation, raw BD-R / BD-RE burning, optional `rayink twist` fine-tuning, and viewing tips.
- [**How RayInk Works**](docs/how-it-works.md) — Blu-ray channel controllability, DC lock, Viterbi trellis, tangential phase diversity, and color synthesis.
- [**Color Calibration**](docs/color-calibration.md) — Linear area-mixing model, angle/illuminant tolerances, and RAW photography workflow.
- [**Blu-ray Physical Format Reference**](docs/bd-format.md) — Public patent sources, verbatim excerpts, and programmatic invariant checks.
- [**Performance & CUDA Acceleration**](docs/performance.md) — CPU solver optimizations, profiling (`RAYINK_PROF=1`), and CUDA verifier benchmarks (`cuda/README.md`).

---

## Known Limitations & Honest Notes

RayInk's channel model and defaults have been validated across full-disc simulations and physical test burns, with the following boundaries:

1. **Single-layer discs only (HTL BD-R & BD-RE tested)**: Currently supports only single-layer (25 GB) Blu-ray discs. Physical burns have been tested on **HTL BD-R** and **BD-RE**; **LTH BD-R** has not been tested.
2. **Exact `LBA 0 ↔ PSN` required**: Because scrambling and BIS addresses depend on PSN, writing the image with a filesystem header or mismatched spare-area layout scrambles all gratings into noise.
3. **High sensitivity to spiral geometry**: For 2D artwork, `r₀ / track_pitch` and `cb / track_pitch` must be accurate to `~10⁻⁷` (a 1 µm `r₀` error twists the outer rim by 1.8 turns). RayInk does not include a standalone full spiral calibrator: initial spiral calibration **must** be performed with **[DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio)** and passed via `--inner-outer` (with `rayink twist` only for small residual fine-tuning). Concentric ring test cards are unaffected.
4. **Viewing angle & azimuthal hue shift**: Tangential gratings satisfy `λ = K · Λ · cos(d)`. Design colors appear in two opposite bright sectors around the plane of incidence and shift smoothly toward blue away from those sectors; rotate the disc to view the full picture.
5. **Faint dark arcs at integer-cluster radii**: At `r ≈ 34.22, 45.63, 57.04 mm` (circumference = 3, 4, 5 cluster lengths), uncontrollable LDC parity frames align into narrow (~0.06 mm) dark arcs. This is inherent to the Blu-ray ECC layout.

---

## Development & Testing

```bash
# Run full test suite (Rust vs pure-Python reference, 16-variant robustness, geometry, optics, cards)
pytest

# Check formatting and lint
cargo fmt --manifest-path core/Cargo.toml --check
ruff check rayink tests tools
```

---

## Acknowledgments

- [@zzh1996](https://github.com/zzh1996) for generously supporting the project with AI reasoning model resources and helping run key research and development tasks.
- Public Blu-ray format documentation from US patents (US 6,496,541; US 7,065,030; US 7,321,320; US 7,542,393; US 7,555,698; US 7,607,074; US 7,836,375; US 2010/0214898) and the BDA White Paper.
- [redumper](https://github.com/superg/redumper) for real-disc verification of Blu-ray scrambling and EDC.
- **[DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio)**, which inspired this project in the first place, and provided the spiral geometry calibration presets and raw BD-RE writing workflow that most of our physical disc parameters rely on.
- Collaborators who performed physical BD-RE test burns and optical inspection.

## License

Licensed under the [MIT License](LICENSE).
