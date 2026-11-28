# Real-Disc Burning, Geometry Calibration & Color Guide

This guide covers burning RayInk images to physical single-layer (25 GB) HTL BD-R / BD-RE discs (LTH BD-R is untested), importing spiral geometry presets from DiscImageStudio (with optional twist fine-tuning via `rayink twist`), and viewing the finished artwork.

---

## 1. Raw Burning Requirements (Critical)

A RayInk `.img` file is **raw user data starting at LBA 0**—it has **no filesystem** (no UDF/ISO9660).

1. **Write raw sectors from LBA 0**: Never let the OS or burning tool wrap the image in a filesystem or shift the starting LBA.
2. **Match `LBA 0 ↔ PSN` exactly**: The Blu-ray scrambler seed and BIS addresses depend on the Physical Sector Number (PSN) of each cluster. If the disc's LBA 0 PSN differs from the value used during generation, every designed frame scrambles into random noise (diffraction power drops from 0.73 to < 0.01).

| Media | `--media` | Default `LBA 0` PSN | User Area | Burning Notes |
|---|---|---|---|---|
| **BD-R (25 GB, unformatted / no spare area)** | `bd-r` | `0x100000` | 381,856 clusters (12,219,392 sectors) | Keep blank BD-R **unformatted** (no spare area). Tools like `cdrskin` / `xorrecord` (libburn) write unformatted BD-R; note that `growisofs` pre-formats a 256 MB spare area by default. Verify writable capacity is `12,219,392` sectors before burning. |
| **BD-RE (25 GB, default spare areas)** | `bd-re` | `0x120000` | 369,568 clusters (11,826,176 sectors) | Standard formatted BD-RE reserves 4,096 inner + 8,192 outer spare clusters (`11,826,176` user sectors). Write raw `WRITE(10)` sectors from LBA 0 (e.g., via DiscImageStudio's BD-RE writer). |
| **Custom spare layout** | — | `--lba0-psn 0x...` | `--user-clusters N` | Override both if your disc uses a non-default spare area layout. |

> **Tip**: After burning, read the disc back and compare byte-for-byte against the `.img` file. This immediately catches accidental sector offsets, filesystem headers, or defect remapping.

---

## 2. Recommended Workflow

### Step 1: Burn a Diagnostic Ring Test Card (First Disc)

Concentric rings do not require accurate spiral geometry to display their colors, making `rayink card` the safest first burn on a new disc batch or drive:

```bash
rayink card --media bd-re --out out/card.img \
    --inner-outer 24.6025323062103,58.246001370414724,12219392
```

- Add `--scale 0.5` for a half-width card (~40% of the data) if you want a faster test burn.
- Add `--layout-only` to generate the layout table (`out/card.img.card.md`) and visual legend (`out/card.img.legend.png`) in seconds without writing the image.
- The card includes 5 **index rings** with 4 colored spokes (R at 0°, G at 90°, B at 180°, White at 270°) to measure spiral twist.

### Step 2: Calibrate Spiral Geometry

2D artwork is **extremely sensitive** to spiral geometry (`r₀ / track_pitch` and `cb / track_pitch` must be accurate to `~10⁻⁷`):
- A `1 µm` error in `r₀` twists the outer rim (`r = 58 mm`) by **1.8 full turns**.
- A `0.1%` error in track pitch twists the outer rim by **31 full turns**.

#### Option A: Import a DiscImageStudio Preset (Recommended Starting Point)

If you have a calibrated DiscImageStudio preset for your disc stamper, pass its `innerRadiusMm, outerRadiusMm, totalSectors[, pitchLinear, pitchQuadratic, pitchCubic]` directly to `--inner-outer`:

```bash
--inner-outer 24.6025323062103,58.246001370414724,12219392
```

RayInk automatically converts between DiscImageStudio's LBA 0 inner radius and the data-zone origin (`PSN 0x100000`).

#### Option B: Fine-Tune Twist from Index Rings (`rayink twist`)

Photograph the burnt test card and measure how far each index ring's red spoke is rotated relative to the innermost index ring (in degrees, positive toward the green spoke). You can extract these automatically from a full-disc photo with `tools/photo_card.py lines`, then run:

```bash
rayink twist --media bd-re \
    --inner-outer 24.6025323062103,58.246001370414724,12219392 \
    --measure 24.903:0,33.503:-0.32,42.103:-0.58,51.903:-0.68,56.837:-0.65
```

`rayink twist` prints the updated `--inner-outer ...` string to use for your artwork. Pass `--fit-linear` if you have ≥ 4 rings and want to fit the linear pitch coefficient as well.

### Step 3: Preview, Generate, and Burn Your Artwork

Before running a multi-minute full-disc generation, inspect layout framing, out-of-gamut clipping, integer-cluster dark arcs, and viewing-angle dispersion in seconds:

```bash
rayink preview --image my_art.png --out out/preview.png \
    --media bd-re \
    --inner-outer <calibrated_preset>
```

Add `--fast-palette` if you have not built or cached the calibrated palette yet, `--view-deg <deg>` to rotate the simulated viewing direction, or `--profile <profile.json>` to preview with a measured camera profile.

Once satisfied, generate the disc image:

```bash
rayink generate --image my_art.png --out out/art.img \
    --media bd-re \
    --inner-outer <calibrated_preset>
```

- **Orientation**: Provide the image as seen from the **data side** (no mirroring needed unless `--mirror` is set). The image center aligns with the disc center, its shorter side fits `--r-out` (or `--fit-radius`), and azimuth `0` points to the right (`--rotate` rotates in turns).
- **Quick test band**: Use `--r-out 30` to generate only the inner ring first and verify orientation/twist before committing to a full-disc burn.
- **Verification**: Always inspect the simulated burn before burning a physical disc:

```bash
rayink verify --job out/art.img.job.json
# Or with optional CUDA acceleration:
rayink verify --job out/art.img.job.json --gpu
```

Check `out/art.img.preview.png` against `out/art.img.target.png` and confirm `chain_breaks = 0`.

### Step 4: Optional Color Calibration

For quantitative color matching under a specific lamp/angle, burn the calibration chart (`rayink calchart`) and fit the primaries from a linear RAW photograph using `tools/fit_profile.py`. See [`color-calibration.md`](color-calibration.md) for the full procedure and angle/illuminant tolerance table.

---

## 3. Viewing Your Disc

- **View from the data side** under a compact white light source (sunlight, phone flashlight, or directional LED).
- **Viewing angle (`K = 0.60`)**: Place the light at ~37° from the disc normal and view along the normal (or any `(θ_in, θ_out)` pair satisfying `sin(θ_in) + sin(θ_out) ≈ 0.60`). If all colors shift uniformly toward blue or red, adjust the tilt angle.
- **Two bright sectors**: Because tracks are circular, the grating wavevector rotates around the disc. At a fixed angle, the design colors appear in two opposite bright sectors where tracks are roughly perpendicular to the plane of incidence; rotate the disc to inspect the full artwork.
- **Dark arcs at integer-cluster radii**: At `r ≈ 34.22, 45.63, 57.04 mm` (where circumference equals 3, 4, or 5 cluster lengths), the uncontrollable LDC parity frames align radially into faint, narrow (~0.06 mm) dark arcs. This is a physical property of the Blu-ray ECC layout and is barely noticeable at normal viewing distance.
