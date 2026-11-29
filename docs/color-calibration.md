# Reflective Grating Color Calibration

Area mixing of RayInk's four diffraction patterns (R, G, B, and UV-dark K) forms a well-conditioned linear system (**condition number 3.12**). A 5% error in a primary's measured XYZ shifts rendered colors by only ~1 JND (`0.004 u'v'`).

In practice, **viewing geometry and illumination**—not matrix inversion—dominate color accuracy. A color calibration profile should therefore always be tagged with its viewing factor `K` and light source.

---

## 1. Linear Area-Mixing Model

The tristimulus color of any region larger than a single frame (144 µm) is a convex combination of the four pattern primaries:

```text
XYZ = a_R * P_R + a_G * P_G + a_B * P_B + a_K * P_K,    a_R + a_G + a_B + a_K = 1
```

- `a_i` are the written area fractions (realized by track-by-track low-discrepancy dithering).
- `P_i` are the effective XYZ values of each pattern at viewing factor `K` (including spectral broadening from phase diversity and broadband haze from the 65 uncontrollable ECC/linking frames per cluster).
- `rayink/optics.py::Mixer` solves the inverse mapping (sRGB → linear XYZ → area fractions) with Bradford white-point adaptation and constant-luminance gamut clipping.

## 2. Sensitivity & Tolerance Table

For a disc calibrated at `K = 0.600` under a 6500 K illuminant (`--block-group 4`), the resulting chromaticity shift (`Δu'v'`; 1 JND ≈ `0.004`) under perturbations is:

| Perturbation | White | Neutral | Red | Green | Blue | Skin | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5% primary XYZ error | — | — | — | — | — | — | **0.004** |
| Illuminant 6500 K → 3000 K | 0.005 | 0.004 | 0.003 | 0.008 | 0.013 | 0.012 | **0.013** |
| Viewing factor `K` 0.600 → 0.605 (+0.8%) | 0.007 | 0.006 | 0.004 | 0.002 | 0.019 | 0.007 | **0.019** |
| `K` 0.600 → 0.610 (+1.7%) | 0.013 | 0.011 | 0.008 | 0.007 | 0.040 | 0.013 | **0.040** |
| `K` 0.600 → 0.620 (+3.3%) | 0.027 | 0.024 | 0.015 | 0.022 | 0.095 | 0.023 | **0.095** |

Key takeaways:
1. **Viewing angle matters most**: a 0.2° shift (`ΔK ≈ 0.005`) is ~2 JND. Keep `|ΔK| ≲ 0.003` for tight color matching.
2. **Illuminant matters second**: switching from daylight (6500 K) to warm indoor lighting (3000 K) causes 1–3 JND shift; calibrate per illuminant (`--light planck:3000` vs `planck:6500`).
3. **Primary measurement is forgiving**: 5% accuracy is already within 1 JND, so a single calibration chart photographed in RAW is sufficient.

## 3. Calibration Chart & RAW Photography Workflow

### Step 1: Generate and burn the calibration chart

Pass your [DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio) calibrated geometry (see [`burning-guide.md`](burning-guide.md)):

```bash
rayink calchart --media bd-re --out out/cal.img \
    --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]
```

The chart spans 47 concentric bands (18.08 GiB on BD-RE):
- **P / P2**: Pure R, G, B, and dark bands (inner and outer repeats to detect vignetting).
- **D**: 25% / 50% / 75% density ramps per primary to verify area-mixing linearity.
- **N**: 5 neutral steps spaced in `L*` (96, 81, 66, 51, 36) for white balance.
- **M**: Cyan, magenta, yellow, and white mixtures for inverse cross-check.
- **C**: 18 chromatic patches of the X-Rite ColorChecker Classic (skin, sky, foliage, etc.).
- **I**: 3 index rings for automatic radial registration.

### Step 2: Photograph in RAW (linear ProPhoto RGB)

> **Important**: RayInk's pure green and blue grating primaries lie **outside the sRGB gamut**. Standard camera/phone JPEGs clip these channels and apply unknown tone curves.

- Shoot **RAW** under the target light source at the target viewing angle (`K = 0.60`, e.g., light at 37° from disc normal, camera along the normal).
- Convert to **16-bit linear ProPhoto RGB** (e.g., `dcraw -4 -o 4` or RawTherapee/darktable with linear output profile and no tone curve).
- Avoid specular reflections of the light source or bright ceiling in the disc surface.

### Step 3: Fit the primaries

```bash
python tools/fit_profile.py --card out/cal.img.card.json --photo cal_linear.tiff --out profile.json
```

`rayink/profile.py` extracts `P_K` from the dark band, solves the three chromatic primaries from the `P/D/N/M` bands via constrained linear least squares, and reports per-patch `Δu'v'` residuals.

## 4. Physical Limits Calibration Cannot Remove

- **Black level / haze**: The 65 uncontrollable frames per cluster create broadband diffraction haze, capping white-to-dark contrast at ~31.5:1 (`K = 0.60`).
- **Azimuthal hue shift**: Tangential gratings obey `λ = K * Λ * cos(d)`, where `d` is the angle between the local track tangent and the plane of incidence. Color is exact in the two bright sectors around `d ≈ 0°` and `180°` and shifts smoothly toward blue as `|d|` increases.
- **Ambient specular reflection**: The disc acts as a mirror; stray room light adds a neutral veil independent of the written data.
