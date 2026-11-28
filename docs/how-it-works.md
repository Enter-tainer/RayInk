# How RayInk Works

RayInk turns an ordinary Blu-ray writer into a diffraction-grating plotter without custom firmware. Given a target image and disc geometry, it synthesizes a raw user-data image (64 KiB per cluster starting at LBA 0) that passes through the drive's standard encoding pipeline (EDC → Scrambling → LDC/BIS ECC → Interleaving → Frame Sync + DC Control → 17PP → NRZI) and lands on the disc as phase-controlled tangential diffraction gratings.

---

## 1. Controllable Bits in the Blu-ray Channel

Each Blu-ray cluster holds 32 sectors × 2048 bytes of user data. The channel pipeline before 17PP modulation is linear over GF(2):

```text
User data + EDC (4 B/sector)
  → Scrambler (LFSR seeded by cluster PSN, known)
  → 216 × 304 column-major LDC data block
  → RS(248, 216) parity (32 B/column) + pairwise interleaving & 3-byte shift
  → 496 frames × 152 LDC bytes + 3 BIS bytes (known address/control)
  → 30-cb Frame Sync (fixed) + 1 DC control bit every 45 data bits (drive-chosen)
  → 17PP modulation (2 data bits → 3 channel bits) → NRZI marks
```

- **Controllable**: Any 216 of the 248 bytes per LDC codeword. RayInk keeps the natural causal order: frames `0..430` are fully controllable, while RS parity falls into frames `432..495`.
- **EDC**: Each sector's 4-byte EDC sits inside the controllable region. RayInk sacrifices 4 late user bytes per sector (all in frame `431`) and solves a 32×32 GF(2) linear system (`ecc::solve_user`) so the CRC matches the chosen EDC bytes.
- **Uncontrollable**: Frame sync (1.6%), BIS (1.9%), frames `431..495` (13%), inter-cluster linking (0.4%), and the DC control bits—which are handled by the **DC Lock**.

---

## 2. DC Lock: Steering the Drive's Greedy DC Control

17PP is parity-preserving: flipping a DC control bit inverts the NRZI polarity of all subsequent marks until the next DC decision. For a diffraction grating, polarity inversion is a π phase shift; if the drive chooses DC bits unpredictably, the grating is scrambled every 69 channel bits (5.14 µm).

RayInk locks the drive's DC decisions (`rayink/ref/trellis.py`, `core/src/block.rs`):

1. **Mirror-symmetric closing codewords**: Every DC bit is placed as the last bit of a codeword whose two 0/1 alternatives have identical length (12 allowed pairs: `10/11`, `0010/0011`, `000010/000011`, `000000/000001`, `00000000/00000001`, `00001000/00001001`). After that codeword, the rejected branch's Running Digital Sum (RDS) is the exact mirror image of the planned trajectory across a mirror point `m = (R₀ + R₀') / 2`:
   `RDS_alt(t) = 2m - RDS(t)`.
2. **Alternating mirror signs**: At DC point `k`, the solver enforces `σ_k · m_k ≥ g_m` with `σ_k = (-1)^k`. Each block crosses zero RDS, so any greedy drive minimizing `|RDS|` picks the planned branch by a margin of at least `2 · g_m`.
3. **Robustness across 16 drive variants**: For every block transfer, the solver evaluates closed-form win/loss conditions across 8 drive variants (`end`, `pre`, `peak`, `sumsq` × lookahead placeholder `0/1`) and re-solves with a stricter RDS cap if `peak`/`sumsq` could flip.
4. **Exact 17PP parser equivalence**: Variable-length codewords, the `11 → 000/101` context rule, and the `110111` RMTR substitution are modeled explicitly in the Viterbi state space so both the planned and rejected branches parse identically to the drive.
5. **Self-locking polarity**: If a single block ever flips (rarely, ~`10⁻⁶` under `peak`/`sumsq` at color boundaries), the next DC point automatically pulls the polarity back.

### Lock Margin (`--gm`) vs. Diffraction Amplitude

Measured end-to-end on the G primary (16 clusters, 100% identical across all 16 greedy variants):

| `--gm` | 1 | 2 | **3 (default)** | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Amplitude / `(2/π)` | 95.6% | 95.4% | **94.8%** | 94.0% | 92.9% |
| Minimum block-end margin `2·g_m` | 2 | 4 | **6** | 8 | 10 |

Compared to the theoretical 17PP upper bound with *freely chosen* DC bits (95.8–97.4% of `2/π`), locking the DC bits at `g_m = 3` costs only **~2% amplitude**.

---

## 3. Viterbi Trellis & Inter-Block Dynamic Programming

The objective is to maximize the coherent Fourier projection onto the target grating phase `u(n)`:

```text
maximize  Σ_n y[n] · cos(2π · u(n)),    y[n] ∈ {-1, +1}
```

- Within each 69-cb DC block, an exact Viterbi trellis (`core/src/block.rs`) finds the optimal 17PP sequence subject to fixed bits (sync/BIS) and DC-lock constraints.
- Across blocks, a dynamic programmer (`core/src/plan.rs`) chains boundary states and memoizes monochrome block transfers by `(period_bin, phase_bin (1/128 cycle), block_kind, start_state)`, giving a ~100× speedup over a frame-wide trellis with ≤0.3% optimality loss.
- At the start of each cluster (after the 65 uncontrollable parity/EDC frames + linking area), a 4-block **bridge** steers the arbitrary incoming channel state back to a canonical state so all remaining frames can be solved in parallel.

---

## 4. Phase Diversity & Speckle Suppression

Under a compact light source (sunlight or a bare LED, coherence width ~70 µm on the disc), a human eye at 30 cm (resolution element ~55 µm) coherently sums **150–200 adjacent tracks** per pixel.

![Speckle and grain across phase modes](assets/appearance_modes.png)

| Phase Mode | CLI Flags | Simulated Appearance (Sunlight) | Dependencies | Real-Disc Result (BD-RE) |
|---|---|---|---|---|
| Aligned zones | `--radial aligned --block-jitter 0` | Single 0.4 mm bright radial line | nm geometry + exact drive model | Streaky (fails on real drives) |
| Random per track | `--radial aligned --track-jitter 1 --block-jitter 0` | Elongated streaks along track (contrast 0.72) | None | Streaks (`189 × 31 µm`) |
| Deterministic chirp | `--radial track --chirp 0.008 --block-jitter 0` | Cleanest in simulation (contrast 0.19) | Exact drive model | All 8 drive hypotheses streaky |
| **Tangential phase diversity (default)** | `--radial free --block-jitter 1 --block-group 4` | Fine isotropic grain (contrast 0.34, FWHM 22 nm) | **None** | **Clean isotropic grain (~40 µm camera limit), 2.0–2.5× brighter than fixed-pattern methods** |
| Finer phase diversity | `--radial free --block-jitter 1 --block-group 2` | Smoother (contrast 0.25, FWHM 41 nm, 91.6% sRGB) | None | Clean isotropic grain |

**Why tangential phase diversity works**: Randomizing the grating phase every `ℓ` along the track (default: 4 DC blocks = 20.6 µm) broadens the spectral line to `Δλ/λ ≈ Λ/ℓ` (~22 nm). Because speckle patterns decorrelate across wavelength slices of width `Λ/D`, the eye averages `~D/ℓ` independent speckle realizations simultaneously, suppressing speckle contrast by `~1/√(D/ℓ)` without depending on track-to-track phase alignment or the drive's DC algorithm.

---

## 5. Color Synthesis & Gamut

By the grating equation `λ = K · Λ` (default viewing factor `K = sin(θ_in) + sin(θ_out) = 0.60`, e.g., light at 37° from normal, viewed along normal):

- **Default primaries (`--block-group 4`)**:
  - **R**: 620 nm (`Λ = 13.870 cbs`)
  - **G**: 535 nm (`Λ = 11.969 cbs`)
  - **B**: 458 nm (`Λ = 10.246 cbs`)
  - **K (dark)**: 313 nm UV (`Λ = 7.000 cbs`, no phase diversity to keep its line narrow and outside visible wavelengths)
- **Gamut & contrast**: Covers **99.96% of the sRGB chromaticity triangle** with **31.5 : 1** white-to-dark luminance contrast (the black floor is set by broadband haze from the 65 uncontrollable ECC/linking frames per cluster).
- **Area mixing**: Colors are mixed track-by-track (`--stripe-tracks 0`) using low-discrepancy dithering at single-track × single-frame granularity (`0.32 µm × 144 µm`), invisible at normal viewing distances.

![Default sRGB gamut coverage](assets/gamut.png)
