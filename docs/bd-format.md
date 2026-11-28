# Blu-ray Physical Format Reference

The formal Blu-ray physical format standards (ISO/IEC 30190, BD-R / BD-RE Books) are not freely published. RayInk's channel model is reconstructed and cross-checked from public patents, BDA white papers, and real-disc decoding software (`redumper`).

All mathematical invariants listed below are verified programmatically in [`tests/test_format.py`](../tests/test_format.py). To download the original public patents and white-paper PDFs locally into `refs/cache/`, run `python tools/fetch_refs.py`.

Confidence markers:
- **[Verified]**: Backed by public primary sources and/or programmatic invariant checks.
- **[Standard-derived]**: Matches standard conventions not verbatim in the cited patents.
- **[Reconstructed]**: Structure verified from patents; bit-level guard/preamble fill reconstructed.

---

## 1. 17PP Modulation Table [Verified]

Source: **US 6,496,541 B1** (Kahlman et al.), Table 2 *"17PP.RML.32"*:

```text
Data      Code                       Data        Code
11        *0*                        000011      000 100 100
10        001                        000010      000 100 000
01        010                        000001      010 100 100
0011      010 100                    000000      010 100 000
0010      010 000                    "110111     001 000 000 (when next channel bits are 010)
0001      000 100                    00001000    000 100 100 100
                                     00000000    010 100 100 100

Context rule: if previous channel bit is 1, *0* = 000; if 0, *0* = 101.
Termination table:   00 -> 000      0000 -> 010 100
# = 0: not terminated    # = 1: terminated
```

Programmatic checks (`tests/test_format.py`): every entry is parity-preserving; random data produces only 2T–8T runs (9T appears exclusively inside frame sync) with at most 6 consecutive 2T runs (RMTR).

## 2. Frame Sync [Verified]

Source: **US 7,065,030 B2** (Sony), FIG. 5A/5B ([`figs/US7065030_fig5_frame_sync.png`](figs/US7065030_fig5_frame_sync.png)), corroborated by **US 7,120,105 B2**.

- 24-bit sync body: `#01 010 000 000 010 000 000 010` (2T + 9T + 9T), followed by a 6-bit sync ID:
  - `FS0`: `000 001`, `FS1`: `010 010`, `FS2`: `101 000`, `FS3`: `100 001`, `FS4`: `000 100`, `FS5`: `001 001`, `FS6`: `010 000`.
- Sequence within one Address Unit (31 frames):
  `0 1 2 3 3 1 4 1 5 5 4 3 4 6 6 3 5 3 2 2 5 6 5 1 1 6 2 6 4 4 2`.
- Programmatic check: any frame index within the 31-frame AU is uniquely identified by its sync ID paired with any sync ID from 1–4 frames earlier.
- `#` bit: `1` if the preceding frame ended via the termination table, `0` otherwise (always `0` for RayInk's designed frames).

## 3. Data Flow, Scrambling & EDC [Verified]

Sources: **US 7,836,375 B2** (Sony), **US 7,607,074 B2**, and real-disc validation in [redumper](https://github.com/superg/redumper) (`bd_scrambler.ixx`, `dvd_edc.ixx`).

- **Physical cluster**: 496 frames × 1932 cbs = 958,272 cbs. Together with run-in (2760 cbs) and run-out (1104 cbs), one Recording Unit Block (RUB) is 498 frames = 962,136 cbs.
- **Sector**: 2048 B user data + 4 B big-endian EDC (CRC-32, polynomial `x^32 + x^31 + x^4 + 1` = `0x80000011`, init `0`, non-reflected; `edc(b"123456789") = 0xB27CE117`).
- **Scrambler**: 16-bit LFSR `Φ(x) = x^16 + x^15 + x^13 + x^4 + 1`, seeded per cluster with `0x8000 | ((PSN >> 5) & 0x7FFF)` where `PSN` is the cluster's first Physical Sector Number. Applied across all 2052 bytes of each sector.
- **LDC RS(248, 216) & Interleaving**: 304 codewords (216 data + 32 parity bytes) arranged column-major, interleaved pairwise with a 3-byte cyclic shift every 2 rows:
  LDC `(N, L)` (0 ≤ N < 248, 0 ≤ L < 304) → cluster row `u = 2N + (L mod 2)`, column `v = (L // 2 - 3N) mod 152`.

## 4. DC Control Bit Placement [Verified]

Source: **US 7,321,320 B2**:

- One DC control bit is inserted after every 45 data bits (with the 20-bit frame sync counted in the first block), yielding **28 DC control blocks per recording frame** (each 46 input bits → 69 channel bits).
- Because 17PP is parity-preserving, flipping a DC bit inverts the NRZI polarity of all subsequent channel bits until the next DC decision.
- The drive's exact DSV decision algorithm is **not** standardized; RayInk models 16 greedy variants (4 DSV criteria × 2 lookahead placeholders × 2 tie-break rules) in `core/src/pp17.rs`.

## 5. BIS (Burst Indicator Subcode) [Layout Verified; Field Values Standard-derived]

Sources: **US 7,555,698 B2** FIG. 1 ([`figs/US7555698_fig1_bis_block.png`](figs/US7555698_fig1_bis_block.png)), **US 2010/0214898 A1** FIG. 1 ([`figs/US20100214898_fig1_aun_psn.png`](figs/US20100214898_fig1_aun_psn.png)), and BDA *White Paper Blu-ray Disc Format 1.A (5th ed., 2018)*.

- BIS block: 24 RS(62, 30) codewords (30 data rows = 6 address rows + 24 user-control rows; 32 parity rows), interleaved into 3 BIS columns across 496 frames.
- Each of the 16 Address Units carries a 9-byte Address Field: 4-byte AUN (`AUN = cluster_first_PSN + 2*i`), 1-byte flag, and 4-byte RS(9, 5) parity.
- Mapping verified programmatically (`rayink/ref/bdecc.py`): bijective and places every 9-byte address field in the first 3 frames of its Address Unit.
- **Standard-derived assumptions**: GF(2⁸) primitive polynomial `x⁸ + x⁴ + x³ + x² + 1`; RS generator roots `α⁰…α^(n−k−1)`; data-zone flag byte and user-control bytes = `0x00`.

## 6. Linking Area [Structure Verified; Bit Pattern Reconstructed]

Source: **US 7,542,393 B2** (LG):

- Run-in (2760 cbs) = `Guard_1` (1100 cbs, 55 × 20-cb pattern) + `PrA` (1660 cbs, including `Sync_1` = FS4 and `Sync_2` = FS6).
- Run-out (1104 cbs) = `PoA` (564 cbs, including `Sync_3` = FS0) + `Guard_2` (540 cbs, 27 × 20-cb pattern).
- Bit-level guard pattern is reconstructed as `3T/3T/2T/2T/5T/5T` (`core/src/pp17.rs::linking`). This affects only inter-cluster polarity hand-over, not intra-cluster grating quality.

## 7. Physical Geometry & Colorimetry [Verified]

- **BD-25 nominal geometry** (BDA White Paper): track pitch `0.32 µm`, wobble period `5.1405 µm = 69 cbs` → channel bit length `74.5 nm`, data zone start `r₀ = 24.0 mm`. At 381,856 clusters (12,219,392 sectors = 25.0 GB), the spiral ends at exactly `r = 58.000 mm`.
- **Colorimetry**: CIE 1931 2° standard observer (`rayink/cie1931.py`, 5 nm table from `colour-science` 0.4.7).
