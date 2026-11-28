"""Pre-generation disc layout diagnostics and visual preview tests."""
import json
import os
import numpy as np
from PIL import Image

from rayink import art, geometry, optics, preview
from rayink.__main__ import main
from rayink.ref.bdconst import CHANNEL_BIT_NM, DATA_ZONE_R0_MM, TRACK_PITCH_NM


def _nominal_geo():
    return dict(r0_mm=DATA_ZONE_R0_MM, track_pitch_um=TRACK_PITCH_NM / 1000, cb_nm=CHANNEL_BIT_NM, theta0_turns=0.0)


def test_cartesian_sampling_matches_art_sample_image():
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 256, size=(120, 140, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    size = 160
    r_in, r_out, r_fit = 25.0, 55.0, 56.0
    for mirror, rotate in ((False, 0.0), (True, 0.125), (False, -0.25)):
        rgb, active, covered = preview.sample_disc_cartesian(
            img, size, r_in, r_out, r_fit=r_fit, mirror=mirror, rotate_turns=rotate, cell_um=0, view_mm=60.0
        )
        assert covered.sum() > 0
        # Compare interior active pixels against art.sample_image at matching (r, az)
        _x, _y, r, az = preview.disc_canvas_grid(size, 60.0)
        ys, xs = np.nonzero(covered)
        # Re-evaluate bilinear via art.sample_image formulas on a fine polar grid or direct pixel check:
        # Check exact match with art.sample_image on a synthetic polar patch matching pixel centres
        nr, nt = 128, 256
        polar = art.sample_image(img, nr, nt, r_in, r_out, r_fit=r_fit, mirror=mirror, rotate_turns=rotate)
        ri = np.clip(((r[ys, xs] - r_in) / (r_out - r_in) * nr).astype(int), 0, nr - 1)
        ti = np.clip((az[ys, xs] * nt).astype(int), 0, nt - 1)
        diff = np.abs(rgb[ys, xs] - polar[ri, ti])
        # Polar grid quantization is at most ~1 pixel step; mean diff is tiny
        assert diff.mean() < 0.08, (mirror, rotate, diff.mean())


def test_plan_layout_bdr_vs_bdre_and_dark_arcs():
    geo = _nominal_geo()
    bdr = preview.plan_layout(
        geo, geometry.MEDIA["bd-r"]["lba0_psn"], geometry.MEDIA["bd-r"]["clusters"],
        media="bd-r", img_size=(2000, 2000), source_kind="image",
    )
    assert abs(bdr["r_first_mm"] - 24.0) < 1e-6
    assert bdr["clusters"] == 381856
    arc_ks = [a["k"] for a in bdr["dark_arcs"]]
    assert arc_ks == [3, 4, 5]
    assert np.allclose([a["r_mm"] for a in bdr["dark_arcs"]], [34.224, 45.632, 57.040], atol=0.01)

    bdre = preview.plan_layout(
        geo, geometry.MEDIA["bd-re"]["lba0_psn"], geometry.MEDIA["bd-re"]["clusters"],
        r_in=24.0, r_out=60.0, clusters=10000, media="bd-re",
        img_size=(512, 512), r_fit=40.0, color_blocks=4, source_kind="image",
    )
    assert abs(bdre["r_first_mm"] - 24.615) < 0.02
    assert bdre["r_in_mm"] == bdre["r_first_mm"]
    assert bdre["r_out_mm"] == bdre["r_last_mm"]
    assert bdre["clusters"] == 10000
    assert len(bdre["warnings"]) >= 4  # r_in clamped, r_out clamped, clusters short, r_fit < r_out, coarse res


def test_fast_palette_reasonable_gamut_and_contrast():
    pal = art.patterns_for(art.DEFAULT_K, art.DEFAULT_WAVELENGTHS, art.DEFAULT_DARK_PERIOD, CHANNEL_BIT_NM)
    cal = preview.fast_calibrate_palette(pal, art.DEFAULT_K, CHANNEL_BIT_NM, phase=dict(mode="free", block_jitter=1.0, block_group=4))
    assert len(cal) == 4 and all(c["approx"] for c in cal)
    mixer = art.mixer_from_calibration(cal)
    cov, _ = mixer.gamut_coverage()
    assert cov > 0.90
    w = mixer.fractions(np.array([1.0, 1.0, 1.0]))
    white_y = float((w[:3] @ mixer.P + w[3] * mixer.dark)[1])
    contrast = white_y / float(mixer.dark[1])
    assert 25.0 < contrast < 40.0


def test_viewing_angle_blue_shift():
    pal = art.patterns_for(art.DEFAULT_K, art.DEFAULT_WAVELENGTHS, art.DEFAULT_DARK_PERIOD, CHANNEL_BIT_NM)
    phase = dict(mode="free", block_jitter=1.0, block_group=4)
    cal = preview.fast_calibrate_palette(pal, art.DEFAULT_K, CHANNEL_BIT_NM, phase=phase)
    mixer = art.mixer_from_calibration(cal)
    # Pure green area fraction at three azimuth offsets from view_deg=0
    frac = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    az_turns = np.array([0.0, 35.0 / 360.0, 75.0 / 360.0])
    srgb = preview.render_viewing_angle(frac, az_turns, mixer, pal, art.DEFAULT_K, CHANNEL_BIT_NM, phase=phase, view_deg=0.0)
    pred_green = mixer.render(np.array([[0.0, 1.0, 0.0]]))[0]
    assert np.allclose(srgb[0], pred_green, atol=0.03)
    # At 35 deg, 535 nm * cos(35 deg) ~ 438 nm -> blue rises above green
    assert srgb[1, 2] > srgb[1, 1]
    # At 75 deg, first-order wavelength falls in UV -> very dim
    assert srgb[2].max() < 0.05


def test_gamut_mask_detects_clipping_and_uncovered():
    # Narrow-gamut primaries inside sRGB so saturated sRGB red/green clip strongly
    prim = np.array([[0.30, 0.22, 0.06], [0.22, 0.45, 0.12], [0.18, 0.15, 0.55]])
    dark = np.array([0.01, 0.01, 0.01])
    mixer = optics.Mixer(prim, dark_xyz=dark)
    pal = art.patterns_for(art.DEFAULT_K)

    arr = np.full((64, 64, 3), [255, 0, 0], dtype=np.uint8)
    img = Image.fromarray(arr)
    rgb, active, covered = preview.sample_disc_cartesian(img, 128, 25.0, 55.0, r_fit=40.0, cell_um=0, view_mm=60.0)
    res = preview.evaluate_disc(rgb, active, covered, mixer, pal, art.DEFAULT_K, CHANNEL_BIT_NM)
    assert res["stats"]["uncovered_pct"] > 20.0
    assert res["stats"]["out_of_gamut_pct"] > 95.0
    assert res["stats"]["max_gamut_clip_srgb"] > 0.10

    # Compare with barely clipped blue on a near-full-sRGB palette (tiny sRGB delta -> much dimmer tint)
    pal_fast = preview.fast_calibrate_palette(pal, art.DEFAULT_K, CHANNEL_BIT_NM, phase=dict(mode="free", block_jitter=1.0, block_group=4))
    m_full = art.mixer_from_calibration(pal_fast)
    arr_b = np.full((64, 64, 3), [0, 0, 255], dtype=np.uint8)
    rgb_b, act_b, cov_b = preview.sample_disc_cartesian(Image.fromarray(arr_b), 128, 25.0, 55.0, cell_um=0, view_mm=60.0)
    res_b = preview.evaluate_disc(rgb_b, act_b, cov_b, m_full, pal, art.DEFAULT_K, CHANNEL_BIT_NM)
    assert res_b["stats"]["max_gamut_clip_srgb"] < 0.02
    assert res["gamut"][covered].mean() > res_b["gamut"][cov_b].mean() + 0.15


def test_cli_preview_sheet_and_modes(tmp_path):
    src = tmp_path / "in.png"
    arr = np.zeros((160, 160, 3), dtype=np.uint8)
    arr[:80, :80] = (240, 40, 40)
    arr[:80, 80:] = (40, 220, 60)
    arr[80:, :80] = (40, 80, 240)
    arr[80:, 80:] = (230, 230, 230)
    Image.fromarray(arr).save(src)

    out_sheet = tmp_path / "out_sheet.png"
    rep_path = tmp_path / "report.json"
    main([
        "preview",
        "--image", str(src),
        "--out", str(out_sheet),
        "--media", "bd-re",
        "--fast-palette",
        "--size", "200",
        "--view-deg", "15",
        "--save-all",
        "--report", str(rep_path),
    ])
    assert out_sheet.exists()
    with Image.open(out_sheet) as im:
        assert im.size[0] > 400 and im.size[1] > 400
    for suffix in ("target", "predict", "view", "gamut"):
        p = tmp_path / f"out_sheet.{suffix}.png"
        assert p.exists()
        with Image.open(p) as im:
            assert im.size == (200, 200)
    assert rep_path.exists()
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["palette_mode"] == "fast-analytic"
    assert rep["layout"]["media"] == "bd-re"
    assert rep["stats"]["active_pixels"] > 0

    # Test built-in testcards in predict/view mode
    out_tc = tmp_path / "tc.png"
    main(["preview", "--testcard", "--out", str(out_tc), "--mode", "predict", "--fast-palette", "--size", "160"])
    assert out_tc.exists()

    out_rtc = tmp_path / "rtc.png"
    main([
        "preview", "--radial-testcard", "--out", str(out_rtc), "--mode", "view",
        "--r-out", "51", "--fast-palette", "--size", "160", "--no-overlay",
    ])
    assert os.path.exists(out_rtc)
