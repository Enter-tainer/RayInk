"""Colour-profile fitting: exact recovery from exact data, and from a synthetic photograph."""
import os

import numpy as np

from rayink import art, card, geometry, profile, runner
from rayink.ref.bdconst import DATA_ZONE_R0_MM, TRACK_PITCH_NM

GEO = dict(r0_mm=DATA_ZONE_R0_MM, track_pitch_um=TRACK_PITCH_NM / 1000, cb_nm=74.5, theta0_turns=0.0)
PLAN = card.layout(runner.NOMINAL_GEOMETRY, 0x120000, geometry.MEDIA["bd-re"]["clusters"], card.cal_bands())


def simulated_palette():
    cal = art.calibrate_palette(art.patterns_for(art.DEFAULT_K), art.DEFAULT_K, GEO, None, None,
                                "planck:6500", "out/cal", phase=dict(zone_um=50.0, **card.DIV))
    return np.array([c["xyz"] for c in cal])


def test_fit_recovers_exact_primaries():
    P0 = simulated_palette()
    names, areas = profile.areas_of(PLAN)
    assert len(names) == 22 and areas.shape == (22, 4)
    assert np.allclose(areas.sum(axis=1), 1.0)
    xyz = areas @ P0
    P, err = profile.fit_primaries(xyz, areas)
    assert np.allclose(P[:3], P0[:3], rtol=1e-9, atol=1e-9), (P[:3], P0[:3])
    assert np.allclose(P[3], P0[3], rtol=1e-9, atol=1e-9)
    assert np.abs(err).max() < 1e-9
    rep = profile.reports(names, areas, xyz, P)
    assert rep["fit"]["max_duv"] < 1e-9


def test_sampler_and_fit_on_a_synthetic_photo():
    """paint the chart with the simulated colours (half brightness, plus its dark notches),
    then check that the sampler + fit give the primaries back"""
    from PIL import Image

    P0 = simulated_palette()
    size, centre, mm_per_px = 2000, (1000, 1000), 0.06
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(xx - centre[0], yy - centre[1]) * mm_per_px
    az = (np.arctan2(yy - centre[1], xx - centre[0]) / (2 * np.pi)) % 1.0
    img = np.full((size, size, 3), 0.05)                       # dark background
    names, areas = profile.areas_of(PLAN, sections=None)
    by_name = dict(zip(names, areas))
    for b in PLAN:
        if b["content"][0] not in ("area", "pattern"):
            continue                                   # index rings and the ColorChecker row stay background
        rgb = by_name[b["name"]] @ P0 @ np.linalg.inv(profile.PROPHOTO_XYZ).T
        sel = (r >= b["r_in_mm"]) & (r <= b["r_out_mm"])
        img[sel] = rgb
        if b.get("mark") is not None:
            m = card.mark_azimuth(b["mark"], b["mark_step"])
            notch = np.abs((az - m + 0.5) % 1.0 - 0.5) <= 2.0 / 360
            img[sel & notch] = 0.0
    s = 0.98 / img.max()                                   # one exposure for the whole chart
    img = np.clip(img * s, 0, 1)
    P0 = P0 * s
    path = "out/test_profile_photo.png"
    os.makedirs("out", exist_ok=True)
    Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(path)     # linear ProPhoto
    try:
        photo = profile.load_photo(path, space="prophoto")
        names, rgb, counts, clipped = profile.sample_bands(photo, centre, mm_per_px, PLAN)
        assert all(c > 100 for c in counts)
        xyz = profile.xyz_of(rgb, space="prophoto")
        fit_names, areas = profile.areas_of(PLAN)
        idx = {n: i for i, n in enumerate(names)}
        sel = [idx[n] for n in fit_names]
        P, _err = profile.fit_primaries(xyz[sel], areas)
        # the median sees the mixture, not the notch: the fit must be exact up to the 1/255 quantisation
        assert np.allclose(P / P[1].max(), P0[:4] / P0[1].max(), atol=0.02), (P, P0)
        # the measured colours of the patches agree with the simulation
        rep = profile.reports(fit_names, areas, xyz[sel], P)
        assert rep["fit"]["max_duv"] < 0.01, rep["fit"]
    finally:
        os.unlink(path)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print(k, "OK")
