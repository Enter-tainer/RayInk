"""Disc geometry: media layouts, preset conversion, the tabulated variable-pitch spiral
(Python and Rust must agree) and the twist fit."""
import json
import os
import subprocess
import tempfile

import numpy as np

from rayink import geometry as G
from rayink import runner
from rayink.ref.bdconst import RUB_CBS

NOMINAL = runner.NOMINAL_GEOMETRY
CUBIC = (-3.9e-5, 7.0e-5, -4.7e-5)          # size of the coefficients of measured DVD presets


def test_media_layouts():
    r = G.describe(NOMINAL, **G.MEDIA["bd-r"])
    assert abs(r["r_lba0_mm"] - 24.0) < 1e-12 and abs(r["r_end_mm"] - 58.0) < 2e-5
    e = G.describe(NOMINAL, **G.MEDIA["bd-re"])
    # 4096 clusters of inner spare area in front of LBA 0, 8192 behind the user area
    assert abs(e["r_lba0_mm"] - 24.615150) < 1e-6 and abs(e["r_end_mm"] - 57.482056) < 1e-6
    assert G.MEDIA["bd-re"]["clusters"] * 32 == 11826176 and G.MEDIA["bd-re"]["lba0_psn"] == 0x120000


def test_preset_conversion():
    # the values of docs/bdre-geometry.md section 4
    g = G.from_inner_outer(24.6025323062103, 58.246001370414724, 12219392, lba0_psn=0x120000)
    assert abs(g["track_pitch_um"] - 0.319921268502) < 1e-11
    assert abs(g["r0_mm"] - 23.987211906997) < 1e-10
    d = G.describe(g, **G.MEDIA["bd-re"])
    assert abs(d["r_lba0_mm"] - 24.6025323062103) < 1e-10 and abs(d["r_end_mm"] - 57.470878653639) < 1e-9


def test_preset_endpoints_with_pitch_profile():
    for lba0 in (0x100000, 0x120000):
        off = G.zone_offset(lba0)
        g = G.from_inner_outer(24.1, 57.9, 12219392, CUBIC, lba0)
        sp = G.Spiral(g)
        assert abs(sp.radius_of_cluster(off) - 24.1) < 1e-9
        assert abs(sp.radius_of_cluster(off + 12219392 // 32) - 57.9) < 1e-9
        assert sp.pitch(np.linspace(24.1, 57.9, 50)).min() > 0


def test_table_agrees_with_closed_form_and_inverts():
    sp = G.Spiral(NOMINAL)
    tab = G.Spiral(dict(NOMINAL, pitch_poly=[1e-300, 0, 0], poly_r_in_mm=24.0, poly_r_out_mm=58.0))
    x = np.linspace(0, 381856 * RUB_CBS, 4001)
    assert np.abs(tab.turns_of_x(x) - sp.turns_of_x(x)).max() < 1e-8
    assert np.abs(tab.radius_of_x(x) - sp.radius_of_x(x)).max() < 1e-11
    for s in (sp, tab, G.Spiral(G.from_inner_outer(24.0, 58.0, 12219392, CUBIC))):
        assert np.abs(s.x_of_turns(s.turns_of_x(x)) - x).max() < 1e-3          # channel bits
        assert np.abs(s.x_of_radius(s.radius_of_x(x)) - x).max() < 1e-3


def test_rust_core_uses_the_same_spiral():
    for geo in (NOMINAL, G.from_inner_outer(24.6025, 58.2460, 12219392, CUBIC, 0x120000)):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(dict(geometry=geo, clusters=1, palette=[dict(name="G", period_cb=12.0)], phase=dict(zone_um=50.0), out="unused"), f)
        try:
            n, x_max = 257, 381000 * RUB_CBS
            out = json.loads(subprocess.run([runner.BIN, "geom", f.name, str(n), str(x_max)], stdout=subprocess.PIPE, check=True).stdout)
        finally:
            os.unlink(f.name)
        x = np.linspace(0, x_max, n)
        sp = G.Spiral(geo)
        assert np.abs(np.array(out["turns"]) - sp.turns_of_x(x)).max() < 1e-8, geo
        assert np.abs(np.array(out["radius_mm"]) - sp.radius_of_x(x)).max() < 1e-10, geo
        assert np.abs(np.array(out["x_of_turns"]) - x).max() < 1e-2, geo


def test_twist_fit_recovers_the_spiral():
    model = (24.6025323, 58.2460014, 12219392)
    true = (24.6025323 + 40e-6, 58.2460014 - 25e-6, 12219392)          # 40 nm and 25 nm off
    gm = G.from_inner_outer(*model, lba0_psn=0x120000)
    gt = G.from_inner_outer(*true, lba0_psn=0x120000)
    rings = np.array([24.9, 33.5, 42.1, 51.9, 56.8])
    t = G.twist(gm, gt, rings)
    assert 0.02 < np.abs(t - t[0]).max() < 0.5                           # a visible but unambiguous twist
    angles = np.round((t - t[0]) * 360.0)                                # read off to the nearest degree
    inner, outer, _c, res = G.fit_twist(*model, rings, angles, lba0_psn=0x120000)
    assert np.abs(res).max() < 1.0
    gf = G.from_inner_outer(inner, outer, model[2], lba0_psn=0x120000)
    r = np.linspace(24.7, 57.4, 200)
    left = G.twist(gf, gt, r)
    assert np.abs(left - left[0]).max() < 0.01, np.abs(left - left[0]).max()   # < 3.6 degrees left anywhere


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print(k, "OK")
