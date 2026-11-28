"""Ring test card v2 on a miniature layout: every band is its own job in one image."""
import json
import os

import numpy as np

from rayink import art, card, runner
from rayink import geometry as G
from rayink.ref.bdconst import CLUSTER_USER_BYTES

OUT = "out/test_card.img"
BANDS = [("I", "index a", 0.02, ("index",), card.DIV, {}),
         ("A", "pure G", 0.012, ("pattern", 1), card.DIV, {}),
         ("A", "white", 0.012, ("srgb", (1, 1, 1)), card.DIV, {}),
         ("D", "deterministic, other drive", 0.012, ("pattern", 1), card.DET, dict(strategy=dict(criterion="sumsq", placeholder=1, tie=1))),
         ("D", "deterministic, reset", 0.012, ("pattern", 1), card.DET, dict(link="reset")),
         ("I", "index b", 0.0, ("index",), card.DIV, {})]


def test_layout_of_the_full_card_fits_both_media():
    for media, geo in (("bd-r", runner.NOMINAL_GEOMETRY),
                       ("bd-re", G.from_inner_outer(24.6025323062103, 58.246001370414724, 12219392, lba0_psn=0x120000))):
        m = G.MEDIA[media]
        plan = card.layout(geo, m["lba0_psn"], m["clusters"])
        assert plan[0]["first_cluster"] == 0 and plan[-1]["first_cluster"] + plan[-1]["clusters"] == m["clusters"]
        assert all(a["first_cluster"] + a["clusters"] == b["first_cluster"] for a, b in zip(plan, plan[1:]))
        assert min(b["r_out_mm"] - b["r_in_mm"] for b in plan) > 0.3
        assert plan[-1]["r_out_mm"] - plan[-1]["r_in_mm"] >= 1.0          # the last index ring takes what is left
        assert sum(b["section"] == "I" for b in plan) == 5


def test_miniature_card():
    os.makedirs("out", exist_ok=True)
    geo = runner.NOMINAL_GEOMETRY
    info = card.build(OUT, geo, 0x120000, G.MEDIA["bd-re"]["clusters"], bands=BANDS, r_in=24.70, r_out=24.80,
                      workdir="out/cal", log=lambda *_: None, min_last_mm=0.01)
    try:
        bands = info["bands"]
        assert json.load(open(OUT + ".card.json"))["clusters"] == info["clusters"]
        assert os.path.getsize(OUT) == info["clusters"] * CLUSTER_USER_BYTES
        assert abs(bands[0]["r_in_mm"] - 24.70) < 2e-4 and abs(bands[-1]["r_out_mm"] - 24.80) < 2e-4
        for b in bands:
            v = b["verify"]
            assert v["chain_breaks"] == 0, b["name"]
            assert b["gen"]["bridge_failures"] == 0, b["name"]
            block_end = [d for k, d in enumerate(v["variant_diff_bits"]) if k % 4 in (0, 1)]
            assert max(block_end) == 0, (b["name"], v["variant_diff_bits"])
            assert all(p["amp_frame"] > 0.57 for p in v["patterns"]), (b["name"], v["patterns"])
            if b["content"][0] == "index":
                assert {p["name"][0] for p in v["patterns"]} == {"R", "G", "B", "K"}, b["name"]
        white = next(b for b in bands if b["name"] == "white")
        assert sum(white["weights"]) == 255 and min(white["weights"][:3]) > 40
        # the index spokes sit at 0, 1/4, 1/2, 3/4 turn and take 3 degrees each
        w = np.fromfile(bands[0]["job"]["map"]["path"], dtype=np.uint8).reshape(-1, 4)
        assert abs((w[:, 3] < 255).mean() - 4 * 3 / 360) < 0.002
        assert card.table(info).count("\n") == len(bands) + 1
    finally:
        for b in info["bands"]:
            if "job" in b:
                for path in (b["job"]["states"], b["job"]["map"]["path"]):
                    if os.path.exists(path):
                        os.unlink(path)
        for path in (OUT, OUT + ".card.json"):
            os.unlink(path)
        os.rmdir(OUT + ".card")


def test_red_card_plan():
    """the pure-red card: 7 levels x 2 runs, 2 mm bands, one 4-degree notch per band"""
    geo = runner.NOMINAL_GEOMETRY
    plan = card.layout(geo, 0x120000, G.MEDIA["bd-re"]["clusters"], card.red_bands(runs=2))
    lab = [b for b in plan if b["section"] == "L"]
    assert len(lab) == 14
    assert all(abs((b["r_out_mm"] - b["r_in_mm"]) - card.RED_WIDTH_MM) < 0.02 for b in lab)
    assert [b["mark"] for b in lab] == [code for code, _g in card.RED_LEVELS] * 2
    assert plan[-1]["r_out_mm"] < 57.0                       # ends well before the rim
    for code in range(len(card.RED_LEVELS)):
        w = card._mark_map(code)
        dark = w[0, :, 3] > 0
        assert abs(dark.mean() - 4.0 / 360) < 1e-9, code       # one notch, 4 degrees wide
        ang = np.angle(np.exp(2j * np.pi * np.nonzero(dark)[0] / w.shape[1]).mean()) / (2 * np.pi) % 1.0
        assert abs(((ang - card.mark_azimuth(code) + 0.5) % 1.0) - 0.5) < 0.01, code
        assert np.all(w[0, dark, 0] == 0) and np.all(w[0, dark, 3] == 255)
    info = dict(bands=plan, palette=art.patterns_for(art.DEFAULT_K), K=art.DEFAULT_K, geometry=geo)
    t = card.table(info)
    assert t.count("\n") == len(plan) + 1
    assert "| 225° |" in t and t.count("| - |") == 3          # the three index rings carry no notch


def test_miniature_red_card():
    os.makedirs("out", exist_ok=True)
    out = "out/test_red.img"
    geo = runner.NOMINAL_GEOMETRY
    bands = [(s, n, 0.008 if s == "L" else 0.004, c, p, d, m) for s, n, _w, c, p, d, m in card.red_bands(runs=1)]
    info = card.build(out, geo, 0x120000, G.MEDIA["bd-re"]["clusters"], bands=bands, r_in=24.70, r_out=24.78,
                      workdir="out/cal", log=lambda *_: None, min_last_mm=0.004)
    try:
        lab = [b for b in info["bands"] if b["section"] == "L"]
        assert len(lab) == len(card.RED_LEVELS)
        for b in lab:
            assert b["r_out_mm"] - b["r_in_mm"] > 0.007, b["name"]
            v = b["verify"]
            assert v["chain_breaks"] == 0, b["name"]
            assert b["gen"]["bridge_failures"] == 0, b["name"]
            assert [d for k, d in enumerate(v["variant_diff_bits"]) if k % 4 in (0, 1)] == [0] * 8, b["name"]
            w = np.fromfile(b["job"]["map"]["path"], dtype=np.uint8).reshape(-1, 4)
            assert abs((w[:, 3] > 0).mean() - 4 / 360) < 1e-6, b["name"]
            assert b["job"]["map"]["nt"] == card.INDEX_NT and b["job"]["map"]["nr"] == 1
        # the notch reaches the written data: the dark pattern appears inside a pure-red band
        assert {p["name"] for p in lab[3]["verify"]["patterns"]} == {"R620", "K"}
        assert os.path.getsize(out) == info["clusters"] * CLUSTER_USER_BYTES
    finally:
        for b in info["bands"]:
            if "job" in b:
                for path in (b["job"]["states"], b["job"]["map"]["path"]):
                    if os.path.exists(path):
                        os.unlink(path)
        for path in (out, out + ".card.json"):
            os.unlink(path)
        os.rmdir(out + ".card")


def test_cal_chart_plan_and_areas():
    """the colour-calibration chart: known area fractions, one notch per fitted patch"""
    geo = runner.NOMINAL_GEOMETRY
    plan = card.layout(geo, 0x120000, G.MEDIA["bd-re"]["clusters"], card.cal_bands())
    fitted = [b for b in plan if b["section"] in ("P", "D", "N", "M")]
    assert len(card.CAL_PATCHES) == 44 and len(fitted) == 22
    assert len(plan) == 47 and sum(b["section"] == "I" for b in plan) == 3
    assert [b["mark"] for b in fitted] == list(range(1, 23))
    assert [b["mark"] for b in plan if b["section"] in ("C", "P2")] == [None] * 22
    widths = {"P": 0.8, "P2": 0.8, "D": 0.5, "N": 0.5, "M": 0.5, "C": 0.6, "I": 0.6}
    for b in plan:
        assert abs((b["r_out_mm"] - b["r_in_mm"]) - widths[b["section"]]) < 0.02, b["name"]
    # the fitted patches really carry the requested area fractions (notch included)
    notch = 4.0 / 360
    for b in fitted:
        if b["content"][0] == "pattern":               # the pure patches are a single pattern
            base = np.zeros(4, dtype=np.uint8)
            base[b["content"][1]] = 255
        else:
            base = card._weights(b["content"][1])
        assert base.sum() == 255, b["name"]
        w = card._mark_map(b["mark"], base, step=b["mark_step"])
        area = (w / 255.0).mean(axis=(0, 1))
        want = base / 255.0 * (1 - notch) + notch * np.array([0, 0, 0, 1.0])
        assert np.allclose(area, want, atol=1e-6), (b["name"], area, want)
        assert abs(area.sum() - 1.0) < 1e-9, b["name"]
    # the 8-bit sRGB values of the ColorChecker row must be normalised to 0..1 before mixing
    for rgb in ((175, 54, 60), (8, 133, 161), (231, 199, 31)):
        assert np.allclose(card._srgb01(rgb), np.asarray(rgb) / 255.0)
    assert np.allclose(card._srgb01((0.5, 0.25, 0.1)), (0.5, 0.25, 0.1))
    info = dict(bands=plan, palette=art.patterns_for(art.DEFAULT_K), K=art.DEFAULT_K, geometry=geo)
    t = card.table(info)
    assert t.count("\n") == len(plan) + 1
    assert "| 15° |" in t and "| 330° |" in t


def test_miniature_cal_chart():
    os.makedirs("out", exist_ok=True)
    out = "out/test_cal.img"
    geo = runner.NOMINAL_GEOMETRY
    bands = [(s, n, 0.006 if w > 0.7 else 0.004, c, p, d, m, st)
             for s, n, w, c, p, d, m, st in card.cal_bands()]
    info = card.build(out, geo, 0x120000, G.MEDIA["bd-re"]["clusters"], bands=bands, r_in=24.70, r_out=24.95,
                      workdir="out/cal", log=lambda *_: None, min_last_mm=0.004)
    try:
        pat = [b for b in info["bands"] if b["section"] in ("P", "D", "N", "M", "C", "P2")]
        assert len(pat) == 44
        for b in pat:
            v = b["verify"]
            assert v["chain_breaks"] == 0, b["name"]
            assert b["gen"]["bridge_failures"] == 0, b["name"]
            assert [d for k, d in enumerate(v["variant_diff_bits"]) if k % 4 in (0, 1)] == [0] * 8, b["name"]
            assert max(p["amp_frame"] for p in v["patterns"]) > 0.57, b["name"]
        # the burned area fractions really are the requested ones (dither, minus the notch)
        half = next(b for b in pat if b["name"].startswith("R 50"))
        f = {p["name"]: p["frames"] for p in half["verify"]["patterns"]}
        frac = f["R620"] / sum(f.values())
        assert abs(frac - 0.5 * (1 - 4 / 360)) < 0.02, f
    finally:
        for b in info["bands"]:
            if "job" in b:
                for path in (b["job"]["states"], b["job"]["map"]["path"]):
                    if os.path.exists(path):
                        os.unlink(path)
        for path in (out, out + ".card.json"):
            os.unlink(path)
        os.rmdir(out + ".card")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print(k, "OK")

