"""End-to-end checks of the designer against the drive model.

Run:  PYTHONPATH=. .venv/bin/python -m pytest -q tests   (or execute the file directly)
"""
import os
import numpy as np
import pytest
from rayink import core, runner
from rayink.ref import bdecc, framedesign as fd
from rayink.ref.bdconst import *


def _plan(P, nf, bis, lock=None):
    start = (0, 1, 0, 0, 0, core.NO_M2)
    ph0 = (np.arange(nf) * 1932 + 0.5) / P + 0.0137
    return core.plan_frames(np.arange(nf), bis, ph0, np.full(nf, 1.0 / P), start, lock=lock, reset_memo=True)


def test_planner_matches_every_drive_variant():
    """The DC bits planned by the block planner are exactly the ones every greedy drive
    variant picks (4 criteria x 2 placeholders x 2 tie rules), also with random BIS bytes."""
    rng = np.random.default_rng(11)
    for P in (7.0, 10.336, 12.081, 13.691):
        nf = 80
        bis = rng.integers(0, 256, (nf, 3)).astype(np.uint8)
        r = _plan(P, nf, bis)
        assert r is not None and r["nonrobust"] == 0
        assert np.array_equal(r["rows"][:, list(BIS_BYTE_POS)], bis)
        for crit, ph in core.ALL_STRATEGIES:
            for tie in (0, 1):
                cbs, dc, st, mg = core.modulate(r["rows"], strategy=core.strategy_code(crit, ph, tie))
                d = dc != r["dc"]
                d[-1, -1] = False               # last DC bit looks into frames that do not exist here
                assert not d.any(), (P, crit, ph, tie, int(d.sum()))


def test_substitution_parse_regression():
    """Period 8.82 with all-zero BIS once produced "11","01" followed by the 110111 substitution
    word; the modulator substitutes one word earlier, so the planned parse was wrong."""
    nf = 60
    r = _plan(8.82, nf, np.zeros((nf, 3), np.uint8))
    for crit in ("end", "pre"):
        for ph in (0, 1):
            cbs, dc, st, mg = core.modulate(r["rows"], strategy=core.strategy_code(crit, ph, 0))
            d = dc != r["dc"]
            d[-1, -1] = False
            assert not d.any(), (crit, ph, np.argwhere(d).tolist()[:4])


def test_planner_efficiency():
    """Designed frames reach >= 93 % of the amplitude of the best unconstrained binary pattern."""
    for P in (10.336, 12.081, 13.691):
        nf = 60
        r = _plan(P, nf, np.zeros((nf, 3), np.uint8))
        cbs, dc, st, mg = core.modulate(r["rows"])
        y = 1.0 - 2.0 * (np.cumsum(cbs.astype(np.int64)) & 1)
        c = fd.grating_weights(0, nf * 1932, P, 0.0137)
        eff = (y * c).sum() / np.abs(c).sum()
        assert eff > 0.93, (P, eff)
        rds = np.cumsum(y)
        assert np.abs(rds).max() <= 14


def test_cluster_pipeline(tmp="out/test_pipeline"):
    """generate -> independent standard encoding -> all designed bytes land where planned,
    the hand-over chain is consistent and the grating is coherent over all clusters."""
    os.makedirs("out", exist_ok=True)
    job = dict(geometry=runner.NOMINAL_GEOMETRY, clusters=12, palette=[dict(name="G", period_cb=12.081)],
               phase=dict(zone_um=50.0), out=tmp + ".img", lock=dict(g_m=3, beam_in=5.0))
    g = runner.generate(job, quiet=True)
    assert g["bridge_failures"] == 0 and g["tail_mismatch"] == 0
    v = runner.verify(job, variants_every=3, quiet=True)
    assert v["chain_breaks"] == 0
    assert max(v["variant_diff_bits"]) == 0
    p = v["patterns"][0]
    assert p["amp_coherent"] > 0.59 and abs(p["amp_coherent"] - p["amp_frame"]) < 2e-3
    # the image is plain user data: the independent Python reference chain (EDC, scrambler,
    # RS, interleave, BIS, 17PP, greedy DC) must write exactly the same channel bits
    from rayink.ref import pp17
    user = open(tmp + ".img", "rb").read(65536)
    rows = bdecc.ecc_cluster(user, 0x100000)
    assert np.array_equal(rows, core.ecc_cluster(user, 0x100000))
    # channel state at the first frame (after the run-in), as recorded by the generator
    lv, rds, prev, term = np.fromfile(tmp + ".img.states", dtype="<i4", count=4).tolist()
    a_cbs, a_dc, a_st, _ = pp17.modulate_cluster(rows[:12], state=pp17.State(lv, rds, prev, bool(term)))
    b_cbs, b_dc, b_st, _ = core.modulate(rows[:12], state=(lv, rds, prev, term))
    assert np.array_equal(a_cbs, b_cbs) and np.array_equal(a_dc, b_dc)
    # and the written pattern of a designed frame is the target grating
    y = 1.0 - 2.0 * (np.cumsum(a_cbs.astype(np.int64)) & 1)
    spec = np.abs(np.fft.rfft(y[1932 * 2:1932 * 10]))
    k = int(np.argmax(spec[1:])) + 1
    period = (1932 * 8) / k
    assert abs(period - 12.081) < 0.03, period          # FFT bin = 0.01, zone detuning <= 0.013
    for ext in (".img", ".img.states"):
        os.unlink(tmp + ext)



def test_cpu_bis_suffix_pipeline(tmp="out/test_cpu_suf"):
    os.makedirs("out", exist_ok=True)
    job = dict(geometry=runner.NOMINAL_GEOMETRY, clusters=12, palette=[dict(name="G", period_cb=12.081)],
               phase=dict(zone_um=50.0), out=tmp + ".img", lock=dict(g_m=3))
    g = runner.generate(job, bis_suffix=True, quiet=True)
    assert g["bridge_failures"] == 0 and g["tail_mismatch"] == 0
    assert g["score"] > 0
    v = runner.verify(job, variants_every=3, quiet=True)
    assert v["chain_breaks"] == 0
    assert max(v["variant_diff_bits"]) == 0
    assert v["patterns"][0]["amp_coherent"] > 0.59
    for ext in (".img", ".img.states"):
        os.unlink(tmp + ext)


def test_gpugen_pipeline(tmp="out/test_gpugen"):
    """Optional CUDA generator check: skipped if out/rayink_gpugen.{dll,so} is not built."""
    dll = "out/rayink_gpugen.dll" if os.name == "nt" else "out/librayink_gpugen.so"
    if not os.path.exists(dll):
        pytest.skip("CUDA generator library not built (%s)" % dll)
    os.makedirs("out", exist_ok=True)
    job = dict(geometry=runner.NOMINAL_GEOMETRY, clusters=12, palette=[dict(name="G", period_cb=12.081)],
               phase=dict(zone_um=50.0), out=tmp + ".img", lock=dict(g_m=3, beam_in=5.0))
    g = runner.generate_gpu(job, dll=dll, batch=12, warmup=4, quiet=True)
    assert g["bridge_failures"] == 0 and g["tail_mismatch"] == 0
    assert g["score"] > 0
    v = runner.verify(job, variants_every=3, quiet=True)
    assert v["chain_breaks"] == 0
    assert max(v["variant_diff_bits"]) == 0
    assert v["patterns"][0]["amp_coherent"] > 0.59
    for ext in (".img", ".img.states"):
        os.unlink(tmp + ext)

    g_suf = runner.generate_gpu(job, dll=dll, batch=12, warmup=4, bis_suffix=True, quiet=True)
    assert g_suf["bridge_failures"] == 0 and g_suf["tail_mismatch"] == 0
    assert g_suf["score"] > 0
    v_suf = runner.verify(job, variants_every=3, quiet=True)
    assert v_suf["chain_breaks"] == 0
    assert max(v_suf["variant_diff_bits"]) == 0
    assert v_suf["patterns"][0]["amp_coherent"] > 0.59
    for ext in (".img", ".img.states"):
        os.unlink(tmp + ext)

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print(k, "OK")
