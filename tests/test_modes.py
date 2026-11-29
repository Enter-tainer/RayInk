"""Generator options, end to end on a small multi-colour job: every mode must keep the
hand-over chain intact, lock every colour and stay identical under the block-end drive variants."""
import filecmp
import os

import numpy as np

from rayink import art, runner

PALETTE = art.patterns_for(art.DEFAULT_K)          # R, G, B, dark
OUT = "out/test_modes"


def test_parallel_finishing_matches_ordered_finishing(tmp_path):
    # Two complete speculative chains and a partial one, with the actual incoming
    # state carried across both boundaries. Exercise the non-default drive strategy,
    # both continuous and reset link modes, and opt-in bis_suffix without requiring
    # high core counts.
    def generate(link, finish_mode, bis_suffix=False):
        path = tmp_path / f"{link}-{finish_mode}-{int(bis_suffix)}.img"
        job = dict(geometry=runner.NOMINAL_GEOMETRY, palette=PALETTE, clusters=35,
                   phase=dict(zone_um=50.0), lock=dict(g_m=3, beam_in=5.0, bis_suffix=bis_suffix),
                   strategy=dict(criterion="peak", placeholder=1, tie=1),
                   link=link, threads=4, finish_mode=finish_mode, finish_chain=16,
                   batch_clusters=35, out=str(path))
        stats = runner.generate(job, quiet=True)
        del stats["seconds"]
        return path, stats

    for link, bis_suffix in (("continuous", False), ("reset", False), ("continuous", True)):
        parallel, parallel_stats = generate(link, "parallel", bis_suffix)
        ordered, ordered_stats = generate(link, "serial", bis_suffix)
        assert filecmp.cmp(parallel, ordered, shallow=False)
        assert filecmp.cmp(str(parallel) + ".states", str(ordered) + ".states", shallow=False)
        assert parallel_stats == ordered_stats


def _run(name, clusters=24, amp_min=0.58, **kw):
    os.makedirs("out", exist_ok=True)
    rng = np.random.default_rng(4)
    w = rng.integers(1, 64, (4, 64, len(PALETTE)))
    w[..., -1] = 255 - w[..., :-1].sum(axis=-1)      # weights of every cell sum to 255
    w.astype(np.uint8).tofile(OUT + ".map")
    lba0 = kw.pop("lba0_psn", 0x100000)
    geo = kw.pop("geometry", runner.NOMINAL_GEOMETRY)
    r0 = art.radius_of_cluster(geo, (lba0 - 0x100000) // 32)
    job = dict(geometry=geo, lba0_psn=lba0, clusters=clusters, palette=PALETTE,
               phase=dict(zone_um=50.0), fallback=len(PALETTE) - 1, lock=dict(g_m=3, beam_in=5.0),
               map=dict(path=OUT + ".map", nr=4, nt=64, r_in_mm=r0, r_out_mm=r0 + 0.05),
               stripe_tracks=4, out=OUT + ".img")
    job.update(kw)
    g = runner.generate(job, quiet=True)
    v = runner.verify(job, variants_every=6, quiet=True)
    for ext in (".img", ".img.states", ".map"):
        os.unlink(OUT + ext)
    assert g["bridge_failures"] == 0 and g["tail_mismatch"] == 0, (name, g)
    assert v["chain_breaks"] == 0, name
    used = [p for p in v["patterns"] if p["frames"] > 200]
    assert len(used) >= 2, (name, [(p["name"], p["frames"]) for p in v["patterns"]])
    for p in used:
        assert p["amp_coherent"] > amp_min, (name, p)
    block_end = [d for k, d in enumerate(v["variant_diff_bits"]) if k % 4 in (0, 1)]      # end / pre criteria
    assert max(block_end) == 0, (name, v["variant_diff_bits"])
    return g, v


def test_stripes():
    _run("stripes")


def test_dither():
    _run("dither", stripe_tracks=0)


def test_brightness_gate():
    _run("gate", gate_um=200.0)


def test_radial_jitter():
    _run("jitter", phase=dict(zone_um=50.0, track_jitter=1.0, seed=7))


def test_free_running_phase():
    _run("free", phase=dict(zone_um=50.0, mode="free"))


def test_phase_restart_with_chirp():
    _run("track", phase=dict(zone_um=50.0, mode="track", chirp=0.006))


def test_phase_per_frame():
    _run("framejit", phase=dict(zone_um=50.0, mode="free", frame_jitter=1.0, seed=3))


def test_phase_per_dc_block():
    # phase jumps between DC blocks cost a little amplitude at the joints
    for group in (1, 2, 4):
        _run("blockjit%d" % group, amp_min=0.57, phase=dict(zone_um=50.0, mode="free", block_jitter=1.0, block_group=group, seed=5))


def test_variable_pitch_geometry():
    geo = dict(runner.NOMINAL_GEOMETRY, pitch_poly=[-4e-5, 7e-5, -5e-5], poly_r_in_mm=24.0, poly_r_out_mm=58.0)
    _run("cubic", geometry=geo, phase=dict(zone_um=50.0, mode="track", chirp=0.006))
    _run("cubic-aligned", geometry=geo)


def test_link_reset():
    _run("reset", link="reset")


def test_other_drive_model():
    _run("sumsq", strategy=dict(criterion="sumsq", placeholder=1, tie=1))


def test_even_lock_margin():
    _run("gm2", lock=dict(g_m=2, beam_in=5.0))


def test_spare_area_offset():
    _run("lba0", lba0_psn=0x120000)


def test_subframe_color_blocks():
    # 4 DC blocks (~20.6 um) per colour cell along the track, aligned with default block_group=4
    _run("res20_4blk", stripe_tracks=0, color_blocks=4, dither_cells=16384, amp_min=0.56,
         phase=dict(zone_um=50.0, mode="free", block_jitter=1.0, block_group=4, seed=5))


def test_cartesian_map():
    # direct Cartesian image sampling with 4 DC block (~20.6 um) colouring
    os.makedirs("out", exist_ok=True)
    rng = np.random.default_rng(11)
    w = rng.integers(1, 64, (64, 64, len(PALETTE)))
    w[..., -1] = 255 - w[..., :-1].sum(axis=-1)
    w.astype(np.uint8).tofile(OUT + "_cart.map")
    geo = runner.NOMINAL_GEOMETRY
    r0 = art.radius_of_cluster(geo, 0)
    job = dict(geometry=geo, lba0_psn=0x100000, clusters=24, palette=PALETTE,
               phase=dict(zone_um=50.0, mode="free", block_jitter=1.0, block_group=4, seed=5),
               fallback=len(PALETTE) - 1, lock=dict(g_m=3, beam_in=5.0),
               map=dict(path=OUT + "_cart.map", kind="cartesian", w=64, h=64,
                        r_in_mm=r0, r_out_mm=r0 + 0.05, r_fit_mm=r0 + 0.05),
               stripe_tracks=0, color_blocks=4, dither_cells=16384, out=OUT + "_cart.img")
    g = runner.generate(job, quiet=True)
    v = runner.verify(job, variants_every=6, quiet=True)
    for ext in ("_cart.img", "_cart.img.states", "_cart.map"):
        os.unlink(OUT + ext)
    assert g["bridge_failures"] == 0 and g["tail_mismatch"] == 0, g
    assert v["chain_breaks"] == 0, v
    used = [p for p in v["patterns"] if p["frames"] > 200]
    assert len(used) >= 2, [(p["name"], p["frames"]) for p in v["patterns"]]
    for p in used:
        assert p["amp_coherent"] > 0.56, p
    block_end = [d for k, d in enumerate(v["variant_diff_bits"]) if k % 4 in (0, 1)]
    assert max(block_end) == 0, v["variant_diff_bits"]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print(k, "OK")
