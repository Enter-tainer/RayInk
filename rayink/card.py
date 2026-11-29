"""Ring test card (second version): every band is a full circle, so nothing depends on how well
the disc geometry is known -- except the five "index" rings, whose only purpose is to show it.

The card answers, on a real disc, the questions the simulation cannot:

  A  primaries and mixtures in the recommended mode (phase diversity along the track)
  B  tone reproduction: grey steps and saturation ramps
  C  the diversity ladder: one colour written with coarser and coarser phase cells
     -> where does grain (speckle of a point-like light source) become visible?
  D  deterministic modes: they are only clean if the drive chooses the DC bits of the parity
     frames exactly as assumed, so each band assumes another drive model
     -> a band that looks perfectly even identifies the drive
  I  index rings: four spokes at the same model azimuth in each of five rings
     -> spokes that line up along a radius confirm the geometry, a rotation measures the twist

Every band is generated as its own job (own phase model, own assumed drive) into one image.
At a band boundary the first cluster starts from a channel state the generator did not predict;
it re-locks within that cluster, at worst with the opposite polarity for the whole band, which is
invisible.  `<out>.card.json` records the layout, the jobs and the verification of every band.
"""
import json
import os

import numpy as np

from . import art, geometry, runner
from .ref.bdconst import DATA_ZONE_R0_MM, TRACK_PITCH_NM

DIV = dict(mode="free", block_jitter=1.0, block_group=4)          # the default since 2026-11-22
DET = dict(mode="track", chirp=0.008)                             # deterministic radial diffuser


def _drive(crit="end", ph=0, tie=0, link="continuous"):
    return dict(strategy=dict(criterion=crit, placeholder=ph, tie=tie), link=link)


def default_bands():
    """[(section, name, width in mm, content, phase model, assumed drive)]

    content: ("pattern", palette index) | ("srgb", (r, g, b)) | ("area", (r, g, b, k)) | ("index",)"""
    b = [("I", "index 1", 0.6, ("index",), DIV, {})]
    for nm, c in (("R", 0), ("G", 1), ("B", 2), ("dark", 3)):
        b.append(("A", "pure " + nm, 1.0, ("pattern", c), DIV, {}))
    for nm, c in (("white", (1, 1, 1)), ("cyan", (0, 1, 1)), ("magenta", (1, 0, 1)), ("yellow", (1, 1, 0))):
        b.append(("A", nm, 1.0, ("srgb", c), DIV, {}))
    b.append(("I", "index 2", 0.6, ("index",), DIV, {}))
    for i in range(8):
        v = (i + 1) / 8
        b.append(("B", "grey %d/8" % (i + 1), 0.5, ("srgb", (v, v, v)), DIV, {}))
    for nm, c in (("red", (1, 0, 0)), ("green", (0, 1, 0)), ("blue", (0, 0, 1))):
        for i in range(4):
            s = (i + 1) / 4
            b.append(("B", "%s saturation %d/4" % (nm, i + 1), 1 / 3, ("srgb", tuple(1 - s + s * x for x in c)), DIV, {}))
    b.append(("I", "index 3", 0.6, ("index",), DIV, {}))
    for nm, ph in (("random phase per track on aligned zones (first card)", dict(zone_um=50.0, track_jitter=1.0)),
                   ("random phase per frame, 144 um", dict(mode="free", frame_jitter=1.0)),
                   ("random phase per 8 DC blocks, 41 um", dict(mode="free", block_jitter=1.0, block_group=8)),
                   ("random phase per 4 DC blocks, 21 um", dict(mode="free", block_jitter=1.0, block_group=4)),
                   ("random phase per 2 DC blocks, 10 um", dict(mode="free", block_jitter=1.0, block_group=2)),
                   ("random phase per DC block, 5 um", dict(mode="free", block_jitter=1.0, block_group=1))):
        b.append(("C", "G, " + nm, 0.7, ("pattern", 1), ph, {}))
    for nm, dr in (("block-end |RDS|, tie -> 0, continuous", _drive()),
                   ("block-end |RDS|, tie -> 1", _drive(tie=1)),
                   ("block-end |RDS|, placeholder 1", _drive(ph=1)),
                   ("|RDS| before the next DC bit", _drive("pre")),
                   ("peak |RDS|", _drive("peak")),
                   ("sum of squares", _drive("sumsq")),
                   ("block-end |RDS|, reset at every RUB", _drive(link="reset")),
                   ("sum of squares, reset at every RUB", _drive("sumsq", link="reset"))):
        b.append(("D", "G deterministic, drive: " + nm, 0.5, ("pattern", 1), DET, dr))
    b.append(("D", "G free-running, no diversity", 0.5, ("pattern", 1), dict(mode="free"), {}))
    b.append(("D", "G aligned zones", 0.5, ("pattern", 1), dict(zone_um=50.0), {}))
    b.append(("I", "index 4", 0.6, ("index",), DIV, {}))
    b.append(("I", "index 5", 0.0, ("index",), DIV, {}))            # width 0: takes what is left (at least 1 mm)
    return b


# ---- pure-red card: the phase-cell ladder ------------------------------------------------
# One variable only: how often the grating phase is re-randomised along the track
# (`block_group`).  Long cells keep the red saturated but speckle under a small light source,
# short cells are smooth but pale.  The bands are pure R620, 2 mm wide, two runs at two radii.
RED_LEVELS = ((0, None), (1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (6, 8))     # (notch code, block_group)
RED_NAMES = {0: "no phase diversity (free-running)",
             1: "one phase per DC block, 5.1 um",
             2: "one per 2 DC blocks, 10.3 um",
             3: "one per 3 DC blocks, 15.4 um",
             4: "one per 4 DC blocks, 20.6 um",
             5: "one per 6 DC blocks, 30.9 um",
             6: "one per 8 DC blocks, 41.1 um"}
RED_WIDTH_MM = 2.0
RED_RUNS = 2

# ---- colour-calibration chart -----------------------------------------------------------
# One burn that measures several things at once (`docs/cal_card.md`):
#   P   the four primaries, from which the fit gets P_i              (1 mm, repeated at P2)
#   D   density steps per primary, to check that area mixing is linear
#   N   a neutral ramp spaced in L* (the ColorChecker's own neutral steps), for white balance
#   M   the three mixtures plus white, to cross-check the inverse
#   C   the 18 chromatic patches of an X-Rite ColorChecker, requested as sRGB: a standard
#       reference set (skin tones included) that also tests the whole mixer end to end
# The P/D/N/M patches carry a dark notch with their running number; the ColorChecker row does not
# (its colours identify it) and the outer repeat of the primaries does not either (it is the same
# content at another radius, there to expose camera vignetting).
CAL_MARK_STEP = 1.0 / 24               # 15 degrees: 24 codes, one notch per patch
DARK_Y_FRAC = 1 / 31.5                 # white:dark of the current default (docs/palette.txt)


def _neutral_frac(L):
    """(R, G, B, dark) area fractions of a neutral of lightness L* on this disc"""
    y = ((L + 16) / 116) ** 3
    a = float(np.clip((y - DARK_Y_FRAC) / (1 - DARK_Y_FRAC), 0.0, 1.0))
    return (a / 3, a / 3, a / 3, 1 - a)


# X-Rite ColorChecker Classic, rows 1-3 (sRGB 8-bit, BabelColor averages): the memory colours
# (skin, sky, foliage, flower) that decide whether a picture "looks right", plus primaries and
# secondaries.  The neutral row is covered by section N.
CAL_CC = (("dark skin", (115, 82, 68)), ("light skin", (194, 150, 130)), ("blue sky", (98, 122, 157)),
          ("foliage", (87, 108, 67)), ("blue flower", (133, 128, 177)), ("bluish green", (103, 189, 170)),
          ("orange", (214, 126, 44)), ("purplish blue", (80, 91, 166)), ("moderate red", (193, 90, 99)),
          ("purple", (94, 60, 108)), ("yellow green", (157, 188, 64)), ("orange yellow", (224, 163, 46)),
          ("blue", (56, 61, 150)), ("green", (70, 148, 73)), ("red", (175, 54, 60)), ("yellow", (231, 199, 31)),
          ("magenta", (187, 86, 149)), ("cyan", (8, 133, 161)))


def _cal_patches():
    p = []
    for i, nm in enumerate(("R", "G", "B", "dark (fog)")):
        p.append(("P", "pure " + nm, 0.8, ("pattern", i)))
    for i, nm in enumerate(("R", "G", "B")):
        for pct in (25, 50, 75):
            f = [0.0, 0.0, 0.0, 1 - pct / 100]
            f[i] = pct / 100
            p.append(("D", "%s %d %%, dark %d %%" % (nm, pct, 100 - pct), 0.5, ("area", tuple(f))))
    for L in (96, 81, 66, 51, 36):
        p.append(("N", "neutral L* %d" % L, 0.5, ("area", _neutral_frac(L))))
    for nm, f in (("cyan (G+B)", (0, 0.5, 0.5, 0)), ("magenta (R+B)", (0.5, 0, 0.5, 0)),
                  ("yellow (R+G)", (0.5, 0.5, 0, 0)), ("white (R=G=B)", (1 / 3, 1 / 3, 1 / 3, 0))):
        p.append(("M", nm, 0.5, ("area", f)))
    for nm, rgb in CAL_CC:
        p.append(("C", "ColorChecker " + nm, 0.6, ("srgb", rgb)))
    for i, nm in enumerate(("R", "G", "B", "dark (fog)")):
        p.append(("P2", "pure %s, outer repeat" % nm, 0.8, ("pattern", i)))
    return tuple(p)


CAL_PATCHES = _cal_patches()

INDEX_SPOKES = ((0.0, (255, 0, 0, 0)), (0.25, (0, 255, 0, 0)), (0.5, (0, 0, 255, 0)), (0.75, (85, 85, 85, 0)))
INDEX_HALF_WIDTH = 1.5 / 360          # turns
INDEX_NT = 1440

# band code written into the band itself: one dark notch at azimuth code * 45 degrees, so that a
# photograph says which band it is without counting rings.  One notch per band, never two, so
# neighbouring bands can never merge into a bar; the notches of neighbouring bands are 45 deg apart.
MARK_STEP_TURNS = 0.125
MARK_HALF_WIDTH = 2.0 / 360           # 4 degrees wide
MARK_CELLS = 12


def red_bands(K=art.DEFAULT_K, wavelengths=art.DEFAULT_WAVELENGTHS, runs=RED_RUNS, width_mm=RED_WIDTH_MM):
    """[(section, name, width, content, phase, drive, mark)] of the pure-red card.

    Every content band is `width_mm` of pure R620 at one `block_group`, and repeats the same
    ladder `runs` times at other radii (run A, B, ...) so that a reading at one radius can be
    checked at another.  `mark` is the band code the band writes into itself as a dark notch."""
    red = int(round(wavelengths[0]))
    b = [("I", "index 1", 0.6, ("index",), DIV, {}, None)]
    for run in range(runs):
        for code, group in RED_LEVELS:
            phase = dict(mode="free") if group is None else dict(mode="free", block_jitter=1.0, block_group=group)
            b.append(("L", "R%d, %s, run %s" % (red, RED_NAMES[code], "ABC"[run]), width_mm,
                      ("pattern", 0), phase, {}, code))
        b.append(("I", "index %d" % (run + 2), 0.6, ("index",), DIV, {}, None))
    return b


def _srgb01(c):
    """sRGB content as 0..1, whether it was given in 0..1 or as 8-bit values"""
    c = np.asarray(c, dtype=np.float64)
    return c / 255.0 if c.max() > 1.0 else c


def _weights(frac):
    """uint8 mixture weights summing to exactly 255 for area fractions (R, G, B, dark)"""
    w = np.floor(255 * np.asarray(frac, dtype=np.float64) + 0.5).astype(np.int64)
    w[:3] = np.clip(w[:3], 0, 255)
    w[3] = 255 - w[:3].sum()
    while w[3] < 0:                                        # rounding may overshoot by one count
        i = int(np.argmax(w[:3]))
        w[i] -= 1
        w[3] += 1
    return w.astype(np.uint8)


def mark_azimuth(code, step=MARK_STEP_TURNS):
    """azimuth (turns) of the dark notch that identifies a band"""
    return code * step


def _mark_map(code, base=(255, 0, 0, 0), nt=INDEX_NT, step=MARK_STEP_TURNS):
    """Mixture weights of one band: `base` everywhere except one solid dark notch at
    `mark_azimuth(code, step)`.  Nothing is dithered, so the notch is a clean dark sector and
    the rest of the band is exactly the requested mixture."""
    base = np.asarray(base, dtype=np.uint8)
    w = np.zeros((1, nt, base.size), dtype=np.uint8)
    w[...] = base
    az = (np.arange(nt) + 0.5) / nt
    d = np.abs((az - mark_azimuth(code, step) + 0.5) % 1.0 - 0.5)
    sel = d <= MARK_HALF_WIDTH
    w[0, sel] = 0
    w[0, sel, base.size - 1] = 255
    return w


def mark_text(code, step=MARK_STEP_TURNS):
    """azimuth of the dark notch of a band code, for the layout table"""
    return "-" if code is None else "%d°" % round(mark_azimuth(code, step) * 360)


def cal_bands():
    """[(section, name, width, content, phase, drive, mark, mark step)] of the colour-calibration
    chart.  Sections P/D/N/M are ("area", fractions) or ("pattern", i) with exact, known area
    fractions; section C is ("srgb", colour), the ColorChecker chromatic patches requested through
    the current palette.  `docs/cal_card.md` lists what every section is for."""
    b = [("I", "index 1", 0.6, ("index",), DIV, {}, None, CAL_MARK_STEP)]
    code, seen, rings = 0, set(), 1
    for sec, name, width, content in CAL_PATCHES:
        if sec not in seen:
            seen.add(sec)
            if sec in ("M", "P2"):                # separate the fit patches, the standard set and the repeat
                rings += 1
                b.append(("I", "index %d" % rings, 0.6, ("index",), DIV, {}, None, CAL_MARK_STEP))
        if sec in ("P", "D", "N", "M"):           # these carry their running number as a dark notch
            code += 1
            b.append((sec, name, width, content, DIV, {}, code, CAL_MARK_STEP))
        else:
            b.append((sec, name, width, content, DIV, {}, None, CAL_MARK_STEP))
    return b


def _index_map():
    """dark ring with four spokes: R at azimuth 0, G at 1/4 turn, B at 1/2, white at 3/4"""
    w = np.zeros((1, INDEX_NT, 4), dtype=np.uint8)
    w[..., 3] = 255
    az = (np.arange(INDEX_NT) + 0.5) / INDEX_NT
    for a0, weights in INDEX_SPOKES:
        d = np.abs((az - a0 + 0.5) % 1.0 - 0.5)
        w[0, d <= INDEX_HALF_WIDTH] = weights
    return w


def layout(geo, lba0_psn, user_clusters, bands=None, r_in=None, r_out=None, min_last_mm=1.0, scale=1.0):
    """Place the bands: list of dicts with radii and cluster ranges (relative to LBA 0).
    A band of width 0 (the last one) takes the radial range that is left, at least `min_last_mm`.
    `scale` multiplies all band widths (0.5: a card of half the radial extent, quicker to generate
    and burn; the last index ring then ends where the card ends, not at the end of the user area)."""
    bands = default_bands() if bands is None else bands
    sp = geometry.Spiral(geo)
    off = geometry.zone_offset(lba0_psn)
    r_first, r_last = float(sp.radius_of_cluster(off)), float(sp.radius_of_cluster(off + user_clusters))
    r = max(r_in or r_first, r_first)
    fixed = sum(w for _s, _n, w, *_ in bands) * scale
    min_last_mm = min_last_mm * scale
    r_end = min(r_out or (r_last if scale == 1.0 else r + fixed + min_last_mm), r_last)
    if r + fixed + min_last_mm > r_end + 1e-9:
        raise ValueError("the card needs %.2f mm, only %.2f mm available" % (fixed + min_last_mm, r_end - r))
    out = []
    c0 = int(np.ceil(float(sp.cluster_of_radius(r)) - 1e-9)) - off
    for sec, name, width, content, phase, drive, *rest in bands:
        r1 = r + width * scale if width > 0 else r_end
        c1 = min(int(np.ceil(float(sp.cluster_of_radius(r1)) - 1e-9)) - off, user_clusters)
        out.append(dict(section=sec, name=name, r_in_mm=float(sp.radius_of_cluster(off + c0)),
                        r_out_mm=float(sp.radius_of_cluster(off + c1)), first_cluster=c0, clusters=c1 - c0,
                        content=list(content), phase=phase, drive=drive,
                        mark=rest[0] if len(rest) > 0 else None,
                        mark_step=rest[1] if len(rest) > 1 else MARK_STEP_TURNS))
        r, c0 = r1, c1
    return out


def build(out, geo, lba0_psn, user_clusters, K=art.DEFAULT_K, wavelengths=art.DEFAULT_WAVELENGTHS,
          dark_period=art.DEFAULT_DARK_PERIOD, light="planck:6500", lock=None, workdir="out/cal", bands=None,
          r_in=None, r_out=None, threads=0, verify=True, log=print, min_last_mm=1.0, scale=1.0, layout_only=False,
          finish_mode="auto", finish_chain=0, batch_clusters=0):
    """Generate the card image `out` and `<out>.card.json` (`layout_only`: plan it, write nothing)."""
    lock = lock or art.default_lock()
    palette = art.patterns_for(K, wavelengths, dark_period, geo["cb_nm"])
    cal_geo = dict(r0_mm=DATA_ZONE_R0_MM, track_pitch_um=TRACK_PITCH_NM / 1000, cb_nm=geo["cb_nm"], theta0_turns=0.0)
    plan = layout(geo, lba0_psn, user_clusters, bands, r_in, r_out, min_last_mm, scale)
    info = dict(image=out, clusters=plan[-1]["first_cluster"] + plan[-1]["clusters"], lba0_psn=lba0_psn, geometry=geo,
                K=K, palette=palette, index_spokes_turns=[a for a, _ in INDEX_SPOKES], bands=plan)
    if layout_only:
        return info
    side = out + ".card"
    os.makedirs(side, exist_ok=True)
    with open(out, "wb") as f:                                  # dark filler in front of the card is not needed:
        f.truncate(0)                                           # bands start at LBA 0 unless r_in was given
    mixers = {}
    total = sum(b["clusters"] for b in plan)
    done = 0
    for i, b in enumerate(plan):
        tag = "%02d" % i
        kind = b["content"][0]
        log("[%2d/%d] r = %.3f .. %.3f mm  %6d clusters  %s: %s" % (
            i + 1, len(plan), b["r_in_mm"], b["r_out_mm"], b["clusters"], b["section"], b["name"]))
        if b["clusters"] <= 0:
            continue
        phase = dict(zone_um=50.0, seed=i + 1, **{k: v for k, v in b["phase"].items() if k != "zone_um"})
        strategy = b["drive"].get("strategy")
        if kind in ("pattern", "area"):
            base = np.zeros(4, dtype=np.uint8)
            if kind == "pattern":
                base[b["content"][1]] = 255
            else:                                               # exact, known area fractions
                base = _weights(b["content"][1])
            if b.get("mark") is None:
                weights = base.reshape(1, 1, 4)
            else:                                               # the band writes its own code
                weights = _mark_map(b["mark"], base, step=b.get("mark_step", MARK_STEP_TURNS))
        elif kind == "index":
            weights = _index_map()
        else:
            key = json.dumps([b["phase"], strategy], sort_keys=True)
            if key not in mixers:
                cal = art.calibrate_palette(palette, K, cal_geo, lock, strategy, light, workdir,
                                            phase=dict(zone_um=50.0, **{k: v for k, v in b["phase"].items() if k != "zone_um"}))
                mixers[key] = art.mixer_from_calibration(cal, light)
            rgb01 = _srgb01(b["content"][1])              # the chart stores 8-bit sRGB values
            weights = art.fractions_to_weights(mixers[key].fractions(rgb01))[None, None, :]
        b["weights"] = [int(x) for x in weights.reshape(-1, 4)[0]] if kind != "index" else "index"
        weights.tofile(os.path.join(side, tag + ".map"))
        job = dict(geometry=geo, lba0_psn=lba0_psn, first_cluster=b["first_cluster"], clusters=b["clusters"],
                   palette=palette, phase=phase, fallback=3, lock=lock, out=out,
                   states=os.path.join(side, tag + ".states"),
                   map=dict(path=os.path.join(side, tag + ".map"), nr=weights.shape[0], nt=weights.shape[1],
                            r_in_mm=0.0, r_out_mm=100.0),
                   stripe_tracks=300 if phase.get("mode", "aligned") == "aligned" else 0, threads=threads,
                   link=b["drive"].get("link", "continuous"))
        if finish_mode and finish_mode != "auto":
            job["finish_mode"] = finish_mode
        if finish_chain:
            job["finish_chain"] = int(finish_chain)
        if batch_clusters:
            job["batch_clusters"] = int(batch_clusters)
        if strategy:
            job["strategy"] = strategy
        b["job"] = job
        b["gen"] = runner.generate(job, quiet=True)
        if verify:
            v = runner.verify(job, variants_every=max(1, b["clusters"] // 8), quiet=True)
            b["verify"] = dict(chain_breaks=v["chain_breaks"], variant_diff_bits=v["variant_diff_bits"],
                               designed_bits_checked=v["designed_bits_checked"],
                               patterns=[dict(name=p["name"], frames=p["frames"], amp_frame=p["amp_frame"],
                                              amp_coherent=p["amp_coherent"]) for p in v["patterns"] if p["frames"]])
        done += b["clusters"]
        log("        done: %d of %d clusters, %.0f clusters/s, non-robust decisions %d, bridge failures %d" % (
            done, total, b["clusters"] / max(b["gen"]["seconds"], 1e-9), b["gen"]["nonrobust_decisions"], b["gen"]["bridge_failures"]))
    json.dump(info, open(out + ".card.json", "w"), indent=1)
    return info


def table(info):
    """Markdown table of the layout (radii as the generator's geometry puts them)."""
    rows = ["| # | 半径 (mm) | 宽 (mm) | 区 | 内容 | 暗标记 |", "|---|---|---|---|---|---|"]
    for i, b in enumerate(info["bands"]):
        rows.append("| %d | %.2f – %.2f | %.2f | %s | %s | %s |" % (
            i + 1, b["r_in_mm"], b["r_out_mm"], b["r_out_mm"] - b["r_in_mm"], b["section"], b["name"],
            mark_text(b.get("mark"), b.get("mark_step", MARK_STEP_TURNS))))
    return "\n".join(rows)


def _display_colour(b, palette, K, cb_nm):
    """rough screen colour of a band at the design viewing angle (for the legend only)"""
    from . import optics

    def line(lam):                       # monochromatic light of wavelength lam -> sRGB, clipped
        if not 380 <= lam <= 700:
            return (30, 30, 34)
        rgb = optics.cmf(np.array([lam]))[0] @ optics.M_XYZ2RGB.T
        rgb = np.clip(rgb / max(rgb.max(), 1e-9), 0, 1)
        return tuple(int(255 * v ** (1 / 2.2)) for v in rgb)

    kind = b["content"][0]
    if kind == "pattern":
        return line(K * cb_nm * palette[b["content"][1]]["period_cb"])
    if kind == "area":                                   # known area fractions: blend in linear light
        cols = [line(K * cb_nm * palette[i]["period_cb"]) for i in range(3)] + [(30, 30, 34)]
        lin = sum(f * (np.asarray(c, dtype=np.float64) / 255.0) ** 2.2 for f, c in zip(b["content"][1], cols))
        return tuple(int(255 * v ** (1 / 2.2)) for v in np.clip(lin, 0, 1))
    if kind == "srgb":
        return tuple(int(255 * v) for v in _srgb01(b["content"][1]))
    return (30, 30, 34)


def legend(info, path, size=1500):
    """Picture of the card as the generator's geometry lays it out: rings in their nominal
    colours at the design angle, index spokes, and band numbers along one radius."""
    from PIL import Image, ImageDraw
    cb = info["geometry"]["cb_nm"]
    scale = size / 2 / 60.0                                   # px per mm, disc radius 60 mm
    im = Image.new("RGB", (size, size), (248, 248, 248))
    d = ImageDraw.Draw(im)
    c = size / 2

    def circle(r, fill):
        d.ellipse([c - r * scale, c - r * scale, c + r * scale, c + r * scale], fill=fill)

    circle(60.0, (205, 205, 210))
    for b in reversed(info["bands"]):
        circle(b["r_out_mm"], _display_colour(b, info["palette"], info["K"], cb))
        if b.get("mark") is not None:                         # the band's own dark notch
            ang = 2 * np.pi * mark_azimuth(b["mark"], b.get("mark_step", MARK_STEP_TURNS))
            da = 2 * np.pi * MARK_HALF_WIDTH
            quad = [(c + b["r_in_mm"] * scale * np.cos(ang + s), c + b["r_in_mm"] * scale * np.sin(ang + s))
                    for s in (-da, da)] + [(c + b["r_out_mm"] * scale * np.cos(ang + s),
                                            c + b["r_out_mm"] * scale * np.sin(ang + s)) for s in (da, -da)]
            d.polygon(quad, fill=(28, 28, 32))
    circle(info["bands"][0]["r_in_mm"], (205, 205, 210))
    circle(7.5, (248, 248, 248))
    # index spokes: azimuth increases clockwise on screen when the disc is seen from the data side
    cols = ((230, 40, 40), (40, 200, 60), (60, 80, 240), (240, 240, 240))
    for b in info["bands"]:
        if b["content"][0] != "index":
            continue
        for (a0, _w), col in zip(INDEX_SPOKES, cols):
            for da in np.linspace(-INDEX_HALF_WIDTH, INDEX_HALF_WIDTH, 9):
                ang = 2 * np.pi * (a0 + da)
                p0 = (c + b["r_in_mm"] * scale * np.cos(ang), c + b["r_in_mm"] * scale * np.sin(ang))
                p1 = (c + b["r_out_mm"] * scale * np.cos(ang), c + b["r_out_mm"] * scale * np.sin(ang))
                d.line([p0, p1], fill=col, width=3)
    # band numbers on a staircase to the upper left
    for i, b in enumerate(info["bands"]):
        rm = (b["r_in_mm"] + b["r_out_mm"]) / 2
        ang = np.deg2rad(200 + 55 * ((i % 6) / 5))
        x, y = c + rm * scale * np.cos(ang), c + rm * scale * np.sin(ang)
        d.text((x - 6, y - 5), str(i + 1), fill=(255, 255, 255) if sum(_display_colour(b, info["palette"], info["K"], cb)) < 380 else (0, 0, 0))
    im.save(path)
