"""Fit the four primary XYZ vectors of a burned disc from a photograph of the calibration chart.

The chart (`rayink/card.py::cal_bands`) is a set of full-circle bands, each with an exact,
known area fraction of the four patterns (R, G, B, dark).  A photograph of the burnt disc
therefore gives, for every patch, one measured XYZ and one known mixture:

    XYZ_j = sum_i a_ji * P_i ,   sum_i a_ji = 1

Because the rows of `a` sum to one, the four columns are linearly dependent: shifting every P_i by
the same vector leaves every XYZ_j unchanged.  So `P_K` is taken from the pure dark patch (a known
area of 1) and the three chromatic primaries are fitted by least squares on the rest.

Sampling uses the **median** over each annulus: the dark notch of every patch is 1.1 % of its area,
so the median ignores it and the effective area of a patch is simply its mixing weight (weights/255),
not the notch-inclusive fraction.  No azimuth reference is needed, so the photograph may be rotated
arbitrarily; only the disc centre and one radius have to be given.
"""
import json

import numpy as np

from . import optics

WHITE_PATCH = 9                 # side of the box sampled around an explicit white reference

# ROMM RGB (ProPhoto) primaries, D50.  Wide enough for the disc's own primaries, which are well
# outside sRGB: the pure G band has negative red and blue in sRGB, so an sRGB photograph clips it.
PROPHOTO_XYZ = np.array([[0.7976749, 0.1351917, 0.0313534],
                         [0.2880402, 0.7118741, 0.0000857],
                         [0.0000000, 0.0000000, 0.8252100]])
SPACES = {"srgb": optics.M_RGB2XYZ, "prophoto": PROPHOTO_XYZ}


def load_photo(path, space="srgb"):
    """photograph -> (h, w, 3) float array in 0..1, *linear* light.

    `space="srgb"`: an ordinary 8-bit sRGB file, gamma decoded here.  `space="prophoto"`: a
    linear ROMM-RGB (ProPhoto) file, e.g. a 16-bit TIFF exported from a RAW developer.  The disc
    needs the wide space: its green primary is outside sRGB and an sRGB file clips it."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    v = np.asarray(im, dtype=np.float64) / 255.0
    return optics.srgb_to_linear(v) if space == "srgb" else v


def polar(img, centre, mm_per_px):
    """(radius in mm, azimuth in turns, pixel index) for every pixel of the image"""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    dx = xx - centre[0]
    dy = yy - centre[1]
    r = np.hypot(dx, dy) * mm_per_px
    az = (np.arctan2(dy, dx) / (2 * np.pi)) % 1.0
    return r, az, (yy, xx)


def sample_bands(img, centre, mm_per_px, bands, edge=0.3):
    """median *linear* RGB of every band's annulus (`img` from `load_photo`).

    `edge` trims that fraction of the band width on both sides (blur and the notch corners).
    The median ignores the 4-degree dark notch, so the effective area of a patch is its mixing
    weight (weights/255) and no azimuth reference is needed.  Returns (names, rgb, pixel counts)."""
    r, _az, _ = polar(img, centre, mm_per_px)
    names, out, counts, clipped = [], [], [], []
    for b in bands:
        if b["content"][0] == "index":
            continue
        w = b["r_out_mm"] - b["r_in_mm"]
        lo, hi = b["r_in_mm"] + edge * w, b["r_out_mm"] - edge * w
        sel = (r >= lo) & (r <= hi)
        n = int(sel.sum())
        if n < 100:
            raise ValueError("band %s has only %d pixels: check --centre / --edge" % (b["name"], n))
        px = img[sel]
        names.append(b["name"])
        out.append(np.median(px, axis=0))
        rail = (px <= 1e-6) | (px >= 0.999)          # 0 or 1 on any channel: the file clipped
        clipped.append(float(rail.any(axis=1).mean()))
        counts.append(n)
    return names, np.asarray(out), np.asarray(counts), np.asarray(clipped)


def white_gains(rgb_white, light, space="srgb"):
    """diagonal gains that map a measured white (linear RGB of `space`) onto the illuminant's white"""
    want = np.linalg.inv(SPACES[space]) @ optics.white_xyz(light)       # RGB of that white in `space`
    return want / np.maximum(rgb_white, 1e-6)


def sample_white(img, px):
    """median *linear* RGB of a small box around pixel `px` (a grey/white card in the same shot)"""
    h, w = img.shape[:2]
    x, y = int(px[0]), int(px[1])
    x0, x1 = max(x - WHITE_PATCH, 0), min(x + WHITE_PATCH + 1, w)
    y0, y1 = max(y - WHITE_PATCH, 0), min(y + WHITE_PATCH + 1, h)
    if x1 - x0 < 3 or y1 - y0 < 3:
        raise ValueError("the white reference box falls outside the photograph")
    return np.median(img[y0:y1, x0:x1].reshape(-1, 3), axis=0)


def fit_primaries(xyz, areas):
    """(n,3) measured XYZ + (n,4) area fractions -> (4,3) primaries and the residuals.

    P_K is read off the patch that is pure dark (area 1); the three chromatic primaries come from
    a least-squares solve of the rest, with the dark contribution subtracted."""
    xyz = np.asarray(xyz, dtype=float)
    a = np.asarray(areas, dtype=float)
    dark_rows = np.nonzero(a[:, 3] > 0.999)[0]
    if not dark_rows.size:
        raise ValueError("the chart has no pure dark patch: cannot fix P_K")
    P = np.zeros((4, 3))
    P[3] = xyz[dark_rows].mean(axis=0)
    chroma = a[:, :3].sum(axis=1) > 1e-6
    resid = xyz[chroma] - a[chroma, 3:4] * P[3]
    sol, *_ = np.linalg.lstsq(a[chroma, :3], resid, rcond=None)   # rows: R, G, B
    P[:3] = sol
    pred = a @ P
    err = xyz - pred
    return P, err


def areas_of(bands, sections=("P", "D", "N", "M")):
    """(names, areas) of the fitting patches: the mixing weight / 255, i.e. the median's area
    fraction.  Works both on a layout (content only) and on a `.card.json` (`weights` present)."""
    names, a = [], []
    for b in bands:
        if sections is not None and b["section"] not in sections:
            continue
        kind = b["content"][0]
        if kind == "pattern":
            w = np.zeros(4)
            w[b["content"][1]] = 1.0
        elif kind == "area":
            f = np.asarray(b["content"][1], dtype=float)
            w = f / f.sum()
        else:
            continue
        if b.get("weights") not in (None, "index"):            # what was really burned
            w = np.asarray(b["weights"], dtype=float) / 255.0
        names.append(b["name"])
        a.append(w)
    return names, np.asarray(a)


def xyz_of(rgb, gains=None, space="srgb"):
    """linear RGB of `space` -> XYZ"""
    rgb = np.asarray(rgb, dtype=float)
    if gains is not None:
        rgb = rgb * gains
    return rgb @ SPACES[space].T


def duv(a, b):
    """largest CIE 1976 u'v' difference between two XYZ colours"""
    def uv(x):
        x = np.asarray(x, dtype=float)
        den = x[0] + 15 * x[1] + 3 * x[2]
        return np.array([4 * x[0] / den, 9 * x[1] / den])
    return float(np.abs(uv(a) - uv(b)).max())


def reports(names, areas, xyz, P):
    """residuals of the fit and the three self-checks the chart is designed for"""
    pred = areas @ P
    out = {"fit": {"n": int(len(names)), "max_duv": 0.0, "mean_duv": 0.0}, "rows": []}
    for nm, _a, m, p in zip(names, areas, xyz, pred):
        out["rows"].append(dict(name=nm, duv=duv(m, p)))
    out["fit"]["max_duv"] = max(r["duv"] for r in out["rows"])
    out["fit"]["mean_duv"] = float(np.mean([r["duv"] for r in out["rows"]]))
    return out


def save_profile(path, P, light, K, media=None, drive=None, extra=None):
    prof = dict(primaries_xyz=[list(map(float, p)) for p in P[:3]], dark_xyz=list(map(float, P[3])),
                light=light, K=float(K), media=media, drive=drive)
    if extra:
        prof.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(prof, f, indent=1)
    return prof


def load_profile(path):
    prof = json.load(open(path, encoding="utf-8"))
    P = np.vstack([np.asarray(prof["primaries_xyz"], dtype=float), np.asarray(prof["dark_xyz"], dtype=float)])
    return P, prof
