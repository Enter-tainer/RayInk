"""Fit a colour profile from a photograph of the calibration chart.

usage:
  PYTHONPATH=. python tools/fit_profile.py PHOTO CARD_JSON --centre CX,CY --edge PX \
        [--white PX,PY] [--space srgb|prophoto] [--light planck:6500] [--k 0.60] \
        [--fit auto|all] [--out profiles/x.json] [--preview out/fit.png]

  --centre   pixel position of the disc centre
  --edge     pixel distance from that centre to the chart's outermost radius (the last band's
             r_out in CARD_JSON); together they give mm per pixel
  --white    pixel position of a grey/white card in the same shot; without it the photo is assumed
             to be white balanced to the illuminant
  --space    what the file holds.  `srgb` = an ordinary 8-bit sRGB photo; **`prophoto` = linear
             ROMM RGB**, which is what the disc needs: its green primary sits outside sRGB, so an
             sRGB file clips the pure-colour patches (their red and blue are negative there).
             Export the RAW as a linear ProPhoto TIFF.
  --fit      `auto` drops patches whose pixels hit 0 or 1 (clipped), `all` keeps everything
  --preview  write a PNG with the sampled annuli drawn on the photograph, to check the alignment

The fit itself is in `rayink/profile.py`: P_K from the pure dark patch, the three chromatic
primaries by least squares, then the chart's own self-checks (density linearity, neutrality and
the ColorChecker row as an end-to-end validation).
"""
import argparse
import json
import os
import sys

import numpy as np

from rayink import optics, profile


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo")
    ap.add_argument("card", help="the .card.json written by `calchart`")
    ap.add_argument("--centre", required=True, metavar="CX,CY")
    ap.add_argument("--edge", required=True, type=float, metavar="PX",
                    help="pixels from the centre to the chart's outermost radius")
    ap.add_argument("--white", default=None, metavar="PX,PY", help="grey/white card in the same shot")
    ap.add_argument("--space", choices=sorted(profile.SPACES), default="srgb")
    ap.add_argument("--light", default="planck:6500", help="the illuminant the profile is for")
    ap.add_argument("--k", type=float, default=0.60, help="viewing factor the chart was designed for")
    ap.add_argument("--fit", choices=("auto", "all"), default="auto")
    ap.add_argument("--out", default=None, help="write the profile JSON here")
    ap.add_argument("--preview", default=None, help="write a PNG with the sampled annuli marked")
    a = ap.parse_args(argv)

    info = json.load(open(a.card, encoding="utf-8"))
    bands = info["bands"]
    mm_per_px = bands[-1]["r_out_mm"] / a.edge
    centre = tuple(float(v) for v in a.centre.split(","))

    img = profile.load_photo(a.photo, a.space)
    gains = None
    if a.white:
        w = profile.sample_white(img, tuple(float(v) for v in a.white.split(",")))
        gains = profile.white_gains(w, a.light, a.space)
        print("white reference: linear RGB (%.3f %.3f %.3f) -> gains (%.3f %.3f %.3f)" % (*w, *gains))

    names, rgb, counts, clipped = profile.sample_bands(img, centre, mm_per_px, bands)
    xyz = profile.xyz_of(rgb, gains, a.space)
    fit_names, areas = profile.areas_of(bands)
    idx = {n: i for i, n in enumerate(names)}
    sel = [idx[n] for n in fit_names]
    used = np.ones(len(fit_names), dtype=bool)
    if a.fit == "auto":
        used = np.array([clipped[sel[i]] < 0.02 for i in range(len(fit_names))])
        if not used.all():
            print("dropped %d clipped patch(es): %s" % (
                int((~used).sum()), ", ".join(n for n, u in zip(fit_names, used) if not u)))
    if used.sum() < 4:
        raise SystemExit("only %d unclipped patches left: use --space prophoto or --fit all" % int(used.sum()))

    P, _err = profile.fit_primaries(xyz[[sel[i] for i in range(len(sel)) if used[i]]], areas[used])
    rep = profile.reports([n for n, u in zip(fit_names, used) if u], areas[used],
                          xyz[[sel[i] for i in range(len(sel)) if used[i]]], P)
    print("chart %s: %d bands, %d of %d fitting patches used, %.3f mm per pixel" % (
        os.path.basename(a.card), len(bands), int(used.sum()), len(fit_names), mm_per_px))
    print("fit: mean du'v' %.4f, max %.4f" % (rep["fit"]["mean_duv"], rep["fit"]["max_duv"]))
    print("%-28s %-20s %-20s %s" % ("patch", "measured xy", "predicted xy", "du'v'"))
    for r, a_i in zip(rep["rows"], areas[used]):
        m = xyz[idx[r["name"]]]
        p = a_i @ P
        flag = "" if used[fit_names.index(r["name"])] else "  (clipped, not in the fit)"
        print("%-28s (%6.3f, %6.3f)    (%6.3f, %6.3f)    %.4f%s" % (
            r["name"][:28], *optics.xy(np.array([m]))[0], *optics.xy(np.array([p]))[0], r["duv"], flag))

    print("primaries (xy):  " + "  ".join("%s (%6.3f, %6.3f)" % (nm, *optics.xy(P[:3])[i])
                                          for i, nm in enumerate("RGB")))
    print("dark             (%6.3f, %6.3f)   (compare with `rayink palette`: the"
          " simulated primaries)" % tuple(optics.xy(P[3:])[0]))

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        prof = profile.save_profile(a.out, P, a.light, a.k, info.get("media"), info.get("drive"),
                                    extra=dict(source=a.photo, chart=a.card, space=a.space,
                                               residuals=rep["fit"]))
        print("profile: %s (light %s, K %.2f)" % (a.out, prof["light"], prof["K"]))

    if a.preview:
        from PIL import Image, ImageDraw
        im = Image.open(a.photo).convert("RGB")
        d = ImageDraw.Draw(im)
        cx, cy = centre
        for b in bands:
            for rr in (b["r_in_mm"], b["r_out_mm"]):
                px = rr / mm_per_px
                d.ellipse([cx - px, cy - px, cx + px, cy + px], outline=(0, 255, 0), width=1)
        d.line([cx - 10, cy, cx + 10, cy], fill=(255, 0, 0), width=2)
        d.line([cx, cy - 10, cx, cy + 10], fill=(255, 0, 0), width=2)
        im.save(a.preview)
        print("preview: %s" % a.preview)
    return 0


if __name__ == "__main__":
    sys.exit(main())
