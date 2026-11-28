"""CIE xy chromaticity diagram: spectral locus, sRGB triangle and the measured palette.

usage: PYTHONPATH=. python tools/plot_gamut.py [calibration.json [out.png]]
"""
import glob
import json
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rayink import optics as o

def main(cal_path, out, K=0.60):
    cal = json.load(open(cal_path))
    S = 900; M = 70
    def P(x, y):
        return (M + x / 0.8 * (S - 2 * M), S - M - y / 0.9 * (S - 2 * M))
    im = Image.new("RGB", (S, S), (255, 255, 255)); d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    except Exception:
        font = None
    for t in np.arange(0, 0.81, 0.1):
        d.line([P(t, 0), P(t, 0.9)], fill=(225, 225, 225)); d.text((P(t, 0)[0] - 10, S - M + 6), "%.1f" % t, fill=(90, 90, 90), font=font)
    for t in np.arange(0, 0.91, 0.1):
        d.line([P(0, t), P(0.8, t)], fill=(225, 225, 225)); d.text((M - 34, P(0, t)[1] - 8), "%.1f" % t, fill=(90, 90, 90), font=font)
    lam = np.arange(400, 701, 1.0)
    loc = o.xy(o.cmf(lam))
    pts = [P(*p) for p in loc]
    d.line(pts + [pts[0]], fill=(60, 60, 60), width=2)
    for wl in (460, 480, 500, 520, 540, 560, 580, 600, 620):
        p = P(*o.xy(o.cmf(float(wl)))); d.ellipse([p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2], fill=(60, 60, 60)); d.text((p[0] + 5, p[1] - 8), str(wl), fill=(110, 110, 110), font=font)
    def tri(pts_xy, col, width):
        q = [P(*p) for p in pts_xy]; d.line(q + [q[0]], fill=col, width=width)
    tri(o.SRGB_PRIMARIES_XY, (40, 90, 220), 3)
    meas = np.array([o.xy(np.array(c["xyz"])) for c in cal])
    ideal = np.array([o.xy(o.cmf(c["wavelength_nm"])) for c in cal[:3]])
    tri(ideal, (200, 200, 200), 1)
    tri(meas[:3], (220, 60, 40), 3)
    for c, m in zip(cal, meas):
        p = P(*m); d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=(220, 60, 40))
        d.text((p[0] + 8, p[1] + 4), "%s  %.3f, %.3f" % (c["name"], m[0], m[1]), fill=(150, 30, 20), font=font)
    w = P(0.3127, 0.3290); d.ellipse([w[0] - 4, w[1] - 4, w[0] + 4, w[1] + 4], outline=(40, 90, 220), width=2)
    d.text((M + 10, M - 50), "blue: sRGB    red: written patterns incl. all spurious light (K = %.2f)    grey: ideal monochromatic lines" % K, fill=(30, 30, 30), font=font)
    d.text((S // 2 - 10, S - 28), "x", fill=(30, 30, 30), font=font); d.text((14, S // 2), "y", fill=(30, 30, 30), font=font)
    im.save(out)

if __name__ == "__main__":
    # default: the most recently written palette calibration (rayink palette)
    cal = sys.argv[1] if len(sys.argv) > 1 else max(glob.glob("out/cal/palette_*.json"), key=os.path.getmtime)
    main(cal, sys.argv[2] if len(sys.argv) > 2 else "docs/gamut.png")
