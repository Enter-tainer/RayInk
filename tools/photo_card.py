"""Read a photo of the burnt ring test card (`rayink card`): where is every band, how bright,
how grainy, and are the index spokes where the geometry says they are?

The card consists of rings of known radius, so the photo calibrates itself: the pose of the disc in front of
the camera is fitted to the band boundaries (pinhole camera, focal length from EXIF), then the photo is
unwrapped to (azimuth, radius) and every band is measured in a window of azimuth.

  fit     PHOTO POSE.json --f35 MM --guess TX,TY,TZ[,ALPHA,BETA] [--rays A0,A1,STEP[;...]] [--skip A0,A1[;...]]
          [--centre X,Y] [--robust-edges]
              pose from the band boundaries.  TX,TY,TZ: first guess of the disc centre in camera coordinates
              (mm; x right, y down, z away from the camera), ALPHA,BETA: tilt in degrees.  Rays are disc
              azimuths in degrees (0 = image right, counter-clockwise on screen); --skip leaves out the spokes.
              --centre fixes the image of the disc centre (pixels), e.g. from `lines`.
  bands   POSE.json CARD --az A0,A1 [--mask R0,R1[;...]]
                                              table: colour, luminance, grain of every band
  spokes  POSE.json --az A0,A1 [--blue]       azimuth of the red (or blue) spoke of every index ring
  edge    POSE.json --az A0,A1                where the rim of the disc (60 mm) is seen: checks the absolute scale
  arcs    POSE.json --inner-outer IN,OUT,SECTORS --spoke-az A [--n 4]
                                              the thin dark arcs where a whole number of clusters fits one turn:
                                              measured against predicted (tests the cluster layout and the azimuth)
  lines   PHOTO --red X,Y;... --blue X,Y;...  model-free twist from a photo that shows the red and the blue
                                              spokes: approximate pixel positions, innermost ring first
  strip   POSE.json CARD OUT.jpg --az A0,A1 [--r R0,R1] [--zoom Z]
                                              the unwrapped photo with band numbers (a figure for the documents)

CARD is the layout of the card: the `.card.json` written next to the image, or the Markdown table (docs/bdre_card.md).
The table rounds the radii to 0.01 mm, which is far below what a photo resolves.

Colour values are the JPEG's, linearised with the sRGB curve: a phone applies its own tone curve on top, so
ratios between bands are indicative, not photometric.  "contrast" is std/mean after removing everything slower
than 0.4 mm, of the luminance (Y) and of the band's brightest channel (main); "grain" is the full width at half
maximum of the autocorrelation of the luminance, the same definition as rayink/view.py::stats; "purity" is
the second brightest channel over the brightest (smaller = more saturated).
"""
import argparse
import json
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

# band boundaries that are sharp steps of max(R, G, B) inside the lit sector: (radius mm, sign going outwards)
EDGES = [(25.203, +1), (28.203, -1), (29.203, +1), (33.203, -1), (41.803, -1), (42.403, +1), (51.603, -1),
         (52.203, +1), (54.203, -1)]
FRAGILE = (28.203, 41.803, 54.203)        # the bright side is blue: it fades towards the edge of the lit sector
RINGS = [(24.603, 25.203), (33.203, 33.803), (41.803, 42.403), (51.603, 52.203), (56.203, 57.471)]
P3_Y = np.array([0.2290, 0.6917, 0.0793])  # luminance of linear Display-P3 (the photos' colour space)


# ------------------------------------------------------------------ camera model ----
def basis(alpha, beta):
    """disc normal (towards the camera) tilted by alpha about camera y and beta about camera x; e1, e2 span the disc"""
    n = np.array([np.sin(alpha) * np.cos(beta), np.sin(beta), -np.cos(alpha) * np.cos(beta)])
    e1 = np.array([1.0, 0, 0]) - n[0] * n
    e1 /= np.linalg.norm(e1)
    return n, e1, np.cross(n, e1)


def to_disc(p, uv, f, c0):
    """pixels [N, 2] -> coordinates (mm) in the plane of the disc, origin at its centre"""
    T = np.asarray(p[:3])
    n, e1, e2 = basis(p[3], p[4])
    d = np.column_stack([(uv[:, 0] - c0[0]) / f, (uv[:, 1] - c0[1]) / f, np.ones(len(uv))])
    P = d * ((n @ T) / (d @ n))[:, None] - T
    return P @ e1, P @ e2


def to_pixel(p, XY, f, c0):
    T = np.asarray(p[:3])
    _n, e1, e2 = basis(p[3], p[4])
    P = T + XY[:, :1] * e1 + XY[:, 1:] * e2
    return np.column_stack([c0[0] + f * P[:, 0] / P[:, 2], c0[1] + f * P[:, 1] / P[:, 2]])


def sample(img, x, y):
    """bilinear sample of an [H, W, C] float image"""
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def load(photo):
    img = np.asarray(Image.open(photo).convert("RGB"), dtype=np.float32)
    return img


# ------------------------------------------------------------------ pose fit ----
def find_edges(img, p, f, c0, azimuths, edges, win_mm, step_mm=0.01, min_step=25):
    """for every azimuth and boundary: the pixel where max(R,G,B) steps most within +-win_mm of the model"""
    h, w = img.shape[:2]
    rr = np.arange(-win_mm, win_mm + 1e-9, step_mm)
    k = max(3, int(round(0.06 / step_mm)) | 1)                     # 60 um smoothing
    ker = np.ones(k) / k
    pts = []
    for az in azimuths:
        ca, sa = np.cos(az), np.sin(az)
        for R, sign in edges:
            r = R + rr
            uv = to_pixel(p, np.column_stack([r * ca, r * sa]), f, c0)
            if uv[:, 0].min() < 5 or uv[:, 0].max() > w - 6 or uv[:, 1].min() < 5 or uv[:, 1].max() > h - 6:
                continue
            v = np.convolve(sample(img, uv[:, 0], uv[:, 1]).max(axis=1), ker, mode="valid")
            g = sign * (v[k:] - v[:-k])
            i = int(np.argmax(g))
            if g[i] < min_step or i == 0 or i == len(g) - 1:
                continue
            den = g[i - 1] - 2 * g[i] + g[i + 1]
            off = 0.5 * (g[i - 1] - g[i + 1]) / den if den < 0 else 0.0
            r_edge = r[0] + (i + off + k - 0.5) * step_mm
            uv_e = to_pixel(p, np.array([[r_edge * ca, r_edge * sa]]), f, c0)[0]
            pts.append((uv_e[0], uv_e[1], R, az))
    return np.array(pts).reshape(-1, 4)


def least_squares(res, q, scale, robust_mm, iterations=40):
    """Levenberg-Marquardt with soft-L1 weights (numerical Jacobian); `scale`: natural step of every parameter"""
    q = np.array(q, dtype=np.float64)
    lam = 1e-3

    def cost(r):
        return np.sum(2 * robust_mm ** 2 * (np.sqrt(1 + (r / robust_mm) ** 2) - 1))

    r = res(q)
    for _ in range(iterations):
        J = np.stack([(res(q + scale * 1e-4 * np.eye(len(q))[k]) - r) / 1e-4 for k in range(len(q))], axis=1)
        wgt = 1 / np.sqrt(1 + (r / robust_mm) ** 2)                # soft-L1: d rho / d r = r * wgt
        A = J.T @ (J * wgt[:, None])
        b = -J.T @ (wgt * r)
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A)), b) * scale
            r_new = res(q + step)
            if cost(r_new) < cost(r) or lam > 1e6:
                break
            lam *= 10
        if lam > 1e6:
            break
        q, r, lam = q + step, r_new, max(lam / 10, 1e-9)
        if np.all(np.abs(step / scale) < 1e-7):
            break
    return q, r


def cmd_fit(a):
    img = load(a.photo)
    h, w = img.shape[:2]
    f = a.f35 * np.hypot(w, h) / 43.2666
    c0 = (w / 2, h / 2)
    g = [float(v) for v in a.guess.split(",")] + [0.0, 0.0]
    edges = [e for e in EDGES if not (a.robust_edges and e[0] in FRAGILE)]
    az = np.concatenate([np.deg2rad(np.arange(a0, a1 + 1e-9, st))
                         for a0, a1, st in (tuple(float(v) for v in t.split(",")) for t in a.rays.split(";"))])
    for t in (a.skip.split(";") if a.skip else []):
        s0, s1 = (np.deg2rad(float(v)) for v in t.split(","))
        az = az[(az < s0) | (az > s1)]
    centre = None if not a.centre else (np.array([float(v) for v in a.centre.split(",")]) - c0) / f

    def full(q):                                                   # free parameters -> (tx, ty, tz, alpha, beta)
        return np.array([q[0] * centre[0], q[0] * centre[1], q[0], q[1], q[2]]) if centre is not None else q

    q = np.array([g[2], np.deg2rad(g[3]), np.deg2rad(g[4])] if centre is not None
                 else [g[0], g[1], g[2], np.deg2rad(g[3]), np.deg2rad(g[4])])
    scale = np.array([10, 0.05, 0.05] if centre is not None else [1, 1, 10, 0.05, 0.05])
    sched = [0.45] * 12 + [0.3] * 8 + [0.2] * 6 + [0.15] * 6
    for it, win in enumerate(sched):
        pts = find_edges(img, full(q), f, c0, az, edges, win)

        def res(qq, pts=pts):
            X, Y = to_disc(full(qq), pts[:, :2], f, c0)
            return np.hypot(X, Y) - pts[:, 2]
        q, r = least_squares(res, q, scale, 0.1 if win > 0.25 else 0.04)
        if it % 4 == 3 or it == len(sched) - 1:
            p = full(q)
            print("iteration %2d, window %.2f mm: %4d of %d boundary points, rms %.4f mm, centre (%.2f, %.2f, %.2f) mm, "
                  "tilt (%.2f, %.2f) deg" % (it + 1, win, len(pts), len(az) * len(edges), np.sqrt(np.mean(r ** 2)), *p[:3],
                                             *np.degrees(p[3:])))
    p = full(q)
    print("boundary   points   mean residual (mm)   scatter (mm)")
    for R, _ in edges:
        m = pts[:, 2] == R
        if m.any():
            print("  %6.3f    %4d        %+.4f           %.4f" % (R, m.sum(), r[m].mean(), r[m].std()))
    n = basis(p[3], p[4])[0]
    T = p[:3]
    cpix = to_pixel(p, np.zeros((1, 2)), f, c0)[0]
    print("camera %.0f mm from the disc centre, line of sight %.1f deg off the disc normal, %.1f pixels per mm at the centre; "
          "disc centre at pixel (%.1f, %.1f)" % (np.linalg.norm(T), np.degrees(np.arccos(abs(T @ n) / np.linalg.norm(T))),
                                               f / T[2], *cpix))
    json.dump(dict(photo=a.photo, f_px=float(f), c0=c0, p=[float(v) for v in p], points=int(len(pts)),
                   rms_mm=float(np.sqrt(np.mean(r ** 2)))), open(a.pose, "w"), indent=1)


# ------------------------------------------------------------------ unwrapping ----
def unwrap(pose, r0, r1, az0, az1, dr=None, r_ref=40.0):
    """photo -> array [azimuth, radius, 3] (JPEG values); one azimuth step is `dr` of arc at radius r_ref.
    Returns (array, radii mm, azimuths rad); outside the photo the array is NaN."""
    img = load(pose["photo"])
    p, f, c0 = pose["p"], pose["f_px"], pose["c0"]
    dr = dr or p[2] / f                                            # one photo pixel on the disc
    r = np.arange(r0, r1, dr)
    az = np.arange(np.deg2rad(az0), np.deg2rad(az1), dr / r_ref)
    A, R = np.meshgrid(az, r, indexing="ij")
    uv = to_pixel(p, np.column_stack([(R * np.cos(A)).ravel(), (R * np.sin(A)).ravel()]), f, c0)
    h, w = img.shape[:2]
    ok = (uv[:, 0] > 1) & (uv[:, 0] < w - 2) & (uv[:, 1] > 1) & (uv[:, 1] < h - 2)
    out = sample(img, uv[:, 0], uv[:, 1])
    out[~ok] = np.nan
    return out.reshape(len(az), len(r), 3), r, az


def linear(v):
    v = np.asarray(v, dtype=np.float64) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def blur(a, sig0, sig1):
    """separable Gaussian with reflected borders"""
    for axis, sig in ((0, sig0), (1, sig1)):
        n = int(3 * sig) + 1
        k = np.exp(-0.5 * (np.arange(-n, n + 1) / sig) ** 2)
        k /= k.sum()
        pad = [(n, n) if ax == axis else (0, 0) for ax in range(a.ndim)]
        a = np.apply_along_axis(lambda v, k=k: np.convolve(v, k, mode="valid"), axis, np.pad(a, pad, mode="reflect"))
    return a


def grain_width(hp, axis, step_um):
    """full width at half maximum of the autocorrelation along `axis` (um)"""
    x = np.moveaxis(hp, axis, 0)
    c0 = np.mean(x * x)
    prev = 1.0
    for lag in range(1, x.shape[0] // 2):
        c = np.mean(x[lag:] * x[:-lag]) / c0
        if c < 0.5:
            return 2 * (lag - 1 + (prev - 0.5) / (prev - c)) * step_um
        prev = c
    return float("inf")


def card_bands(path):
    """(number, section, r_in, r_out, name) of every band: from the card's .card.json or its Markdown layout table"""
    if path.endswith(".json"):
        info = json.load(open(path))
        return [(i + 1, b["section"], b["r_in_mm"], b["r_out_mm"], b["name"]) for i, b in enumerate(info["bands"])]
    bands = []
    for line in open(path, encoding="utf-8"):
        c = [t.strip() for t in line.strip()[1:-1].split("|", 4)]   # the description may contain "|RDS|"
        if len(c) == 5 and c[0].isdigit():
            r = [float(t) for t in re.findall(r"\d+\.\d+", c[1])]
            bands.append((int(c[0]), c[3], r[0], r[1], c[4]))
    return bands


def cmd_bands(a):
    pose = json.load(open(a.pose))
    az0, az1 = (float(v) for v in a.az.split(","))
    bands = card_bands(a.card)
    arr, r, az = unwrap(pose, bands[0][2] - 4.0, bands[-1][3] + 0.3, az0, az1)
    dr, da = r[1] - r[0], az[1] - az[0]
    print("photo %s, azimuth %.1f .. %.1f deg, %.1f um per sample; bands are measured %.2f mm inside their edges" %
          (pose["photo"], az0, az1, dr * 1e3, a.margin))
    j0, j1 = int((bands[0][2] - 2.6 - r[0]) / dr), int((bands[0][2] - 0.4 - r[0]) / dr)
    print("unrecorded mirror inside the card (%.1f-%.1f mm): linear RGB %.4f %.4f %.4f" %
          (r[j0], r[j1], *linear(arr[:, j0:j1]).reshape(-1, 3).mean(0)))
    print(" #  sec  r_in   r_out   JPEG mean R  G  B     linear R      G      B        Y    clip%  contrast    grain um      "
          "purity  band")
    print("                                                                                       Y    main  along x across  "
          "(2nd/1st)")
    masks = [tuple(float(v) for v in t.split(",")) for t in a.mask.split(";")] if a.mask else []
    for num, sec, ri, ro, name in bands:
        lo, hi = ri + a.margin, ro - a.margin
        for m0, m1 in masks:                                       # a blemish: keep the larger part of the band
            if m0 < hi and m1 > lo:
                lo, hi = (lo, m0) if m0 - lo >= hi - m1 else (m1, hi)
                name += "  [measured %.2f-%.2f mm]" % (lo, hi)
        j0, j1 = int(round((lo - r[0]) / dr)), int(round((hi - r[0]) / dr))
        reg = arr[:, j0:j1]
        if np.isnan(reg).any():
            print("%2d  %s   (outside the photo)   %s" % (num, sec, name))
            continue
        L = linear(reg)
        m = L.reshape(-1, 3).mean(0)
        Y = L @ P3_Y
        hp = Y - blur(Y, 0.4 / (da * 40.0), 0.4 / dr)              # remove everything slower than 0.4 mm
        rr = 0.5 * (ri + ro)
        order = np.argsort(-m)
        main = L[..., order[0]]                                    # the brightest channel on its own
        c_main = (main - blur(main, 0.4 / (da * 40.0), 0.4 / dr)).std() / main.mean()
        print("%2d  %s  %6.2f %6.2f   %5.1f %5.1f %5.1f   %6.4f %6.4f %6.4f  %6.4f  %4.1f  %5.3f %5.3f  %5.0f x %3.0f      %5.3f   %s" %
              (num, sec, ri, ro, *reg.reshape(-1, 3).mean(0), *m, Y.mean(), 100 * np.mean(reg.max(axis=2) >= 250),
               hp.std() / Y.mean(), c_main, grain_width(hp, 0, da * rr * 1e3), grain_width(hp, 1, dr * 1e3),
               m[order[1]] / m[order[0]], name))


# ------------------------------------------------------------------ spokes ----
def spoke_edges(profile, x):
    """half-maximum edges of the longest bright run of a 1-d profile; returns (x of both edges)"""
    ps = np.convolve(profile, np.ones(5) / 5, mode="same")
    top, bg = np.percentile(ps, 99), np.percentile(ps, 30)
    half = 0.5 * (top + bg)
    above = np.where(ps > half)[0]
    run = max(np.split(above, np.where(np.diff(above) > 1)[0] + 1), key=len)
    i0, i1 = run[0], run[-1]
    dx = x[1] - x[0]
    return (x[i0 - 1] + dx * (half - ps[i0 - 1]) / (ps[i0] - ps[i0 - 1]),
            x[i1] + dx * (ps[i1] - half) / (ps[i1] - ps[i1 + 1]))


def cmd_spokes(a):
    pose = json.load(open(a.pose))
    az0, az1 = (float(v) for v in a.az.split(","))
    arr, r, az = unwrap(pose, RINGS[0][0] - 0.5, RINGS[-1][1] + 0.3, az0, az1)
    dr = r[1] - r[0]
    c = 2 if a.blue else 0
    others = [k for k in range(3) if k != c]
    print("ring  radius mm   spoke from .. to (deg)   width   centre (deg)")
    cs = []
    for k, (ri, ro) in enumerate(RINGS):
        j0, j1 = int(round((ri + 0.2 - r[0]) / dr)), int(round((ro - 0.2 - r[0]) / dr))
        reg = arr[:, j0:j1]
        prof = np.nan_to_num((reg[..., c] - np.maximum(reg[..., others[0]], reg[..., others[1]])).mean(axis=1))
        e0, e1 = spoke_edges(prof, az)
        cs.append(np.degrees(0.5 * (e0 + e1)))
        print(" %d     %6.2f      %+8.3f %+8.3f      %5.3f    %+8.3f" %
              (k + 1, 0.5 * (ri + ro), np.degrees(e0), np.degrees(e1), np.degrees(e1 - e0), cs[-1]))
    print("rotation against ring 1, counter-clockwise on screen: " + "  ".join("%+.3f" % (v - cs[0]) for v in cs) + " deg")
    print("(the disc is seen from the data side, where the azimuth of the generator increases clockwise: "
          "for `rayink twist` change the sign)")


def cmd_edge(a):
    """The rim of the disc is a physical radius (60 mm nominal): where it is seen checks the absolute scale, which
    the fit takes from the radii the generator believed in."""
    pose = json.load(open(a.pose))
    az0, az1 = (float(v) for v in a.az.split(","))
    arr, r, az = unwrap(pose, 58.4, 61.4, az0, az1)
    dr = r[1] - r[0]
    k = 5
    print("azimuth (deg)      brightest line of the rim (mm)   outermost drop to the background (mm)")
    for rows in np.array_split(np.arange(len(az)), 5):
        v = np.convolve(np.nanmean(arr[rows], axis=(0, 2)), np.ones(k) / k, mode="valid")
        rr = r[k // 2:k // 2 + len(v)]
        g = v[k:] - v[:-k]
        sel = (rr[:len(g)] > 59.3) & (rr[:len(g)] < 61.0)
        i = int(np.argmin(np.where(sel, g, 0)))
        j = int(np.argmax(np.where((rr > 59.3) & (rr < 61.0), v, 0)))
        print("  %+6.1f .. %+6.1f          %.3f                           %.3f" %
              (np.degrees(az[rows[0]]), np.degrees(az[rows[-1]]), rr[j], rr[i] + dr * k / 2))


def cmd_arcs(a):
    """Where a whole number N of clusters fits one revolution, the frames the generator cannot design (LDC parity,
    frames 432..495, and the linking area) of neighbouring tracks lie at the same azimuth: N thin dark arcs.
    Their radius, azimuth and length follow from the format and the geometry alone, so they test both."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from rayink import geometry
    from rayink.ref.bdconst import FRAME_CBS, RUB_CBS, RUN_IN_CBS
    v = [float(t) for t in a.inner_outer.split(",")]
    geo = geometry.from_inner_outer(v[0], v[1], int(v[2]), tuple(v[3:]) or (0.0, 0.0, 0.0), geometry.MEDIA[a.media]["lba0_psn"])
    sp = geometry.Spiral(geo)
    rn = a.n * RUB_CBS * geo["cb_nm"] * 1e-6 / (2 * np.pi)

    def model(phi_deg, r_lo, r_hi):                                # share of the tracks that are not designed at this azimuth
        t0, t1 = int(float(sp.turns_of_radius(r_lo))), int(float(sp.turns_of_radius(r_hi)))
        pos = np.mod(sp.x_of_turns(np.arange(t0, t1 + 1) + phi_deg / 360.0 - sp.theta0), RUB_CBS)
        return float(np.mean((pos >= RUN_IN_CBS + 432 * FRAME_CBS) | (pos < RUN_IN_CBS)))

    pose = json.load(open(a.pose))
    c0, c1 = (float(t) for t in a.range.split(","))
    arr, r, az = unwrap(pose, rn - 0.3, rn + 0.3, a.spoke_az - c1, a.spoke_az - c0)
    L = linear(arr[..., a.channel])
    cw = a.spoke_az - np.degrees(az)                               # azimuth clockwise from the red spoke
    beside = (np.abs(r - rn) > 0.07) & (np.abs(r - rn) < 0.15)
    prof = np.nanmean(L, axis=0) / np.nanmean(L[:, beside])
    print("%.1f clusters per revolution at r = %.3f mm (the format and the channel bit length alone); darkest radius in "
          "the photo: %.3f mm" % (a.n, rn, r[np.abs(r - rn) < 0.06][np.argmin(prof[np.abs(r - rn) < 0.06])]))
    print("azimuth clockwise from    photo: brightness at that     model: share of the tracks within")
    print("the red spoke (deg)       radius / beside it            +-%.0f um that are not designed there" % (a.half_width * 1e3))
    core = np.abs(r - rn) < a.half_width
    for lo in np.arange(c0, c1 - 1e-9, a.step):
        rows = (cw >= lo) & (cw < lo + a.step)
        ratio = np.nanmean(L[rows][:, core]) / np.nanmean(L[rows][:, beside])
        md = np.mean([model(x, rn - a.half_width, rn + a.half_width) for x in np.arange(lo, lo + a.step, 0.25)])
        print("   %+5.0f .. %+5.0f               %.2f                           %.2f" % (lo, lo + a.step, ratio, md))


def cmd_lines(a):
    """Red and blue spokes of a ring are half a turn apart: the line through them passes through the centre of the
    disc in any perspective view.  Its direction, ring by ring, is the twist - no camera model needed."""
    img = load(a.photo)

    def centre(x0, y0, c, half_w=110, half_h=45):
        win = img[y0 - half_h:y0 + half_h + 1, x0 - half_w:x0 + half_w + 1]
        others = [k for k in range(3) if k != c]
        d = win[..., c] - np.maximum(win[..., others[0]], win[..., others[1]])
        rows = []
        xs = np.arange(d.shape[1], dtype=np.float64)
        for j in range(d.shape[0]):
            if d[j].max() < 60:
                continue
            row = np.convolve(d[j], np.ones(3) / 3, mode="same")
            half = row.max() / 2
            above = np.where(row > half)[0]
            run = max(np.split(above, np.where(np.diff(above) > 1)[0] + 1), key=len)
            i0, i1 = run[0], run[-1]
            if i0 == 0 or i1 == len(row) - 1:
                continue
            e0 = xs[i0 - 1] + (half - row[i0 - 1]) / (row[i0] - row[i0 - 1])
            e1 = xs[i1] + (row[i1] - half) / (row[i1] - row[i1 + 1])
            rows.append((j, e1 - e0, 0.5 * (e0 + e1)))
        rows = np.array(rows)
        wmed = np.median(rows[:, 1])
        sel = rows[np.abs(rows[:, 1] - wmed) < 0.06 * wmed]         # rows that cross the spoke only
        blk = max(np.split(sel, np.where(np.diff(sel[:, 0]) > 1)[0] + 1), key=len)
        jm = blk[:, 0].mean()
        return x0 - half_w + np.polyval(np.polyfit(blk[:, 0], blk[:, 2], 1), jm), y0 - half_h + jm

    red = [centre(*(int(v) for v in t.split(",")), 0) for t in a.red.split(";")]
    blue = [centre(*(int(v) for v in t.split(",")), 2) for t in a.blue.split(";")]
    print("ring   red spoke (pixels)     blue spoke (pixels)    direction of the line, clockwise from the image's vertical (deg)")
    ang = []
    for k, ((xr, yr), (xb, yb)) in enumerate(zip(red, blue)):
        ang.append(np.degrees(np.arctan2(xr - xb, yb - yr)))
        print(" %d    (%7.1f, %7.1f)     (%7.1f, %7.1f)        %+7.3f" % (k + 1, xr, yr, xb, yb, ang[-1]))
    print("rotation against ring 1, clockwise on screen: " + "  ".join("%+.3f" % (v - ang[0]) for v in ang) + " deg")
    # the centre of the disc: the point of the ring-1 line that divides the spoke pairs projectively.  The
    # midpoints of the pairs drift linearly with r^2 under perspective; extrapolate to r = 0.
    mid = np.array([[0.5 * (xr + xb), 0.5 * (yr + yb)] for (xr, yr), (xb, yb) in zip(red, blue)])
    r2 = np.array([(0.5 * (ri + ro)) ** 2 for ri, ro in RINGS[:len(mid)]])
    cx = np.polyval(np.polyfit(r2, mid[:, 0], 1), 0.0)
    cy = np.polyval(np.polyfit(r2, mid[:, 1], 1), 0.0)
    print("image of the disc centre (midpoints of the spoke pairs, extrapolated to radius 0): (%.1f, %.1f) pixels" % (cx, cy))


# ------------------------------------------------------------------ figure ----
def cmd_strip(a):
    pose = json.load(open(a.pose))
    az0, az1 = (float(v) for v in a.az.split(","))
    bands = card_bands(a.card)
    r0, r1 = (float(v) for v in a.r.split(",")) if a.r else (bands[0][2] - 0.6, bands[-1][3] + 0.4)
    arr, r, az = unwrap(pose, r0, r1, az0, az1, r_ref=0.5 * (r0 + r1))
    dr = r[1] - r[0]
    im = Image.fromarray(np.nan_to_num(arr[::-1]).clip(0, 255).astype(np.uint8))    # clockwise azimuth downwards
    z = a.zoom
    im = im.resize((round(im.width * z), round(im.height * z)), Image.LANCZOS if z < 1 else Image.NEAREST)
    top = 46
    out = Image.new("RGB", (im.width, im.height + top), (255, 255, 255))
    out.paste(im, (0, top))
    d = ImageDraw.Draw(out)
    last = -100
    for num, _sec, ri, ro, _name in bands:
        if ro < r0 or ri > r1:
            continue
        x0, x1 = (ri - r0) / dr * z, (ro - r0) / dr * z
        d.line([(x0, top - 8), (x0, top)], fill=(0, 0, 0))
        xm = 0.5 * (x0 + x1)
        if xm - last >= 13:                                         # narrow bands: every label that fits
            d.text((xm - 3 * len(str(num)), top - 22), str(num), fill=(0, 0, 0))
            last = xm
    for sec in sorted({b[1] for b in bands}):
        if sec == "I":
            continue
        rs = [b for b in bands if b[1] == sec]
        xm = (0.5 * (rs[0][2] + rs[-1][3]) - r0) / dr * z
        if 0 < xm < out.width:
            d.text((xm - 3, 4), sec, fill=(160, 0, 0))
    out.save(a.out, quality=90)
    print("wrote %s (%d x %d): radius %.1f .. %.1f mm left to right, azimuth %.1f .. %.1f deg, band numbers on top" %
          (a.out, out.width, out.height, r0, r1, az0, az1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("photo")
    f.add_argument("pose")
    f.add_argument("--f35", type=float, required=True, help="35 mm equivalent focal length (EXIF)")
    f.add_argument("--guess", required=True)
    f.add_argument("--rays", default="-28,28,0.5")
    f.add_argument("--skip", default="")
    f.add_argument("--centre", default="")
    f.add_argument("--robust-edges", action="store_true", help="leave out the boundaries whose bright side is blue")
    f.set_defaults(fn=cmd_fit)
    b = sub.add_parser("bands")
    b.add_argument("pose")
    b.add_argument("card")
    b.add_argument("--az", required=True)
    b.add_argument("--margin", type=float, default=0.08)
    b.add_argument("--mask", default="", help="R0,R1[;...]: radii (mm) to leave out, e.g. a scratch")
    b.set_defaults(fn=cmd_bands)
    s = sub.add_parser("spokes")
    s.add_argument("pose")
    s.add_argument("--az", required=True)
    s.add_argument("--blue", action="store_true")
    s.set_defaults(fn=cmd_spokes)
    e = sub.add_parser("edge")
    e.add_argument("pose")
    e.add_argument("--az", required=True)
    e.set_defaults(fn=cmd_edge)
    ar = sub.add_parser("arcs")
    ar.add_argument("pose")
    ar.add_argument("--inner-outer", required=True, help="the preset the card was generated with")
    ar.add_argument("--media", default="bd-re")
    ar.add_argument("--n", type=float, default=4.0, help="clusters per revolution")
    ar.add_argument("--spoke-az", type=float, required=True, help="azimuth of the red spoke at that radius (from `spokes`)")
    ar.add_argument("--range", default="-10,24", help="azimuths to list, clockwise from the red spoke")
    ar.add_argument("--step", type=float, default=2.0)
    ar.add_argument("--half-width", type=float, default=0.028, help="radial half width of the line (mm)")
    ar.add_argument("--channel", type=int, default=1, help="0 red, 1 green, 2 blue: the bright channel of the band")
    ar.set_defaults(fn=cmd_arcs)
    ln = sub.add_parser("lines")
    ln.add_argument("photo")
    ln.add_argument("--red", required=True)
    ln.add_argument("--blue", required=True)
    ln.set_defaults(fn=cmd_lines)
    t = sub.add_parser("strip")
    t.add_argument("pose")
    t.add_argument("card")
    t.add_argument("out")
    t.add_argument("--az", required=True)
    t.add_argument("--r", default="")
    t.add_argument("--zoom", type=float, default=1.0)
    t.set_defaults(fn=cmd_strip)
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a.fn(a)


if __name__ == "__main__":
    main()
