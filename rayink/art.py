"""Front-end: palette calibration, image -> mixture map, job files, preview."""
import hashlib
import json
import os
import numpy as np
from PIL import Image
from . import optics, runner
from .ref.bdconst import *
from .geometry import Spiral, zone_offset

DEFAULT_WAVELENGTHS = (620.0, 535.0, 458.0)       # R, G, B primaries (nm); chosen for the default phase diversity
DEFAULT_K = 0.60                                   # sin(theta_in) + sin(theta_out) along the track
DEFAULT_DARK_PERIOD = 7.0                          # channel bits -> first order in the UV
DESIGNED_FRACTION = 431 * FRAME_CBS / RUB_CBS


def default_lock():
    return dict(g_m=3, beam_in=5.0)


def patterns_for(K, wavelengths=DEFAULT_WAVELENGTHS, dark_period=DEFAULT_DARK_PERIOD, cb_nm=CHANNEL_BIT_NM):
    names = ("R", "G", "B")
    pal = [dict(name="%s%d" % (n, round(w)), period_cb=w / (K * cb_nm)) for n, w in zip(names, wavelengths)]
    # the dark pattern takes no part in the phase diversity: its line has to stay out of the visible band
    pal.append(dict(name="K", period_cb=float(dark_period), plain=True))
    return pal


def calibrate_palette(palette, K, geometry=None, lock=None, strategy=None, light="planck:6500",
                      workdir="out/cal", clusters=12, quiet=True, phase=None):
    """Simulate a few clusters of every pattern alone and measure what is really written:
    line amplitude, robustness under the drive variants, and the XYZ colour of a region
    completely filled with the pattern (parity frames and linking included).
    `phase` is the phase model of the job: phase diversity along the track widens the
    spectral lines and therefore changes the colours.  Results are cached in `workdir`."""
    geometry = geometry or runner.NOMINAL_GEOMETRY
    lock = lock or default_lock()
    phase = phase or dict(zone_um=50.0)
    os.makedirs(workdir, exist_ok=True)
    key = [palette, K, geometry, lock, strategy, light, clusters] + ([phase] if phase != dict(zone_um=50.0) else [])
    key = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
    cache = os.path.join(workdir, "palette_%s.json" % key)
    if os.path.exists(cache):
        return json.load(open(cache))
    out = []
    for pat in palette:
        base = os.path.join(workdir, "cal_%s_%s" % (key, pat["name"]))
        job = dict(geometry=geometry, clusters=clusters, palette=[pat], phase=phase, out=base + ".img", lock=lock)
        if strategy:
            job["strategy"] = strategy
        g = runner.generate(job, quiet=quiet)
        v = runner.verify(job, variants_every=max(1, clusters // 4), dump=(base + ".lv", 0, clusters), quiet=quiet)
        y = runner.load_levels(base + ".lv")
        f, P = optics.psd(y, 1 << 14)
        xyz = optics.pattern_xyz(f, P, K, geometry["cb_nm"], light)
        ps = v["patterns"][0]
        lam = K * geometry["cb_nm"] * pat["period_cb"]
        out.append(dict(name=pat["name"], period_cb=pat["period_cb"], wavelength_nm=lam,
                        amp_designed=ps["amp_coherent"], amp_all=ps["amp_coherent_all"],
                        eff_vs_binary_bound=ps["eff_vs_binary_bound"],
                        variant_diff_bits=int(sum(v["variant_diff_bits"])), bits_checked=v["designed_bits_checked"],
                        nonrobust=g["nonrobust_decisions"], xyz=[float(x) for x in xyz]))
        for ext in (".img", ".img.states", ".lv"):
            try:
                os.unlink(base + ext)
            except OSError:
                pass
    json.dump(out, open(cache, "w"), indent=1)
    return out


def mixer_from_calibration(cal, light="planck:6500", gamma=1.0):
    prim = np.array([c["xyz"] for c in cal[:3]])
    dark = np.array(cal[3]["xyz"])
    return optics.Mixer(prim, dark_xyz=dark, light=light, gamma=gamma)


# ---------------------------------------------------------------- image map -----
def polar_grid(nr, nt, r_in, r_out):
    r = r_in + (np.arange(nr) + 0.5) / nr * (r_out - r_in)
    t = (np.arange(nt) + 0.5) / nt
    return np.meshgrid(r, t, indexing="ij")


def sample_image(img, nr, nt, r_in, r_out, r_fit=None, mirror=False, rotate_turns=0.0, background=(0, 0, 0)):
    """Resample an sRGB image onto the polar grid of the disc (viewed from the data side:
    azimuth increases clockwise on screen).  r_fit = disc radius (mm) that touches the image
    border (default r_out)."""
    im = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
    h, w = im.shape[:2]
    r_fit = r_fit or r_out
    scale = min(w, h) / 2.0 / r_fit                      # pixels per mm
    R, T = polar_grid(nr, nt, r_in, r_out)
    ang = 2 * np.pi * (T + rotate_turns)
    x = R * np.cos(ang) * (-1.0 if mirror else 1.0)
    y = R * np.sin(ang)
    px = w / 2.0 + x * scale - 0.5
    py = h / 2.0 + y * scale - 0.5
    x0 = np.floor(px).astype(int)
    y0 = np.floor(py).astype(int)
    fx = (px - x0)[..., None]
    fy = (py - y0)[..., None]
    inside = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
    x0c = np.clip(x0, 0, w - 2)
    y0c = np.clip(y0, 0, h - 2)
    v = (im[y0c, x0c] * (1 - fx) * (1 - fy) + im[y0c, x0c + 1] * fx * (1 - fy)
         + im[y0c + 1, x0c] * (1 - fx) * fy + im[y0c + 1, x0c + 1] * fx * fy)
    v[~inside] = np.asarray(background, dtype=np.float64)
    return v


def fractions_to_weights(frac):
    """area fractions (...,K) -> uint8 weights summing to exactly 255."""
    f = np.clip(frac, 0, 1)
    f = f / f.sum(axis=-1, keepdims=True)
    w = np.floor(f * 255).astype(np.int32)
    rem = 255 - w.sum(axis=-1)
    order = np.argsort(-(f * 255 - w), axis=-1)
    for k in range(f.shape[-1]):
        idx = np.take_along_axis(order, np.full(order.shape[:-1] + (1,), k), axis=-1)[..., 0]
        add = (rem > k).astype(np.int32)
        np.put_along_axis(w, idx[..., None], np.take_along_axis(w, idx[..., None], axis=-1) + add[..., None], axis=-1)
    return w.astype(np.uint8)


def testcard(nr, nt, r_in, r_out, *, pattern_in=None, pattern_out=None):
    """sRGB test chart on the polar grid: concentric colour bands, a hue wheel,
    a grey wedge and saturation ramps.

    `r_in, r_out` bound the grid; `pattern_in, pattern_out` bound the annulus
    the chart is actually drawn on (they default to the grid).  Keeping them
    separate lets a BD-RE chart start at the real user-area radius while the
    stripe grid still starts at PSN 0x100000.
    """
    R, T = polar_grid(nr, nt, r_in, r_out)
    p_in = r_in if pattern_in is None else pattern_in
    p_out = r_out if pattern_out is None else pattern_out
    width = p_out - p_in
    if not width > 0:
        raise ValueError("test card pattern annulus must have positive width")
    u = (R - p_in) / width
    out = np.zeros((nr, nt, 3))
    bands = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0), (1, 1, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
    nb = len(bands)
    # inner 40 %: pure colour bands (rings)
    bi = np.clip((u / 0.4 * nb).astype(int), 0, nb - 1)
    ring = np.array(bands, dtype=np.float64)[bi]
    # 40..70 %: hue wheel (HSV, full saturation)
    h6 = T * 6.0
    k = np.stack([(5 + h6) % 6, (3 + h6) % 6, (1 + h6) % 6], axis=-1)
    hue = 1 - np.clip(np.minimum(k, 4 - k), 0, 1)
    # 70..85 %: 16-step grey wedge ; 85..100 %: saturation ramps of R, G, B, C, M, Y
    grey = np.repeat((np.floor(T * 16) / 15.0)[..., None], 3, axis=-1)
    sect = np.clip((T * 6).astype(int), 0, 5)
    base = np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0)], dtype=np.float64)[sect]
    s = ((T * 6) % 1.0)[..., None]
    ramp = base * s + (1 - s)
    out = np.where((u < 0.4)[..., None], ring, out)
    out = np.where(((u >= 0.4) & (u < 0.7))[..., None], hue, out)
    out = np.where(((u >= 0.7) & (u < 0.85))[..., None], grey, out)
    out = np.where((u >= 0.85)[..., None], ramp, out)
    out = np.where(((u >= 0.0) & (u < 1.0))[..., None], out, 0.0)
    return out


def _hsv_to_rgb(h, s, v):
    """Vectorised HSV -> RGB for arrays in [0, 1]; returns (..., 3)."""
    h6 = np.asarray(h) * 6.0
    k = np.stack([(5 + h6) % 6, (3 + h6) % 6, (1 + h6) % 6], axis=-1)
    v = np.asarray(v)
    s = np.asarray(s)
    if v.ndim == 1:
        v = v[:, None]
    if s.ndim == 1:
        s = s[:, None]
    return v - v * s * np.clip(np.minimum(k, 4 - k), 0, 1)


# radial test card: absolute band widths in mm.  R/G/B are 1 mm each; the grey
# and colour-scale sections are 10 mm each.  Anything beyond the 25.5 mm minimum
# becomes a black guard ring at the outer edge.
RADIAL_PURE = [((1, 0, 0), 1.0), ((0, 1, 0), 1.0), ((0, 0, 1), 1.0),
               ((0, 0, 0), 0.5), ((1, 1, 1), 0.5), ((0, 1, 1), 0.5),
               ((1, 0, 1), 0.5), ((1, 1, 0), 0.5)]
RADIAL_PURE_W = sum(w for _, w in RADIAL_PURE)
RADIAL_GREY_W = 10.0
RADIAL_COLOUR_W = 10.0
RADIAL_MIN_W = RADIAL_PURE_W + RADIAL_GREY_W + RADIAL_COLOUR_W


def testcard_radial(nr, nt, r_in, r_out, *, pattern_in=None, pattern_out=None):
    """Rotationally symmetric test chart: every band is a full circle.

    Absolute radial widths (not fractions), from the inner edge outwards:
      R, G, B            1.0 mm each
      K, W, C, M, Y      0.5 mm each
      16 grey steps      total 10.0 mm, black -> white
      6 hue ramps x 8     total 10.0 mm, white -> pure R/Y/G/C/B/M
      black guard        whatever radial extent is left over

    `r_in, r_out` bound the grid; `pattern_in, pattern_out` bound the annulus
    the bands are drawn on (they default to the grid).  The bands therefore
    start at the real user-area radius on a BD-RE, not at PSN 0x100000.

    Nothing depends on azimuth, so an uncalibrated inner radius or track
    alignment cannot change a ring's colour; rotating the disc only moves the
    two diffraction arcs, not the colour of a given radius.
    """
    p_in = r_in if pattern_in is None else pattern_in
    p_out = r_out if pattern_out is None else pattern_out
    width = p_out - p_in
    if width < RADIAL_MIN_W - 1e-9:
        raise ValueError(
            "radial test card needs at least %.1f mm radial extent (R/G/B 1 mm, "
            "grey 10 mm, colour 10 mm); got %.2f mm -- increase --r-out"
            % (RADIAL_MIN_W, width))
    # Grid row centres, expressed as mm from the actual pattern edge.
    x = r_in + (np.arange(nr) + 0.5) / nr * (r_out - r_in) - p_in
    row = np.zeros((nr, 3))

    start = 0.0
    for colour, w in RADIAL_PURE:
        m = (x >= start) & (x < start + w)
        row[m] = colour
        start += w

    m = (x >= RADIAL_PURE_W) & (x < RADIAL_PURE_W + RADIAL_GREY_W)
    g = np.clip(np.floor((x[m] - RADIAL_PURE_W) / RADIAL_GREY_W * 16) / 15.0, 0.0, 1.0)
    row[m] = g[:, None]

    m = (x >= RADIAL_PURE_W + RADIAL_GREY_W) & (x < RADIAL_PURE_W + RADIAL_GREY_W + RADIAL_COLOUR_W)
    v = (x[m] - RADIAL_PURE_W - RADIAL_GREY_W) / RADIAL_COLOUR_W
    hue = np.clip((v * 6).astype(int), 0, 5)
    sat = np.minimum(7, np.floor((v * 6 - hue) * 8)) / 7.0
    row[m] = _hsv_to_rgb(hue / 6.0, sat, np.ones(sat.size))

    return np.repeat(row[:, None, :], nt, axis=1)


# ------------------------------------------------------------------ jobs ---------
def clusters_for_radius(geometry, r_out_mm, lba0_psn=DATA_ZONE_FIRST_PSN, user_clusters=USER_CLUSTERS_25GB):
    """number of clusters (from LBA 0) needed to reach radius r_out, at most the user data area"""
    n = int(np.ceil(float(Spiral(geometry).cluster_of_radius(r_out_mm)) - 1e-9)) - zone_offset(lba0_psn)
    return max(min(n, user_clusters), 0)


def radius_of_cluster(geometry, n):
    """radius (mm) at the start of data-zone cluster n"""
    return float(Spiral(geometry).radius_of_cluster(n))


def make_job(out, srgb_polar, mixer, palette, geometry, r_in, r_out, clusters, lba0_psn=DATA_ZONE_FIRST_PSN,
             zone_um=50.0, stripe_tracks=300, lock=None, strategy=None, link="continuous", track_jitter=0.0,
             first_cluster=0, threads=0, gate_um=0.0, phase=None, color_blocks=0, dither_cells=0,
             finish_mode="auto", finish_chain=0, batch_clusters=0):
    """Write `<out>.map` and return the job dict for the Rust core.
    `phase` (a complete phase model) takes precedence over zone_um / track_jitter."""
    nr, nt = srgb_polar.shape[:2]
    frac = mixer.fractions(srgb_polar)
    w = fractions_to_weights(frac)
    w.tofile(out + ".map")
    job = dict(geometry=geometry, lba0_psn=lba0_psn, first_cluster=first_cluster, clusters=clusters, palette=palette,
               phase=phase or dict(zone_um=zone_um, track_jitter=track_jitter),
               map=dict(path=out + ".map", nr=nr, nt=nt, r_in_mm=r_in, r_out_mm=r_out),
               fallback=len(palette) - 1, lock=lock or default_lock(), link=link, stripe_tracks=stripe_tracks,
               gate_um=gate_um, out=out, threads=threads)
    if color_blocks:
        job["color_blocks"] = int(color_blocks)
    if dither_cells:
        job["dither_cells"] = int(dither_cells)
    if finish_mode and finish_mode != "auto":
        job["finish_mode"] = finish_mode
    if finish_chain:
        job["finish_chain"] = int(finish_chain)
    if batch_clusters:
        job["batch_clusters"] = int(batch_clusters)
    if strategy:
        job["strategy"] = strategy
    json.dump(job, open(out + ".job.json", "w"), indent=1)
    return job


def make_cartesian_job(out, img, mixer, palette, geometry, r_in, r_out, clusters, lba0_psn=DATA_ZONE_FIRST_PSN,
                       r_fit=None, mirror=False, rotate_turns=0.0, cell_um=0.0, stripe_tracks=0, lock=None,
                       strategy=None, link="continuous", first_cluster=0, threads=0, gate_um=0.0, phase=None,
                       color_blocks=0, dither_cells=0, finish_mode="auto", finish_chain=0, batch_clusters=0):
    """Write a Cartesian mixture map `<out>.map` directly from `img` (chunked for low RAM)
    and return `(job, (w, h))`.

    If `cell_um > 0` and the source image is finer than `cell_um` on the disc, it is
    downsampled with Lanczos to match `cell_um` (preventing aliasing and bounding map size).
    Pass `cell_um=0` to keep the source image's native resolution without resizing; smaller
    images are never upscaled (Rust bilinearly interpolates directly from the image pixels)."""
    r_fit = float(r_fit or r_out)
    im = img.convert("RGB")
    w, h = im.size
    if cell_um and cell_um > 0:
        max_short = int(round(2.0 * r_fit * 1000.0 / float(cell_um)))
        short = min(w, h)
        if max_short > 0 and short > max_short:
            scale = max_short / float(short)
            w = max(2, int(round(w * scale)))
            h = max(2, int(round(h * scale)))
            im = im.resize((w, h), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.uint8)
    with open(out + ".map", "wb") as f:
        for y0 in range(0, h, 256):
            y1 = min(y0 + 256, h)
            strip = arr[y0:y1].astype(np.float64) / 255.0
            frac = mixer.fractions(strip)
            f.write(fractions_to_weights(frac).tobytes())
    job = dict(geometry=geometry, lba0_psn=lba0_psn, first_cluster=first_cluster, clusters=clusters, palette=palette,
               phase=phase or dict(zone_um=50.0),
               map=dict(path=out + ".map", kind="cartesian", w=w, h=h, r_in_mm=r_in, r_out_mm=r_out,
                        r_fit_mm=r_fit, mirror=bool(mirror), rotate_turns=float(rotate_turns)),
               fallback=len(palette) - 1, lock=lock or default_lock(), link=link, stripe_tracks=stripe_tracks,
               gate_um=gate_um, out=out, threads=threads)
    if color_blocks:
        job["color_blocks"] = int(color_blocks)
    if dither_cells:
        job["dither_cells"] = int(dither_cells)
    if finish_mode and finish_mode != "auto":
        job["finish_mode"] = finish_mode
    if finish_chain:
        job["finish_chain"] = int(finish_chain)
    if batch_clusters:
        job["batch_clusters"] = int(batch_clusters)
    if strategy:
        job["strategy"] = strategy
    json.dump(job, open(out + ".job.json", "w"), indent=1)
    return job, (w, h), im


# --------------------------------------------------------------- preview ---------
def preview_polar(acc, n, cal, mixer):
    """Predicted appearance on the polar grid from the verifier's accumulation map.

    For every cell and pattern the *coherent* line power is |sum A|^2 / (n_k n_total),
    i.e. only light that all tracks of the cell diffract in phase is counted."""
    ntot = n.sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pw = np.abs(acc) ** 2 / (n * ntot[..., None])
    pw = np.nan_to_num(pw)
    area = np.stack([pw[..., k] / cal[k]["amp_all"] ** 2 for k in range(3)], axis=-1)
    rgb = mixer.render(area)
    rgb[ntot == 0] = 0.0
    return rgb, area


def polar_to_cartesian(polar, r_in, r_out, size=1024, r_view=None, bg=(0.15, 0.15, 0.17)):
    nr, nt = polar.shape[:2]
    r_view = r_view or 60.0
    yy, xx = np.mgrid[0:size, 0:size]
    x = (xx + 0.5 - size / 2) / (size / 2) * r_view
    y = (yy + 0.5 - size / 2) / (size / 2) * r_view
    r = np.hypot(x, y)
    t = (np.arctan2(y, x) / (2 * np.pi)) % 1.0
    ri = ((r - r_in) / (r_out - r_in) * nr).astype(int)
    ti = np.clip((t * nt).astype(int), 0, nt - 1)
    ok = (ri >= 0) & (ri < nr)
    out = np.empty((size, size, 3))
    out[:] = bg
    out[ok] = polar[ri[ok], ti[ok]]
    hole = r < 7.5
    out[hole] = (0.0, 0.0, 0.0)
    return out


def save_png(path, rgb):
    Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)
