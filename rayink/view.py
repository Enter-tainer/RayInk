"""What a camera or the eye sees: partially coherent imaging of a small patch of the written disc.

The palette and the verifier score every frame against its target phase.  That says nothing about
how the light of neighbouring tracks adds up in a real observation, where a small source (the sun,
an LED) illuminates the disc coherently over ~70 um and the eye resolves ~50 um: a few hundred
tracks contribute *coherently* to every picture element.  This module simulates exactly that:

  * `extract_patch` cuts a patch (tracks x arc) out of a dump of written channel levels, placing
    every channel bit where a given *true* geometry puts it (which may differ from the geometry
    the generator believed in);
  * `render` illuminates it from a source of finite angular size with a broadband spectrum, images
    it through a finite pupil and returns CIE XYZ per picture element.

Scalar optics, marks = +-1 reflectance modulation, first diffraction order only -- the same
idealisation as `optics.py`.  Geometry: disc centre at the origin, a point at radius r and azimuth d
(from the y axis) is at (r sin d, r cos d); the in-plane momentum transfer K = sin(theta_in) +
sin(theta_out) points along x, so at azimuth d its tangential part is K cos d (it selects the
wavelength, lambda = Lambda K cos d) and its radial part is K sin d.
"""
import numpy as np

from . import optics
from .ref.bdconst import RUB_CBS
from .geometry import Spiral


def patch_clusters(geometry, r_mm, n_tracks, margin=2):
    """(first data-zone cluster, count) covering `n_tracks` tracks centred on radius r"""
    sp = Spiral(geometry)
    t0 = np.floor(float(sp.turns_of_radius(r_mm))) - n_tracks // 2
    first = max(int(float(sp.x_of_turns(t0)) // RUB_CBS) - margin, 0)
    last = int(float(sp.x_of_turns(t0 + n_tracks + 1)) // RUB_CBS) + margin
    return first, last - first + 1


def extract_patch(dump_path, dump_first_cluster, geometry, r_mm, n_tracks, n_samples, azimuth=0.5):
    """Cut [n_tracks, n_samples] levels (+-1, int8) out of a level dump.

    `dump_path` holds RUB_CBS levels per cluster, starting with data-zone cluster
    `dump_first_cluster`.  Column j of every track is at the same azimuth; neighbouring columns are
    one channel bit apart on the middle track.  Returns (levels, track radii in mm)."""
    lv = np.memmap(dump_path, dtype=np.int8, mode="r")
    sp = Spiral(geometry)
    t0 = np.floor(float(sp.turns_of_radius(r_mm))) - n_tracks // 2
    tau = t0 + np.arange(n_tracks) + azimuth - sp.theta0
    start = sp.x_of_turns(tau)
    radii = sp.radius_of_x(start)
    r_ref = radii[n_tracks // 2]
    j = np.arange(n_samples) - n_samples // 2
    out = np.empty((n_tracks, n_samples), dtype=np.int8)
    base = dump_first_cluster * RUB_CBS
    for k in range(n_tracks):
        idx = np.floor(start[k] + j * (radii[k] / r_ref)).astype(np.int64) - base
        if idx[0] < 0 or idx[-1] >= lv.size:
            raise ValueError("patch leaves the dumped clusters (track %d)" % k)
        out[k] = lv[idx[0]:idx[-1] + 1][idx - idx[0]]
    return out, radii


def _semicircle(n):
    """n sample points across a uniform disc's diameter (in units of its radius) and weights"""
    u = (np.arange(n) + 0.5) / n * 2 - 1
    w = np.sqrt(1 - u * u)
    return u, w / w.sum()


def render(levels, radii_mm, cb_nm, K=0.60, sector_deg=0.0, res_um=55.0, source_mrad=4.65, incidence_deg=37.0,
           wavelengths=None, light="planck:5800", block=128, dy_um=8.0, radial_source_points=5):
    """Image the patch.  Returns dict(xyz [ny, nx, 3], x_um, y_um, spectrum [n_lambda] (mean power)).

    K, sector_deg     momentum transfer and azimuth of the patch centre from the middle of the lit sector
    res_um            FWHM of the intensity point spread function on the disc (eye at 30 cm: ~55 um)
    source_mrad       angular radius of the source (sun: 4.65 mrad); 0 = fully coherent
    incidence_deg     angle of incidence, only used to convert the source size into a spread of K
    """
    wl = np.arange(400.0, 701.0, 2.0) if wavelengths is None else np.asarray(wavelengths, dtype=np.float64)
    n_tracks, n_samples = levels.shape
    nb = n_samples // block
    a = cb_nm * 1e-3                                           # um
    r_ref = radii_mm[n_tracks // 2] * 1e3                      # um
    xs = (np.arange(nb * block) - nb * block / 2 + 0.5) * a    # arc position on the middle track, um
    d = np.deg2rad(sector_deg) + xs / r_ref                    # azimuth of every column
    xb = xs.reshape(nb, block).mean(axis=1)
    db = np.deg2rad(sector_deg) + xb / r_ref
    dr = (radii_mm - radii_mm[n_tracks // 2]) * 1e3            # um
    m = levels[:, :nb * block].astype(np.float32).reshape(n_tracks, nb, block)
    sig_a = res_um / 1.665                                     # amplitude PSF sigma for this intensity FWHM
    ys = np.arange(dr[0] + 1.5 * sig_a, dr[-1] - 1.5 * sig_a, dy_um)
    H = np.exp(-(ys[:, None] - dr[None, :]) ** 2 / (2 * sig_a ** 2)).astype(np.complex64)
    kx = np.arange(-int(3 * sig_a / (block * a)) - 1, int(3 * sig_a / (block * a)) + 2)
    gx = np.exp(-(kx * block * a) ** 2 / (2 * sig_a ** 2)).astype(np.float32)
    gx /= np.sqrt((gx ** 2).sum())
    H /= np.sqrt((np.abs(H) ** 2).sum(axis=1, keepdims=True))  # incoherent unit-amplitude tracks -> mean intensity 1
    su, sw = _semicircle(radial_source_points) if source_mrad > 0 else (np.zeros(1), np.ones(1))
    inten = np.empty((wl.size, ys.size, nb), dtype=np.float32)
    for li, lam in enumerate(wl * 1e-3):                       # um
        car = np.exp(-2j * np.pi * (K * r_ref / lam) * np.sin(d)).astype(np.complex64).reshape(nb, block)
        e = np.einsum("kbj,bj->kb", m, car) / block            # demodulated field of every track, [tracks, nb]
        acc = np.zeros((ys.size, nb), dtype=np.float32)
        for u, w in zip(su, sw):
            kr = K * np.sin(db)[None, :] + u * source_mrad * 1e-3          # radial momentum transfer
            f = H @ (e * np.exp(-2j * np.pi * dr[:, None] * kr / lam).astype(np.complex64))
            f = np.apply_along_axis(lambda row: np.convolve(row, gx, mode="same"), 1, f)
            acc += w * (f.real ** 2 + f.imag ** 2)
        inten[li] = acc
    if source_mrad > 0:
        # the source's extent along the track changes K_t, i.e. which wavelength a grating sends to
        # the viewer: for the intensity this is a blur over wavelength
        half = 550.0 * source_mrad * 1e-3 * np.cos(np.deg2rad(incidence_deg)) / K
        n = max(int(round(half / (wl[1] - wl[0]))), 0)
        if n > 0:
            kk = np.arange(-n, n + 1) / (n + 0.5)
            ker = np.sqrt(1 - kk * kk)
            ker /= ker.sum()
            pad = np.concatenate([inten[:1].repeat(n, 0), inten, inten[-1:].repeat(n, 0)])
            inten = sum(ker[i] * pad[i:i + wl.size] for i in range(2 * n + 1))
    s = optics.illuminant(wl, light)
    cmf = optics.cmf(wl)                                        # [n, 3]
    wgt = (s[:, None] * cmf) / (s * cmf[:, 1]).sum()            # a flat spectrum of intensity 1 -> Y = 1
    xyz = np.einsum("lyx,lc->yxc", inten, wgt.astype(np.float32))
    return dict(xyz=xyz, x_um=xb, y_um=ys, spectrum=inten.mean(axis=(1, 2)), wavelengths=wl)


def stats(xyz, x_um, y_um, trend_um=1500.0):
    """Speckle statistics of a rendered patch (`x_um`, `y_um`: the pixel positions `render` returned).

    Returns dict(Y mean, contrast = std/mean of Y after removing the slow trend along the track,
    chroma = rms distance of the CIE 1976 u'v' chromaticity from the local mean,
    grain_um = (along track, across tracks) half-maximum width of the autocorrelation of Y)."""
    Y = xyz[..., 1].astype(np.float64)
    dx = float(np.mean(np.diff(x_um)))
    n = max(int(trend_um / dx) | 1, 3)
    ker = np.ones(n) / n

    def smooth(v):
        pad = np.pad(v, ((0, 0), (n // 2, n // 2)), mode="reflect")
        return np.apply_along_axis(lambda r: np.convolve(r, ker, mode="valid"), 1, pad)

    trend = smooth(Y).mean(axis=0, keepdims=True)
    rel = Y / np.maximum(trend, 1e-12)
    den = xyz[..., 0] + 15 * xyz[..., 1] + 3 * xyz[..., 2] + 1e-12
    up, vp = 4 * xyz[..., 0] / den, 9 * xyz[..., 1] / den
    tot = xyz.sum(axis=(0, 1))
    dt = tot[0] + 15 * tot[1] + 3 * tot[2]
    chroma = float(np.sqrt(np.average((up - 4 * tot[0] / dt) ** 2 + (vp - 9 * tot[1] / dt) ** 2, weights=Y)))
    f = rel - rel.mean()

    def width(axis, step):
        ac = np.fft.irfft(np.abs(np.fft.rfft(f, axis=axis)) ** 2, n=f.shape[axis], axis=axis).mean(axis=1 - axis)
        ac = ac / ac[0]
        below = np.nonzero(ac[:len(ac) // 2] < 0.5)[0]
        return float(2 * below[0] * step) if below.size else float("inf")

    dy = float(np.mean(np.diff(y_um)))
    return dict(Y=float(Y.mean()), contrast=float(rel.std() / rel.mean()), chroma=chroma,
                grain_um=(width(1, dx), width(0, dy)))


def to_srgb(xyz, exposure=1.0, light="planck:5800"):
    """XYZ -> displayable sRGB (uint8): white-balanced to the light source, clipped after `exposure`"""
    adapt = optics.adapt_matrix(optics.white_xyz(light), optics.D65_XYZ)
    lin = np.clip((np.asarray(xyz, dtype=np.float64) * exposure) @ adapt.T @ optics.M_XYZ2RGB.T, 0.0, 1.0)
    return (optics.linear_to_srgb(lin) * 255 + 0.5).astype(np.uint8)
