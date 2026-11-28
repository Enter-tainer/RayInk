"""Diffraction colour model: written pattern -> spectrum -> CIE XYZ -> sRGB.

Geometry (first order, grating vector along the track):
    lambda = K * Lambda ,   K = |sin(theta_in) + sin(theta_out)|   (tangential components)
so a pattern with spatial frequency f (cycles per channel bit of length a)
sends wavelength  lambda = K * a / f  to the viewer.

For an observer with fixed angular acceptance the received spectral power is
    E(lambda) ~ I(lambda) * S(K a / lambda) / lambda
with S the power spectral density per unit spatial frequency; summing FFT bins
this means "weight the power of every bin by  lambda * I(lambda)".
"""
import numpy as np

# ---- CIE 1931 2-deg colour matching functions -------------------------------------
from .cie1931 import CIE1931, CIE1931_START, CIE1931_STEP


def cmf(lam_nm):
    """-> array (..., 3) of xbar, ybar, zbar (tabulated CIE data, linear interpolation)."""
    lam = np.asarray(lam_nm, dtype=np.float64)
    t = (lam - CIE1931_START) / CIE1931_STEP
    i = np.clip(np.floor(t).astype(int), 0, len(CIE1931) - 2)
    f = np.clip(t - i, 0.0, 1.0)[..., None]
    out = CIE1931[i] * (1 - f) + CIE1931[i + 1] * f
    out = np.where(((lam < 380) | (lam > 780))[..., None], 0.0, out)
    return out


def _g(lam, mu, s1, s2):
    s = np.where(lam < mu, s1, s2)
    return np.exp(-0.5 * ((lam - mu) / s) ** 2)


def cmf_fit(lam_nm):
    """Analytic multi-lobe fit of Wyman, Sloan & Shirley (JCGT 2013); used as a cross-check."""
    lam = np.asarray(lam_nm, dtype=np.float64)
    x = 1.056 * _g(lam, 599.8, 37.9, 31.0) + 0.362 * _g(lam, 442.0, 16.0, 26.7) - 0.065 * _g(lam, 501.1, 20.4, 26.2)
    y = 0.821 * _g(lam, 568.8, 46.9, 40.5) + 0.286 * _g(lam, 530.9, 16.3, 31.1)
    z = 1.217 * _g(lam, 437.0, 11.8, 36.0) + 0.681 * _g(lam, 459.0, 26.0, 13.8)
    return np.stack([x, y, z], axis=-1)


def illuminant(lam_nm, kind="planck:6500"):
    """Relative spectral power of the light source."""
    lam = np.asarray(lam_nm, dtype=np.float64)
    if kind == "E":
        return np.ones_like(lam)
    if kind.startswith("planck:"):
        T = float(kind.split(":")[1])
        l = lam * 1e-9
        c2 = 1.438776877e-2
        v = 1.0 / (l ** 5 * (np.exp(c2 / (l * T)) - 1.0))
        l0 = 560e-9
        return v / (1.0 / (l0 ** 5 * (np.exp(c2 / (l0 * T)) - 1.0)))
    raise ValueError(kind)


def white_xyz(kind="planck:6500"):
    lam = np.arange(380.0, 781.0, 1.0)
    w = (cmf(lam) * illuminant(lam, kind)[:, None]).sum(axis=0)
    return w / w[1]


# ---- sRGB ---------------------------------------------------------------------
M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]])
M_XYZ2RGB = np.linalg.inv(M_RGB2XYZ)
D65_XYZ = M_RGB2XYZ @ np.ones(3)
_BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])


def adapt_matrix(src_white, dst_white):
    """Bradford chromatic adaptation XYZ(src white) -> XYZ(dst white)."""
    s = _BRADFORD @ src_white
    d = _BRADFORD @ dst_white
    return np.linalg.inv(_BRADFORD) @ np.diag(d / s) @ _BRADFORD


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def xy(XYZ):
    XYZ = np.asarray(XYZ, dtype=np.float64)
    s = XYZ.sum(axis=-1, keepdims=True)
    return (XYZ[..., :2] / np.where(s == 0, 1, s))


SRGB_PRIMARIES_XY = np.array([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]])

# ---- spectra of written patterns ------------------------------------------------


def psd(levels, nfft=1 << 14):
    """Welch power spectrum of a +-1 level sequence.

    Returns (f, P): f in cycles per channel bit (0 .. 0.5), P = power per FFT bin,
    normalised so that P.sum() == mean(levels**2) (one-sided, both orders folded)."""
    y = np.asarray(levels, dtype=np.float32)
    nseg = len(y) // nfft
    win = np.hanning(nfft).astype(np.float32)
    acc = np.zeros(nfft // 2 + 1)
    step = max(1, nseg // 4096)
    cnt = 0
    for i in range(0, nseg, step):
        seg = y[i * nfft:(i + 1) * nfft] * win
        acc += np.abs(np.fft.rfft(seg)) ** 2
        cnt += 1
    P = acc / cnt / (win ** 2).sum() / nfft
    P[1:-1] *= 2.0
    return np.arange(nfft // 2 + 1) / nfft, P


def zoh(f):
    """|sinc|^2 response of rectangular marks one channel bit wide."""
    return np.sinc(f) ** 2


def pattern_xyz(f, P, K, cb_nm=74.5, light="planck:6500", apply_zoh=True):
    """XYZ (arbitrary common scale) seen from a region with power spectrum (f, P)."""
    f = np.asarray(f)
    ok = f > 0
    lam = np.zeros_like(f)
    lam[ok] = K * cb_nm / f[ok]
    w = P * (zoh(f) if apply_zoh else 1.0) * lam * illuminant(np.where(ok, lam, 500.0), light)
    return (cmf(lam) * w[:, None])[ok].sum(axis=0)


def line_xyz(period_cb, amp, K, cb_nm=74.5, light="planck:6500"):
    """XYZ of an ideal single line of amplitude `amp` (per order) at the given period."""
    lam = K * cb_nm * period_cb
    return cmf(lam) * (2 * amp ** 2) * zoh(1.0 / period_cb) * lam * illuminant(lam, light)


# ---- colour mixing ----------------------------------------------------------------


class Mixer:
    """Area-fraction mixing of three (or more) primaries plus a dark pattern.

    prim_xyz: (K,3) XYZ of each primary at full area, same scale; the dark
    pattern contributes `dark_xyz` (its residual haze).  Colours are requested in
    sRGB; sRGB white is mapped to the light source's white (Bradford)."""

    def __init__(self, prim_xyz, dark_xyz=None, light="planck:6500", gamma=1.0):
        self.P = np.asarray(prim_xyz, dtype=np.float64)      # (3,3) rows = primaries
        assert self.P.shape == (3, 3), "exactly three chromatic primaries are supported"
        self.dark = np.zeros(3) if dark_xyz is None else np.asarray(dark_xyz, dtype=np.float64)
        self.light = light
        self.gamma = gamma           # intensity ~ area**gamma (1 = incoherent stripes, 2 = fully coherent dither)
        self.A = adapt_matrix(D65_XYZ, white_xyz(light))
        # mixing matrix: XYZ = a @ (P - dark) + dark   (the uncovered area is dark)
        self.Minv = np.linalg.inv((self.P - self.dark).T)
        # global scale: the most demanding corner of the sRGB cube must fit in area <= 1
        corners = np.array([[r, g, b] for r in (0, 1) for g in (0, 1) for b in (0, 1)], dtype=np.float64)[1:]
        need = self._raw(corners).clip(min=0)
        need = need ** (1.0 / gamma)
        self.scale = 1.0 / need.sum(axis=1).max()

    def _raw(self, lin_rgb):
        t = (np.asarray(lin_rgb) @ M_RGB2XYZ.T) @ self.A.T
        return t @ self.Minv.T

    def fractions(self, srgb):
        """srgb (...,3) in 0..1 -> area fractions (...,4): three primaries + dark.
        Out-of-gamut colours are desaturated towards their own grey."""
        lin = srgb_to_linear(srgb)
        a = self._raw(lin) * self.scale
        neg = a.min(axis=-1) < 0
        if np.any(neg):
            # mix with grey of equal luminance until all weights are >= 0
            Y = lin @ M_RGB2XYZ[1]
            grey = self._raw(np.repeat(Y[..., None], 3, axis=-1)) * self.scale
            d = a - grey
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(d < 0, grey / -d, np.inf).min(axis=-1)
            t = np.clip(t, 0.0, 1.0)
            a = np.where(neg[..., None], grey + d * t[..., None], a)
        a = np.clip(a, 0.0, None)
        if self.gamma != 1.0:
            a = a ** (1.0 / self.gamma)
        s = a.sum(axis=-1, keepdims=True)
        a = np.where(s > 1.0, a / np.maximum(s, 1e-12), a)
        return np.concatenate([a, 1.0 - a.sum(axis=-1, keepdims=True)], axis=-1)

    def render(self, area):
        """area fractions (...,3) of the primaries -> displayed sRGB (0..1), same scale
        as `fractions` (so that fractions -> render is the identity inside the gamut)."""
        a = np.asarray(area, dtype=np.float64) ** self.gamma
        xyz = a @ (self.P - self.dark) + self.dark
        lin = (xyz @ np.linalg.inv(self.A).T) @ M_XYZ2RGB.T / self.scale
        return linear_to_srgb(lin)

    def gamut_coverage(self, n=200):
        """Fraction of the sRGB chromaticity triangle inside the primaries' triangle."""
        pr = xy(self.P @ np.linalg.inv(self.A).T)      # primaries as seen relative to D65 white
        return triangle_coverage(SRGB_PRIMARIES_XY, pr, n), pr


def triangle_coverage(tri_a, tri_b, n=200):
    """Fraction of the area of triangle a that lies inside triangle b (sampling)."""
    u, v = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n)
    m = u + v <= 1
    pts = tri_a[0] + u[m][:, None] * (tri_a[1] - tri_a[0]) + v[m][:, None] * (tri_a[2] - tri_a[0])

    def side(p, a, b):
        return (b[0] - a[0]) * (p[:, 1] - a[1]) - (b[1] - a[1]) * (p[:, 0] - a[0])

    s = [side(pts, tri_b[i], tri_b[(i + 1) % 3]) for i in range(3)]
    inside = ((s[0] >= 0) & (s[1] >= 0) & (s[2] >= 0)) | ((s[0] <= 0) & (s[1] <= 0) & (s[2] <= 0))
    return float(inside.mean())
