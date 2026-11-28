"""Colour model and mixture-map helpers."""
import numpy as np
from rayink import optics as o, art


def test_cmf_and_white():
    assert abs(o.cmf(555.0)[1] - 1.0) < 1e-3
    lam = np.arange(400.0, 701.0, 5.0)
    assert np.abs(o.cmf(lam) - o.cmf_fit(lam)).max() < 0.03          # table vs analytic fit
    assert np.allclose(o.xy(o.D65_XYZ), [0.3127, 0.3290], atol=2e-4)
    assert np.allclose(o.xy(o.white_xyz("planck:6500")), [0.3135, 0.3237], atol=2e-3)


def test_mixer_roundtrip_and_gamut():
    K = 0.6
    prim = np.array([o.line_xyz(w / (K * 74.5), 0.60, K) for w in (612, 540, 462)])
    dark = 0.03 * prim.sum(axis=0) / 3
    m = o.Mixer(prim + dark, dark_xyz=dark)
    cov, _ = m.gamut_coverage()
    assert cov > 0.99
    rng = np.random.default_rng(0)
    c = 0.05 + 0.75 * rng.random((500, 3))                           # keep clear of the display clip at 1.0
    f = m.fractions(c)
    assert f.min() >= -1e-9 and np.allclose(f.sum(axis=-1), 1.0)
    back = m.render(f[:, :3])
    lift = m.render(np.zeros(3))                                     # black level of the dark pattern
    # in-gamut colours come back as requested, lifted by the dark level (linear light)
    lin = o.srgb_to_linear(back) - o.srgb_to_linear(lift)
    assert np.abs(lin - o.srgb_to_linear(c)).max() < 2e-2
    w = m.fractions(np.ones(3))
    assert abs(w[:3].sum() - 1.0) < 1e-6                             # white uses the whole area


def test_weights_sum_to_255():
    rng = np.random.default_rng(1)
    f = rng.random((40, 50, 4))
    f /= f.sum(axis=-1, keepdims=True)
    w = art.fractions_to_weights(f)
    assert w.dtype == np.uint8 and np.all(w.sum(axis=-1) == 255)
    assert np.abs(w / 255.0 - f).max() <= 1.0 / 255 + 1e-9


def test_psd_normalisation():
    n = 1 << 18
    y = np.sign(np.cos(2 * np.pi * (np.arange(n) + 0.5) / 12.081))
    f, P = o.psd(y, 1 << 14)
    assert abs(P.sum() - 1.0) < 1e-2
    k = np.argmax(P)
    assert abs(1.0 / f[k] - 12.081) < 0.05
    assert abs(P[k - 3:k + 4].sum() - 2 * (2 / np.pi) ** 2) < 0.02   # fundamental of a square wave: 8/pi^2


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn()
            print(k, "OK")
