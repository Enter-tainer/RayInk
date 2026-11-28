"""Imaging simulator (rayink/view.py) on synthetic gratings: the qualitative facts the
conclusions rest on must come out of ideal patterns, without any encoder involved."""
import numpy as np

from rayink import view

P, CB, R_MM, TRACKS, SAMPLES = 12.0, 74.5, 30.0, 640, 32768
RADII = R_MM + 0.00032 * (np.arange(TRACKS) - TRACKS // 2)
K = 535.0 / (P * CB)                       # the grating shows 535 nm at the middle of the lit sector
WL = np.arange(480.0, 591.0, 3.0)


def grating(phase, radial_lines=False):
    """Ideal square grating; `phase` [tracks, samples] or broadcastable, in cycles.

    Every column of the patch is one azimuth.  Default: the same period (in channel bits) on every
    track, like a pattern that runs freely along the spiral.  `radial_lines`: the same number of
    lines per revolution on every track, like the aligned zones."""
    j = np.arange(SAMPLES)[None, :] - SAMPLES // 2
    x = j * (np.ones_like(RADII)[:, None] if radial_lines else RADII[:, None] / R_MM)
    return np.where(np.cos(2 * np.pi * (x / P + phase)) >= 0, 1, -1).astype(np.int8)


def look(levels, **kw):
    img = view.render(levels, RADII, CB, K=K, wavelengths=WL, **kw)
    return img, view.stats(img["xyz"], img["x_um"], img["y_um"])


def test_aligned_tracks_give_one_bright_radial_line():
    img, st = look(grating(0.0, radial_lines=True))
    y = img["xyz"][..., 1].mean(axis=0)                      # profile along the track
    centre = np.argmax(y)
    assert abs(img["x_um"][centre]) < 300                    # at the middle of the sector ...
    half = img["x_um"][y > y.max() / 2]
    assert half.max() - half.min() < 700                     # ... less than 0.7 mm wide
    assert y.max() > 20 * np.median(y)


def test_random_phase_per_track_speckles_and_cells_along_the_track_average_it():
    rng = np.random.default_rng(1)
    # like the first real test card: radial lines, one random phase per track
    per_track, s_track = look(grating(rng.random((TRACKS, 1)), radial_lines=True))
    cell = 138                                               # 2 DC blocks
    ph = np.repeat(rng.random((TRACKS, SAMPLES // cell + 1)), cell, axis=1)[:, :SAMPLES]
    per_cell, s_cell = look(grating(ph))
    assert s_track["contrast"] > 0.45, s_track
    assert s_cell["contrast"] < 0.7 * s_track["contrast"], (s_cell, s_track)
    assert s_cell["grain_um"][0] < 200 < s_track["grain_um"][0], (s_cell, s_track)
    # the same light is diffracted either way; the cells only spread it over more wavelengths
    wide = view.render(grating(ph), RADII, CB, K=K, wavelengths=np.arange(400.0, 701.0, 4.0))["spectrum"].sum() * 4
    narrow = view.render(grating(rng.random((TRACKS, 1)), radial_lines=True), RADII, CB, K=K,
                         wavelengths=np.arange(400.0, 701.0, 4.0))["spectrum"].sum() * 4
    assert 0.6 < wide / narrow < 1.4, wide / narrow


def test_larger_source_reduces_speckle():
    rng = np.random.default_rng(2)
    lv = grating(rng.random((TRACKS, 1)), radial_lines=True)
    _, sun = look(lv)
    _, lamp = look(lv, source_mrad=40.0, radial_source_points=33)
    assert lamp["contrast"] < 0.6 * sun["contrast"], (lamp, sun)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print(k, "OK")
