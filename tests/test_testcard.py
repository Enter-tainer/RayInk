"""Radial test card: every band is a full circle."""
import numpy as np
from rayink import art


def test_radial_testcard_is_rotationally_symmetric():
    c = art.testcard_radial(300, 64, 24.615, 51.0)
    assert c.shape == (300, 64, 3)
    assert np.array_equal(c, np.repeat(c[:, :1, :], 64, axis=1))
    assert c.min() >= 0.0 and c.max() <= 1.0


def test_radial_testcard_band_widths():
    r_in, r_out, nr = 24.615, 51.0, 300
    c = art.testcard_radial(nr, 8, r_in, r_out)
    width = r_out - r_in
    x = (np.arange(nr) + 0.5) / nr * width
    mm_per_row = width / nr

    def extent(mask):
        return mask.sum() * mm_per_row

    # R/G/B each 1 mm; allow one row of quantisation at each edge
    for colour in ([1, 0, 0], [0, 1, 0], [0, 0, 1]):
        m = np.all(np.isclose(c[:, 0], colour), axis=-1)
        assert extent(m) >= 1.0 - 2 * mm_per_row, (colour, extent(m))
    # grey section 10 mm and colour section 10 mm
    assert extent((x >= 5.5) & (x < 15.5)) >= 10.0 - 2 * mm_per_row
    assert extent((x >= 15.5) & (x < 25.5)) >= 10.0 - 2 * mm_per_row


def test_radial_testcard_sections():
    r_in, r_out, nr = 24.615, 51.0, 300
    c = art.testcard_radial(nr, 8, r_in, r_out)
    width = r_out - r_in

    def at(x_mm):
        return c[int(x_mm / width * nr), 0]

    assert np.allclose(at(0.5), [1, 0, 0])       # R
    assert np.allclose(at(1.5), [0, 1, 0])       # G
    assert np.allclose(at(2.5), [0, 0, 1])       # B
    g = at(10.5)                                  # grey
    assert np.allclose(g, g[0])
    f = at(20.0)                                  # colour ramp
    assert np.ptp(f) > 0.1


def test_radial_testcard_starts_at_pattern_in():
    """The bands must start at the real burn radius even when the map grid
    starts at r0 (the BD-RE case)."""
    r0, r_in, r_out, nr = 24.0, 24.615, 51.0, 800
    c = art.testcard_radial(nr, 4, r0, r_out, pattern_in=r_in, pattern_out=r_out)
    radius = r0 + (np.arange(nr) + 0.5) / nr * (r_out - r0)
    assert np.all(c[radius < r_in] == 0.0)
    first = int(np.argmax(radius >= r_in))
    assert np.allclose(c[first, 0], [1, 0, 0])          # R band starts at r_in
    # The R band is 1 mm wide; allow two grid rows of quantisation.  Restrict
    # to the inner bands: the hue ramp later also passes through pure R.
    mm_per_row = (r_out - r0) / nr
    inner = (radius >= r_in) & (radius < r_in + 2.0)
    r_rows = np.all(np.isclose(c[:, 0], [1, 0, 0]), axis=-1) & inner
    assert abs(r_rows.sum() * mm_per_row - 1.0) <= 2 * mm_per_row


def test_testcard_starts_at_pattern_in():
    r0, r_in, r_out, nr = 24.0, 24.615, 51.0, 400
    c = art.testcard(nr, 64, r0, r_out, pattern_in=r_in, pattern_out=r_out)
    radius = r0 + (np.arange(nr) + 0.5) / nr * (r_out - r0)
    assert np.all(c[radius < r_in] == 0.0)
    first = int(np.argmax(radius >= r_in))
    assert np.allclose(c[first, 0], [1, 0, 0])          # first 40 % ring starts here


def test_radial_testcard_rejects_short_extent():
    try:
        art.testcard_radial(84, 8, 24.0, 28.0)
    except ValueError as exc:
        assert "25.5" in str(exc)
    else:
        raise AssertionError("short radial test card should be rejected")


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn()
            print(k, "OK")
