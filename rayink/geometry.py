"""Disc geometry: where on the disc is channel bit x?

The spiral is described by

    r0_mm            radius of the first channel bit of the data zone (PSN 0x100000)
    track_pitch_um   radial pitch; with a profile: the pitch at radius `poly_r_in_mm`
    cb_nm            channel bit length along the track
    theta0_turns     azimuth of that first channel bit
    pitch_poly       optional [c1, c2, c3]:  pitch(r) = track_pitch_um * (1 + c1 u + c2 u^2 + c3 u^3),
                     u = (r - poly_r_in_mm) / (poly_r_out_mm - poly_r_in_mm)

`core/src/geom.rs` implements the same model; `tests/test_geometry.py` keeps the two in step.
The picture is placed by turns(x) only, so what has to be right is this function -- not the
metric radii.  A photo-based calibration of the *twist* (how far a drawn radial line is wound
up) determines it far better than any direct measurement of radii or pitch could.

The profile and the (inner radius, outer radius, sector count) parameterisation are those of
DiscImageStudio's disc presets, so its calibration results can be used directly
(`from_inner_outer`).  Media layouts (`MEDIA`) say where LBA 0 sits inside the data zone.
"""
import numpy as np

from .ref.bdconst import DATA_ZONE_FIRST_PSN, RUB_CBS, USER_CLUSTERS_25GB

# single layer, 25 GB.  lba0_psn: PSN of the first user sector; clusters: size of the user data area
MEDIA = {
    # BD-R written sequentially without spare areas
    "bd-r": dict(lba0_psn=DATA_ZONE_FIRST_PSN, clusters=USER_CLUSTERS_25GB),
    # BD-RE formatted with the default spare areas: 4096 clusters inside, 8192 clusters outside
    "bd-re": dict(lba0_psn=DATA_ZONE_FIRST_PSN + 4096 * 32, clusters=USER_CLUSTERS_25GB - 4096 - 8192),
}

_GL_X = np.array([-0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
                  0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363])
_GL_W = np.array([0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
                  0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763])
_TABLE_STEP_MM = 0.02
_TABLE_END_MM = 60.5


class Spiral:
    """turns(x), radius(x) and their inverses for a geometry dict (see module docstring)."""

    def __init__(self, geometry):
        self.g = dict(geometry)
        self.r0 = float(geometry["r0_mm"])
        self.p0 = float(geometry["track_pitch_um"]) * 1e-3          # mm
        self.a = float(geometry["cb_nm"]) * 1e-6                    # mm
        self.theta0 = float(geometry.get("theta0_turns", 0.0))
        poly = geometry.get("pitch_poly")
        self.poly = None if poly is None or not any(poly) else tuple(float(c) for c in poly)
        if self.poly is not None:
            self.ra = float(geometry["poly_r_in_mm"])
            self.rb = float(geometry["poly_r_out_mm"])
            n = int(np.ceil((_TABLE_END_MM - self.r0) / _TABLE_STEP_MM))
            self.nodes = self.r0 + _TABLE_STEP_MM * np.arange(n + 1)
            ds, dt = self._integrate(self.nodes[:-1], self.nodes[1:])
            self.S = np.concatenate([[0.0], np.cumsum(ds)])          # arc length (mm) from r0
            self.T = np.concatenate([[0.0], np.cumsum(dt)])          # turns from r0

    # -- pitch profile ---------------------------------------------------------------
    def pitch(self, r):
        """radial pitch (mm) at radius r"""
        if self.poly is None:
            return np.full_like(np.asarray(r, dtype=np.float64), self.p0)
        u = (np.asarray(r, dtype=np.float64) - self.ra) / (self.rb - self.ra)
        c1, c2, c3 = self.poly
        return self.p0 * (1 + u * (c1 + u * (c2 + u * c3)))

    def _integrate(self, lo, hi):
        """(arc length, turns) between radii lo and hi (thin-spiral: ds = 2 pi r dr / pitch)"""
        lo = np.asarray(lo, dtype=np.float64)
        hi = np.asarray(hi, dtype=np.float64)
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        r = mid[..., None] + half[..., None] * _GL_X
        inv = 1.0 / self.pitch(r)
        return (2 * np.pi * (r * inv) @ _GL_W) * half, (inv @ _GL_W) * half

    # -- forward ---------------------------------------------------------------------
    def radius_of_x(self, x):
        """radius (mm) of channel bit x (counted from the start of the data zone)"""
        s = np.asarray(x, dtype=np.float64) * self.a
        if self.poly is None:
            return np.sqrt(self.r0 ** 2 + self.p0 * s / np.pi)
        j = np.clip(np.searchsorted(self.S, s, side="right") - 1, 0, len(self.nodes) - 2)
        rj = self.nodes[j]
        target = s - self.S[j]
        d = target * self.pitch(rj) / (2 * np.pi * rj)
        for _ in range(4):
            f, _t = self._integrate(rj, rj + d)
            d = d - (f - target) * self.pitch(rj + d) / (2 * np.pi * (rj + d))
        return rj + d

    def turns_of_x(self, x):
        """cumulative turns of the spiral at channel bit x (without theta0)"""
        if self.poly is None:
            d = self.p0 * np.asarray(x, dtype=np.float64) * self.a / np.pi
            return d / (self.p0 * (np.sqrt(self.r0 ** 2 + d) + self.r0))
        return self.turns_of_radius(self.radius_of_x(x))

    def turns_of_radius(self, r):
        r = np.asarray(r, dtype=np.float64)
        if self.poly is None:
            return (r - self.r0) / self.p0
        j = np.clip(((r - self.r0) / _TABLE_STEP_MM).astype(int), 0, len(self.nodes) - 2)
        return self.T[j] + self._integrate(self.nodes[j], r)[1]

    def x_of_radius(self, r):
        r = np.asarray(r, dtype=np.float64)
        if self.poly is None:
            return np.pi * (r * r - self.r0 ** 2) / (self.p0 * self.a)
        j = np.clip(((r - self.r0) / _TABLE_STEP_MM).astype(int), 0, len(self.nodes) - 2)
        return (self.S[j] + self._integrate(self.nodes[j], r)[0]) / self.a

    def x_of_turns(self, tau):
        """channel bit at `tau` cumulative turns (inverse of turns_of_x)"""
        tau = np.asarray(tau, dtype=np.float64)
        if self.poly is None:
            return np.pi * tau * (2 * self.r0 + self.p0 * tau) / self.a
        j = np.clip(np.searchsorted(self.T, tau, side="right") - 1, 0, len(self.nodes) - 2)
        rj = self.nodes[j]
        target = tau - self.T[j]
        d = target * self.pitch(rj)
        for _ in range(4):
            d = d - (self._integrate(rj, rj + d)[1] - target) * self.pitch(rj + d)
        return self.x_of_radius(rj + d)

    # -- clusters --------------------------------------------------------------------
    def radius_of_cluster(self, zone_cluster):
        """radius at the start of the RUB of data-zone cluster n (n may be fractional)"""
        return self.radius_of_x(np.asarray(zone_cluster, dtype=np.float64) * RUB_CBS)

    def cluster_of_radius(self, r):
        """data-zone cluster (fractional) whose RUB starts at radius r"""
        return self.x_of_radius(r) / RUB_CBS


def zone_offset(lba0_psn):
    """data-zone cluster number of the cluster at LBA 0"""
    off = lba0_psn - DATA_ZONE_FIRST_PSN
    if off < 0 or off % 32:
        raise ValueError("lba0_psn must be a cluster start at or after 0x100000")
    return off // 32


def from_inner_outer(inner_mm, outer_mm, sectors, coeffs=(0.0, 0.0, 0.0), lba0_psn=DATA_ZONE_FIRST_PSN, cb_nm=74.5,
                     theta0_turns=0.0):
    """Geometry dict from a DiscImageStudio-style preset.

    inner_mm        radius of LBA 0  (their `innerRadiusMm`)
    outer_mm        radius reached after `sectors` sectors  (their `outerRadiusMm`, `totalSectors`)
    coeffs          their pitchLinear, pitchQuadratic, pitchCubic
    lba0_psn        where that LBA 0 sits in the data zone (0x120000 on a BD-RE with default spares)

    The spiral between the two radii is reproduced exactly; towards the centre it is continued
    with the same profile down to the start of the data zone, which becomes `r0_mm`."""
    if not outer_mm > inner_mm > 0:
        raise ValueError("need outer radius > inner radius > 0")
    length = sectors / 32.0 * RUB_CBS * cb_nm * 1e-6                # mm of track between the two radii
    g = dict(r0_mm=inner_mm, track_pitch_um=1.0, cb_nm=cb_nm, theta0_turns=theta0_turns)
    if any(coeffs):
        g.update(pitch_poly=[float(c) for c in coeffs], poly_r_in_mm=float(inner_mm), poly_r_out_mm=float(outer_mm))
    sp = Spiral(g)
    if np.min(sp.pitch(np.linspace(inner_mm, outer_mm, 1001))) <= 0:
        raise ValueError("pitch profile is not positive between the two radii")
    # arc length is proportional to 1 / pitch scale: one evaluation fixes the scale
    unit = float(sp.x_of_radius(outer_mm)) * sp.a                    # length for a pitch of 1 um at the inner radius
    g["track_pitch_um"] = unit / length
    off = zone_offset(lba0_psn)
    if off:
        # walk the same spiral back by the track length of the clusters in front of LBA 0
        sp = Spiral(dict(g, r0_mm=inner_mm - 2.0))                   # table starting further in
        x_in = float(sp.x_of_radius(inner_mm))
        g["r0_mm"] = float(sp.radius_of_x(x_in - off * RUB_CBS))
    return g


def describe(geometry, lba0_psn=DATA_ZONE_FIRST_PSN, clusters=USER_CLUSTERS_25GB):
    """the radii that matter, for log output"""
    sp = Spiral(geometry)
    off = zone_offset(lba0_psn)
    r_a, r_b = float(sp.radius_of_cluster(off)), float(sp.radius_of_cluster(off + clusters))
    return dict(r_lba0_mm=r_a, r_end_mm=r_b, turns=float(sp.turns_of_x((off + clusters) * RUB_CBS) - sp.turns_of_x(off * RUB_CBS)),
                pitch_in_um=float(sp.pitch(r_a)) * 1e3, pitch_out_um=float(sp.pitch(r_b)) * 1e3)


# ------------------------------------------------------------------ twist ----------
def twist(model, true, r_mm):
    """How far (in turns) content that the generator placed at radius r with geometry `model`
    is rotated on a disc whose real geometry is `true` (positive = towards increasing azimuth)."""
    sm, st = Spiral(model), Spiral(true)
    x = sm.x_of_radius(np.asarray(r_mm, dtype=np.float64))
    return (st.turns_of_x(x) + st.theta0) - (sm.turns_of_x(x) + sm.theta0)


def fit_twist(inner_mm, outer_mm, sectors, radii_mm, angles_deg, coeffs=(0.0, 0.0, 0.0), lba0_psn=DATA_ZONE_FIRST_PSN,
              cb_nm=74.5, fit_linear=False):
    """Correct a geometry from the index rings of the test card.

    The card was generated with the preset (inner, outer, sectors, coeffs).  `angles_deg[i]` is how
    far the red spoke of the ring at `radii_mm[i]` is seen rotated against the red spoke of the
    first ring, positive towards the green spoke (which sits a quarter turn further).  Neighbouring
    rings must differ by less than half a turn.

    Returns (inner', outer', coeffs', residuals in degrees): the preset that puts the spokes where
    they were seen.  Two radii are fitted (three measured rings needed); with `fit_linear` also the
    linear pitch coefficient (four rings).  The innermost ring is the reference, i.e. a common
    rotation of the whole picture is not determined (that is `theta0`)."""
    radii = np.asarray(radii_mm, dtype=np.float64)
    meas = np.asarray(angles_deg, dtype=np.float64) / 360.0
    meas = meas - meas[0]
    model = from_inner_outer(inner_mm, outer_mm, sectors, coeffs, lba0_psn, cb_nm)
    x = Spiral(model).x_of_radius(radii)                    # the channel bits that carry the spokes
    npar = 3 if fit_linear else 2
    if len(radii) < npar + 1:
        raise ValueError("need at least %d rings" % (npar + 1))

    def predicted(p):
        c = (coeffs[0] + (p[2] if fit_linear else 0.0), coeffs[1], coeffs[2])
        g = from_inner_outer(inner_mm + p[0], outer_mm + p[1], sectors, c, lba0_psn, cb_nm)
        t = Spiral(g).turns_of_x(x) - Spiral(model).turns_of_x(x)
        return t - t[0]

    scale = np.array([1e-6, 1e-6, 1e-7])[:npar]              # 1 nm / 1e-7: natural step sizes
    p = np.zeros(npar)
    for _ in range(30):
        res = predicted(p) - meas
        jac = np.stack([(predicted(p + scale * np.eye(npar)[k]) - predicted(p)) / scale[k] for k in range(npar)], axis=1)
        step = np.linalg.lstsq(jac[1:], -res[1:], rcond=None)[0]
        p = p + step
        if np.all(np.abs(step) < 1e-12):
            break
    res = predicted(p) - meas
    c = (coeffs[0] + (p[2] if fit_linear else 0.0), coeffs[1], coeffs[2])
    return inner_mm + p[0], outer_mm + p[1], c, res * 360.0
