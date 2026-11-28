//! Disc geometry, grating phase fields and the image (mixture) map.

use crate::consts::*;
use serde::Deserialize;
use std::sync::{Arc, OnceLock};

/// The spiral.  `rayink/geometry.py` implements the same model (see its docstring).
#[derive(Clone, Debug, Deserialize)]
pub struct Geometry {
    /// radius (mm) of the channel bit that starts the RUB of cluster 0 of the data zone
    pub r0_mm: f64,
    /// radial pitch; with a profile: the pitch at radius `poly_r_in_mm`
    pub track_pitch_um: f64,
    /// channel bit length in nm (74.5 for 25 GB)
    pub cb_nm: f64,
    /// azimuth (in turns) of that first channel bit
    #[serde(default)]
    pub theta0_turns: f64,
    /// optional pitch profile: pitch(r) = track_pitch_um * (1 + c1 u + c2 u^2 + c3 u^3),
    /// u = (r - poly_r_in_mm) / (poly_r_out_mm - poly_r_in_mm)
    #[serde(default)]
    pub pitch_poly: Option<[f64; 3]>,
    #[serde(default)]
    pub poly_r_in_mm: f64,
    #[serde(default)]
    pub poly_r_out_mm: f64,
    #[serde(skip)]
    table: OnceLock<Arc<SpiralTable>>,
}

/// arc length and turns from r0 to the nodes r0 + j * TABLE_STEP_MM
#[derive(Debug)]
struct SpiralTable {
    s: Vec<f64>,
    t: Vec<f64>,
}

const TABLE_STEP_MM: f64 = 0.02;
const TABLE_END_MM: f64 = 60.5;
const GL_X: [f64; 8] = [
    -0.9602898564975363,
    -0.7966664774136267,
    -0.5255324099163290,
    -0.1834346424956498,
    0.1834346424956498,
    0.5255324099163290,
    0.7966664774136267,
    0.9602898564975363,
];
const GL_W: [f64; 8] = [
    0.1012285362903763,
    0.2223810344533745,
    0.3137066458778873,
    0.3626837833783620,
    0.3626837833783620,
    0.3137066458778873,
    0.2223810344533745,
    0.1012285362903763,
];

impl Geometry {
    fn profile(&self) -> Option<[f64; 3]> {
        self.pitch_poly.filter(|c| c.iter().any(|&v| v != 0.0))
    }
    /// radial pitch (mm) at radius r
    pub fn pitch_mm(&self, r: f64) -> f64 {
        let p0 = self.track_pitch_um * 1e-3;
        match self.profile() {
            None => p0,
            Some([c1, c2, c3]) => {
                let u = (r - self.poly_r_in_mm) / (self.poly_r_out_mm - self.poly_r_in_mm);
                p0 * (1.0 + u * (c1 + u * (c2 + u * c3)))
            }
        }
    }
    /// (arc length, turns) between two radii; thin spiral: ds = 2 pi r dr / pitch
    fn integrate(&self, lo: f64, hi: f64) -> (f64, f64) {
        let (mid, half) = ((lo + hi) / 2.0, (hi - lo) / 2.0);
        let (mut s, mut t) = (0.0, 0.0);
        for k in 0..8 {
            let r = mid + half * GL_X[k];
            let inv = 1.0 / self.pitch_mm(r);
            s += GL_W[k] * r * inv;
            t += GL_W[k] * inv;
        }
        (std::f64::consts::TAU * s * half, t * half)
    }
    fn table(&self) -> &SpiralTable {
        self.table.get_or_init(|| {
            let n = ((TABLE_END_MM - self.r0_mm) / TABLE_STEP_MM).ceil() as usize;
            let (mut s, mut t) = (vec![0.0; n + 1], vec![0.0; n + 1]);
            for j in 0..n {
                let (ds, dt) = self.integrate(self.node(j), self.node(j + 1));
                s[j + 1] = s[j] + ds;
                t[j + 1] = t[j] + dt;
            }
            Arc::new(SpiralTable { s, t })
        })
    }
    #[inline]
    fn node(&self, j: usize) -> f64 {
        self.r0_mm + TABLE_STEP_MM * j as f64
    }
    /// radius (mm) of channel bit x
    #[inline]
    pub fn radius_mm(&self, x: f64) -> f64 {
        if self.profile().is_none() {
            return self.r0_mm + self.track_pitch_um * 1e-3 * self.turns(x);
        }
        let tb = self.table();
        let s = x * self.cb_nm * 1e-6;
        let j = tb.s.partition_point(|&v| v <= s).clamp(1, tb.s.len() - 1) - 1;
        let rj = self.node(j);
        let target = s - tb.s[j];
        let mut d = target * self.pitch_mm(rj) / (std::f64::consts::TAU * rj);
        for _ in 0..4 {
            let f = self.integrate(rj, rj + d).0;
            d -= (f - target) * self.pitch_mm(rj + d) / (std::f64::consts::TAU * (rj + d));
        }
        rj + d
    }
    fn turns_of_radius(&self, r: f64) -> f64 {
        let tb = self.table();
        let j = (((r - self.r0_mm) / TABLE_STEP_MM).max(0.0) as usize).min(tb.t.len() - 2);
        tb.t[j] + self.integrate(self.node(j), r).1
    }
    /// cumulative turns of the spiral at channel bit x (may be fractional)
    #[inline]
    pub fn turns(&self, x: f64) -> f64 {
        if self.profile().is_some() {
            return self.turns_of_radius(self.radius_mm(x));
        }
        let p = self.track_pitch_um * 1e-3;
        let s = x * self.cb_nm * 1e-6;
        // (sqrt(r0^2 + p s / pi) - r0) / p, written to avoid cancellation
        let d = p * s / std::f64::consts::PI;
        d / (p * ((self.r0_mm * self.r0_mm + d).sqrt() + self.r0_mm))
    }
    /// radius (mm) after `tau` turns
    pub fn radius_of_turns(&self, tau: f64) -> f64 {
        if self.profile().is_none() {
            return self.r0_mm + self.track_pitch_um * 1e-3 * tau;
        }
        let tb = self.table();
        let j = tb.t.partition_point(|&v| v <= tau).clamp(1, tb.t.len() - 1) - 1;
        let rj = self.node(j);
        let target = tau - tb.t[j];
        let mut d = target * self.pitch_mm(rj);
        for _ in 0..4 {
            d -= (self.integrate(rj, rj + d).1 - target) * self.pitch_mm(rj + d);
        }
        rj + d
    }
    /// channel bit index after `tau` turns (inverse of `turns`)
    pub fn x_of_turns(&self, tau: f64) -> f64 {
        let a = self.cb_nm * 1e-6;
        if self.profile().is_none() {
            return std::f64::consts::PI * tau * (2.0 * self.r0_mm + self.track_pitch_um * 1e-3 * tau) / a;
        }
        let r = self.radius_of_turns(tau);
        let tb = self.table();
        let j = (((r - self.r0_mm) / TABLE_STEP_MM).max(0.0) as usize).min(tb.s.len() - 2);
        (tb.s[j] + self.integrate(self.node(j), r).0) / a
    }
    /// channel bit index of the first bit of frame `f` of data-zone cluster `n`
    #[inline]
    pub fn frame_x(&self, n: u64, f: usize) -> f64 {
        (n as f64) * RUB_CBS as f64 + RUN_IN_CBS as f64 + (f * FRAME_CBS) as f64
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Pattern {
    pub name: String,
    /// nominal grating period in channel bits
    pub period_cb: f64,
    /// no phase diversity along the track for this pattern (frame_jitter / block_jitter):
    /// used for the dark pattern, whose line must stay narrow and out of the visible band
    #[serde(default)]
    pub plain: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct PhaseModel {
    /// radial width (um) of the zones inside which the number of grating lines
    /// per revolution is constant (lines are exactly radial inside a zone)
    pub zone_um: f64,
    /// "aligned" (default): an integer number of lines per revolution inside every zone, i.e. the
    /// lines of neighbouring tracks coincide -- if the geometry given to the generator is exact.
    /// "free": the grating simply runs on along the spiral with exactly `period_cb` channel bits
    /// per line.  No geometry is involved; the phase step from one track to the next is whatever
    /// the real circumference makes it and grows by 2*pi*pitch/Lambda cycles per track.
    /// "track": exactly `period_cb` channel bits per line as well, but the phase restarts at
    /// azimuth 0 of every revolution.  The step between neighbouring tracks then grows only by
    /// `chirp` cycles per track (plus 2*pi*pitch/Lambda times the relative error of pitch/cb).
    #[serde(default)]
    pub mode: String,
    /// per-track pseudo-random phase offset of this amplitude in cycles
    /// (1.0 = fully random radial phase: a radial diffuser, but one that speckles)
    #[serde(default)]
    pub track_jitter: f64,
    /// extra phase step between neighbouring tracks that grows by this many cycles per track
    /// (a designed quadratic sequence on top of `mode`)
    #[serde(default)]
    pub chirp: f64,
    /// pseudo-random phase offset per frame of this amplitude in cycles (phase diversity along
    /// the track; widens the spectral line to about period/frame length)
    #[serde(default)]
    pub frame_jitter: f64,
    /// pseudo-random phase offset of this amplitude (cycles) per group of `block_group` DC blocks
    /// (one DC block = 69 channel bits = 5.1 um).  Fine-grained phase diversity along the track:
    /// the speckle of a small light source then averages out over the widened spectral line
    /// (relative width about period / (69 * block_group)).
    #[serde(default)]
    pub block_jitter: f64,
    #[serde(default)]
    pub block_group: u32,
    #[serde(default)]
    pub seed: u64,
}

#[inline]
fn hash64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^ (x >> 33)
}

#[inline]
fn unit(h: u64) -> f64 {
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// Linearised target of one frame for pattern `pat`:
/// phase(n) = phase0 + dphase * n  [cycles], n = channel bit inside the frame.
/// `x0` = index of the frame's first channel bit, counted from the start of the data zone.
pub fn frame_phase(g: &Geometry, pm: &PhaseModel, pat: &Pattern, x0: f64) -> (f64, f64) {
    let nc = (FRAME_CBS / 2) as f64;
    let xc = x0 + nc + 0.5;
    let t = g.turns(xc);
    let tau = t + g.theta0_turns;
    let (mut u, dphase) = if pm.mode == "free" {
        ((xc / pat.period_cb).fract(), 1.0 / pat.period_cb)
    } else if pm.mode == "track" {
        let start = g.x_of_turns((tau.floor() - g.theta0_turns).max(0.0));
        (((xc - start) / pat.period_cb).fract(), 1.0 / pat.period_cb)
    } else {
        let r = g.radius_mm(xc);
        let w = pm.zone_um * 1e-3;
        let z = (r / w).floor();
        let rz = (z + 0.5) * w;
        let lambda_mm = pat.period_cb * g.cb_nm * 1e-6;
        let n_lines = (std::f64::consts::TAU * rz / lambda_mm).round();
        (n_lines * tau.fract(), n_lines * g.cb_nm * 1e-6 / (std::f64::consts::TAU * r))
    };
    let track = tau.floor().max(0.0) as u64;
    if pm.track_jitter > 0.0 {
        u += pm.track_jitter * unit(hash64(track ^ pm.seed.wrapping_mul(0x9E3779B97F4A7C15)));
    }
    if pm.chirp != 0.0 {
        let n = track as f64;
        u += (0.5 * pm.chirp * n * n).fract();
    }
    if pm.frame_jitter > 0.0 && !pat.plain {
        u += pm.frame_jitter * unit(hash64((x0 as u64) ^ pm.seed.wrapping_mul(0xD6E8FEB86659FD93)));
    }
    ((u - dphase * nc).rem_euclid(1.0), dphase)
}

/// Phase offsets (cycles) of the 28 DC blocks of the frame starting at channel bit `x0`.
pub fn block_offsets(pm: &PhaseModel, pat: &Pattern, x0: f64) -> [f32; DC_PER_FRAME] {
    let mut off = [0f32; DC_PER_FRAME];
    if pm.block_jitter > 0.0 && !pat.plain {
        let group = pm.block_group.max(1) as usize;
        let key = (x0 as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ pm.seed.wrapping_mul(0xC2B2AE3D27D4EB4F);
        for (j, o) in off.iter_mut().enumerate() {
            *o = (pm.block_jitter * unit(hash64(key ^ ((j / group) as u64 + 1).wrapping_mul(0xFF51AFD7ED558CCD))))
                as f32;
        }
    }
    off
}

/// Spatial layout of a mixture map.
pub enum MapLayout {
    Polar {
        nr: usize,
        nt: usize,
    },
    Cartesian {
        w: usize,
        h: usize,
        r_fit: f64,
        mirror: bool,
        rotate_turns: f64,
    },
}

/// Mixture map: weights (u8) of every palette entry on a polar or Cartesian grid.
pub struct MixMap {
    pub layout: MapLayout,
    pub k: usize,
    pub r_in: f64,
    pub r_out: f64,
    pub data: Vec<u8>,
    /// pattern used outside the map / where all weights are zero
    pub fallback: usize,
}

impl MixMap {
    /// Choose the pattern of a frame/block centred at (r mm, azimuth turns) on track `track`.
    ///
    /// `stripe_tracks` > 0: every radial cell of that many tracks is split into
    /// contiguous sub-stripes (keeps each colour coherent across neighbouring tracks).
    ///   * `gate_cells` == 0: stripe widths are proportional to all mixture weights,
    ///     including the dark pattern (last palette entry).
    ///   * `gate_cells` > 0 (azimuthal cells per turn): the stripes share the cell among
    ///     the chromatic patterns only, and brightness is produced by switching whole
    ///     (radial cell x azimuth cell) blocks to the dark pattern.  Stripes then stay
    ///     wide for dark tones, so their radial diffraction lobe stays narrow.
    /// `stripe_tracks` == 0: low-discrepancy dither over (track, angular cell).
    pub fn choose(&self, r: f64, az: f64, track: u64, cell: u64, stripe_tracks: u64, gate_cells: u64) -> usize {
        if r < self.r_in || r >= self.r_out {
            return self.fallback;
        }
        debug_assert!(self.k <= 16);
        let mut wbuf = [0.0f64; 16];
        match self.layout {
            MapLayout::Polar { nr, nt } => {
                let ri = ((((r - self.r_in) / (self.r_out - self.r_in)) * nr as f64) as usize).min(nr - 1);
                let ti = ((az.rem_euclid(1.0)) * nt as f64) as usize % nt;
                let slice = &self.data[(ri * nt + ti) * self.k..][..self.k];
                for i in 0..self.k {
                    wbuf[i] = slice[i] as f64;
                }
            }
            MapLayout::Cartesian { w, h, r_fit, mirror, rotate_turns } => {
                if w == 0 || h == 0 || r_fit <= 0.0 {
                    return self.fallback;
                }
                let scale = (w.min(h) as f64) * 0.5 / r_fit; // pixels per mm
                let ang = std::f64::consts::TAU * (az + rotate_turns);
                let (sin_a, cos_a) = ang.sin_cos();
                let x = r * cos_a * if mirror { -1.0 } else { 1.0 };
                let y = r * sin_a;
                let px = w as f64 * 0.5 + x * scale - 0.5;
                let py = h as f64 * 0.5 + y * scale - 0.5;
                if w < 2 || h < 2 {
                    if px < -0.5 || py < -0.5 || px >= w as f64 - 0.5 || py >= h as f64 - 0.5 {
                        return self.fallback;
                    }
                    let slice = &self.data[..self.k];
                    for i in 0..self.k {
                        wbuf[i] = slice[i] as f64;
                    }
                } else {
                    if px < 0.0 || py < 0.0 || px >= (w - 1) as f64 || py >= (h - 1) as f64 {
                        return self.fallback;
                    }
                    let x0 = px.floor() as usize;
                    let y0 = py.floor() as usize;
                    let fx = px - x0 as f64;
                    let fy = py - y0 as f64;
                    let c00 = (1.0 - fx) * (1.0 - fy);
                    let c10 = fx * (1.0 - fy);
                    let c01 = (1.0 - fx) * fy;
                    let c11 = fx * fy;
                    let o00 = (y0 * w + x0) * self.k;
                    let o10 = o00 + self.k;
                    let o01 = ((y0 + 1) * w + x0) * self.k;
                    let o11 = o01 + self.k;
                    for i in 0..self.k {
                        wbuf[i] = self.data[o00 + i] as f64 * c00
                            + self.data[o10 + i] as f64 * c10
                            + self.data[o01 + i] as f64 * c01
                            + self.data[o11 + i] as f64 * c11;
                    }
                }
            }
        }
        let w = &wbuf[..self.k];
        let total: f64 = w.iter().sum();
        if total <= 0.0 {
            return self.fallback;
        }
        let mut nk = self.k;
        if stripe_tracks > 0 && gate_cells > 0 {
            let chroma: f64 = w[..self.k - 1].iter().sum();
            if chroma <= 0.0 {
                return self.k - 1;
            }
            let rcell = track / stripe_tracks;
            let acell = (az.rem_euclid(1.0) * gate_cells as f64) as u64;
            let gate = (rcell as f64 * 0.754_877_666_246_693 + acell as f64 * 0.569_840_290_998_053 + 0.5).fract();
            if gate * total >= chroma {
                return self.k - 1;
            }
            nk = self.k - 1;
        }
        let sum: f64 = w[..nk].iter().sum();
        let thr = if stripe_tracks > 0 {
            ((track % stripe_tracks) as f64 + 0.5) / stripe_tracks as f64
        } else {
            (track as f64 * 0.754_877_666_246_693 + cell as f64 * 0.569_840_290_998_053).fract()
        };
        let target = thr * sum;
        let mut acc = 0.0f64;
        for (i, &x) in w[..nk].iter().enumerate() {
            acc += x;
            if acc > target {
                return i;
            }
        }
        nk - 1
    }
}
