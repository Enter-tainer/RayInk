//! Cluster generator: target gratings -> user data.
//!
//! Per cluster (496 frames): frames 0..=430 are designed, frame 431 holds the EDC
//! "fixer" bytes and frames 432..=495 the LDC parity (both uncontrollable).
//! * parallel phase  (`design_cluster`): DC blocks 4.. of frame 0 and frames 1..=430,
//!   always starting from the canonical boundary state `LockSpec::canon`;
//! * sequential phase (`Finisher::finish`): the 4-block bridge from the channel state
//!   left by the previous cluster, the user-data solve, and the drive simulation of the
//!   uncontrolled tail that yields the state handed to the next cluster.

use crate::block::{BState, NO_M2};
use crate::consts::*;
use crate::ecc;
use crate::geom::*;
use crate::plan::{BlockTarget, FrameJob, LockParams, Planner};
use crate::pp17::{self, ChanState, ModOut, Seg, Strategy};
use crate::prof::{self, count};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};

fn d_gm() -> i32 {
    3
}
fn d_rds() -> i32 {
    12
}
fn d_keep() -> usize {
    24
}
fn d_tkeep() -> usize {
    12
}
fn d_beam() -> f32 {
    6.0
}
fn d_pen() -> f32 {
    30.0
}
fn d_phi() -> u32 {
    128
}
fn d_true() -> bool {
    true
}
fn d_cells() -> u64 {
    4096
}
fn d_psn() -> u32 {
    0x100000
}

#[derive(Clone, Debug, Deserialize)]
pub struct LockSpec {
    #[serde(default = "d_gm")]
    pub g_m: i32,
    #[serde(default)]
    pub g_s: i32,
    #[serde(default = "d_rds")]
    pub rds_max: i32,
    #[serde(default = "d_keep")]
    pub keep: usize,
    #[serde(default = "d_tkeep")]
    pub tkeep: usize,
    #[serde(default = "d_beam")]
    pub beam: f32,
    #[serde(default = "d_pen")]
    pub penalty: f32,
    #[serde(default = "d_phi")]
    pub phi_bins: u32,
    #[serde(default = "d_true")]
    pub repair: bool,
    /// in-block beam; 0 = exact (slower)
    #[serde(default)]
    pub beam_in: f32,
}

impl Default for LockSpec {
    fn default() -> Self {
        serde_json::from_str("{}").unwrap()
    }
}

impl LockSpec {
    pub fn params(&self) -> LockParams {
        LockParams {
            g_m: self.g_m,
            g_s: self.g_s,
            rds_max: self.rds_max,
            emargin: 2,
            keep: self.keep,
            beam: self.beam,
            repair: self.repair,
            penalty: self.penalty,
            sigma0: 1,
            phi_bins: self.phi_bins,
            tkeep: self.tkeep,
            beam_in: self.beam_in,
        }
    }
    /// Boundary state every cluster reaches after the bridge blocks of its first frame:
    /// DC word "10" -> 001 written from RDS s with level -1, so RDS = s - 1, mirror point = s.
    /// The RDS parity at that position is fixed (even: every RUB has an even number of channel
    /// bits and the first frame starts at RDS 0), hence s must be odd: s = -(g_m rounded up to odd).
    pub fn canon(&self) -> BState {
        let s = -(self.g_m | 1);
        BState { prev: 1, level: 1, a: 1, fl: 0, rds: (s - 1) as i16, m2: (2 * s) as i16 }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct StrategySpec {
    #[serde(default)]
    pub criterion: String,
    #[serde(default)]
    pub placeholder: u8,
    #[serde(default)]
    pub tie: u8,
}

impl Default for StrategySpec {
    fn default() -> Self {
        StrategySpec { criterion: "end".into(), placeholder: 0, tie: 0 }
    }
}

impl StrategySpec {
    pub fn strategy(&self) -> Strategy {
        let c = match self.criterion.as_str() {
            "" | "end" => 0,
            "pre" => 1,
            "peak" => 2,
            "sumsq" => 3,
            other => panic!("unknown DC criterion {}", other),
        };
        Strategy::from_code(c + 4 * self.placeholder as u32 + 8 * self.tie as u32)
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct MapSpec {
    pub path: String,
    /// "" or "polar" (default): [nr][nt][K]; "cartesian": [h][w][K] sampled directly from the image
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub nr: usize,
    #[serde(default)]
    pub nt: usize,
    #[serde(default)]
    pub w: usize,
    #[serde(default)]
    pub h: usize,
    pub r_in_mm: f64,
    pub r_out_mm: f64,
    #[serde(default)]
    pub r_fit_mm: f64,
    #[serde(default)]
    pub mirror: bool,
    #[serde(default)]
    pub rotate_turns: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Job {
    pub geometry: Geometry,
    /// PSN of the first sector of the image (0x100000 on a BD-R without spare areas)
    #[serde(default = "d_psn")]
    pub lba0_psn: u32,
    /// first cluster (relative to the image) and number of clusters to process
    #[serde(default)]
    pub first_cluster: u64,
    pub clusters: u64,
    pub palette: Vec<Pattern>,
    pub phase: PhaseModel,
    pub map: Option<MapSpec>,
    /// palette index used where the map does not cover the disc
    #[serde(default)]
    pub fallback: usize,
    #[serde(default)]
    pub lock: LockSpec,
    #[serde(default)]
    pub strategy: StrategySpec,
    /// "continuous": polarity and RDS run through run-out/run-in; "reset": every RUB starts fresh
    #[serde(default)]
    pub link: String,
    /// angular cells per revolution of the dither lattice
    #[serde(default = "d_cells")]
    pub dither_cells: u64,
    /// tracks per radial pixel cell (colours occupy contiguous sub-stripes); 0 = dither
    #[serde(default)]
    pub stripe_tracks: u64,
    /// > 0: brightness is made by switching (radial cell x this many um of arc) blocks to
    /// the dark pattern instead of narrowing the colour stripes
    #[serde(default)]
    pub gate_um: f64,
    /// DC blocks (5.14 um each) per colour cell along the track; 0 = whole frame (28 blocks = 144 um).
    /// Setting 4 gives ~20.6 um tangential resolution, aligned with the default `block_group = 4`.
    #[serde(default)]
    pub color_blocks: usize,
    pub out: String,
    /// sidecar with the channel state at the start of every cluster (default: `<out>.states`);
    /// several jobs that write into one image keep one sidecar each
    #[serde(default)]
    pub states: Option<String>,
    #[serde(default)]
    pub threads: usize,
    #[serde(default)]
    pub bis_flags: u8,
}

impl Job {
    pub fn load_map(&self) -> Option<MixMap> {
        self.map.as_ref().map(|m| {
            let mut data = Vec::new();
            std::fs::File::open(&m.path).expect("map file").read_to_end(&mut data).unwrap();
            let (layout, expected) = if m.kind == "cartesian" {
                let r_fit = if m.r_fit_mm > 0.0 { m.r_fit_mm } else { m.r_out_mm };
                (
                    MapLayout::Cartesian {
                        w: m.w,
                        h: m.h,
                        r_fit,
                        mirror: m.mirror,
                        rotate_turns: m.rotate_turns,
                    },
                    m.w * m.h * self.palette.len(),
                )
            } else {
                (MapLayout::Polar { nr: m.nr, nt: m.nt }, m.nr * m.nt * self.palette.len())
            };
            assert_eq!(data.len(), expected, "map size mismatch");
            MixMap {
                layout,
                k: self.palette.len(),
                r_in: m.r_in_mm,
                r_out: m.r_out_mm,
                data,
                fallback: self.fallback,
            }
        })
    }
    pub fn states_path(&self) -> String {
        self.states.clone().unwrap_or_else(|| format!("{}.states", self.out))
    }
    /// index of the cluster inside the data zone
    pub fn zone_cluster(&self, idx: u64) -> u64 {
        ((self.lba0_psn - 0x100000) / 32) as u64 + idx
    }
    pub fn psn(&self, idx: u64) -> u32 {
        self.lba0_psn + 32 * idx as u32
    }
    pub fn continuous(&self) -> bool {
        self.link != "reset"
    }
    /// Number of DC blocks per colour cell along the track (1..=DC_PER_FRAME).
    #[inline]
    pub fn color_step(&self) -> usize {
        if self.color_blocks == 0 || self.color_blocks >= DC_PER_FRAME {
            DC_PER_FRAME
        } else {
            self.color_blocks
        }
    }
    #[inline]
    fn choose_at_rt(&self, map: Option<&MixMap>, r_raw: f64, turns_raw: f64) -> usize {
        match map {
            None => self.fallback,
            Some(m) => {
                let g = &self.geometry;
                let t = turns_raw + g.theta0_turns;
                let track = turns_raw.floor() as u64;
                // with colour stripes every radial pixel cell uses ONE mixture: look the map up
                // at the centre radius of the cell, not at the frame's own radius
                let r = if self.stripe_tracks > 0 {
                    g.radius_of_turns(((track / self.stripe_tracks) as f64 + 0.5) * self.stripe_tracks as f64)
                } else {
                    r_raw
                };
                let cell = (t.fract() * self.dither_cells as f64) as u64;
                // brightness gate: azimuthal cells of about `gate_um` at this radius
                let gate_cells = if self.gate_um > 0.0 {
                    (std::f64::consts::TAU * r * 1000.0 / self.gate_um).round().max(1.0) as u64
                } else {
                    0
                };
                m.choose(r, t, track, cell, self.stripe_tracks, gate_cells)
            }
        }
    }
    fn choose_at(&self, map: Option<&MixMap>, xc: f64) -> usize {
        match map {
            None => self.fallback,
            Some(_) => {
                let g = &self.geometry;
                let turns_raw = g.turns(xc);
                let r_raw = g.radius_mm(xc);
                self.choose_at_rt(map, r_raw, turns_raw)
            }
        }
    }
    /// pattern index and linear phase model of frame `f` of cluster `idx`
    pub fn frame_target(&self, map: Option<&MixMap>, idx: u64, f: usize) -> (usize, f64, f64, [f32; DC_PER_FRAME]) {
        let g = &self.geometry;
        let x0 = g.frame_x(self.zone_cluster(idx), f);
        let xc = x0 + (FRAME_CBS / 2) as f64;
        let pat = self.choose_at(map, xc);
        let (p0, dp) = frame_phase(g, &self.phase, &self.palette[pat], x0);
        (pat, p0, dp, block_offsets(&self.phase, &self.palette[pat], x0))
    }
    /// Per-DC-block targets of frame `f` of cluster `idx`:
    /// `(pat[28], phase_b[28], dphase[28])`.
    /// When `color_blocks == 0` (or `>= DC_PER_FRAME`), all 28 blocks share the frame-centre pattern.
    pub fn frame_block_targets(
        &self,
        map: Option<&MixMap>,
        idx: u64,
        f: usize,
    ) -> ([usize; DC_PER_FRAME], [f64; DC_PER_FRAME], [f64; DC_PER_FRAME]) {
        let step = self.color_step();
        if step >= DC_PER_FRAME {
            let (pat, p0, dp, boff) = self.frame_target(map, idx, f);
            let mut phb = [0.0; DC_PER_FRAME];
            for j in 0..DC_PER_FRAME {
                phb[j] = p0 + dp * (j * BLOCK_CBS) as f64 + boff[j] as f64;
            }
            return ([pat; DC_PER_FRAME], phb, [dp; DC_PER_FRAME]);
        }
        let g = &self.geometry;
        let x0 = g.frame_x(self.zone_cluster(idx), f);
        let turns_f0 = g.turns(x0);
        let r_f0 = g.radius_mm(x0);
        let dturns = (g.cb_nm * 1e-6) / (std::f64::consts::TAU * r_f0);
        let mut pats = [0usize; DC_PER_FRAME];
        let mut phb = [0.0; DC_PER_FRAME];
        let mut dphs = [0.0; DC_PER_FRAME];
        let mut cached: Option<(usize, f64, f64, [f32; DC_PER_FRAME])> = None;
        let mut j0 = 0usize;
        while j0 < DC_PER_FRAME {
            let j1 = (j0 + step).min(DC_PER_FRAME);
            let dx = ((j0 + j1) * BLOCK_CBS) as f64 * 0.5;
            let pat = self.choose_at_rt(map, r_f0, turns_f0 + dx * dturns);
            let (p0, dp, boff) = match cached {
                Some((cp, cp0, cdp, cboff)) if cp == pat => (cp0, cdp, cboff),
                _ => {
                    let (p0, dp) = frame_phase(g, &self.phase, &self.palette[pat], x0);
                    let boff = block_offsets(&self.phase, &self.palette[pat], x0);
                    cached = Some((pat, p0, dp, boff));
                    (p0, dp, boff)
                }
            };
            for j in j0..j1 {
                pats[j] = pat;
                dphs[j] = dp;
                phb[j] = p0 + dp * (j * BLOCK_CBS) as f64 + boff[j] as f64;
            }
            j0 = j1;
        }
        (pats, phb, dphs)
    }
}

/// result of the parallel design phase for one cluster
pub struct ClusterDesign {
    pub idx: u64,
    /// planned modulator bits of frames 0..=430 (frame 0: only DC blocks BRIDGE_BLOCKS.. are filled)
    pub frames: Vec<[u8; FRAME_IN_BITS]>,
    /// boundary state at the end of frame 429 (start of frame 430)
    pub st429: BState,
    pub bis: Vec<[u8; 3]>,
    pub job0: FrameJob,
    pub score: f64,
    pub nonrobust: u32,
}

thread_local! {
    static TL_PLANNER: RefCell<Option<Planner>> = RefCell::new(None);
}

pub const LAST_DESIGN: usize = ecc::DESIGN_FRAMES - 1; // 430
/// leading DC blocks of frame 0 that are designed sequentially, starting from the
/// channel state left by the previous cluster's parity frames and linking area
pub const BRIDGE_BLOCKS: usize = 4;
/// stream bits covered by the bridge blocks
pub const BRIDGE_BITS: usize = 26 + 46 * (BRIDGE_BLOCKS - 1);

pub fn design_cluster(job: &Job, map: Option<&MixMap>, idx: u64) -> ClusterDesign {
    let _t = prof::timer(&prof::T_DESIGN);
    count(&prof::N_DESIGN);
    let bis = ecc::bis_cluster(job.psn(idx), job.bis_flags);
    let mut jobs = Vec::with_capacity(ecc::DESIGN_FRAMES);
    {
        let _tt = prof::timer(&prof::T_TARGET);
        let step = job.color_step();
        for f in 0..ecc::DESIGN_FRAMES {
            if step >= DC_PER_FRAME {
                let (_pat, p0, dp, boff) = job.frame_target(map, idx, f);
                jobs.push(FrameJob::uniform(f, bis[f], p0, dp, boff));
            } else {
                let (_pats, phb, dphs) = job.frame_block_targets(map, idx, f);
                let mut blocks = [BlockTarget { phase_b: 0.0, dphase: 0.0, dbin: 0, dq: 0.0 }; DC_PER_FRAME];
                let mut last_dp = f64::NAN;
                let mut last_bin = (0i32, 0.0f64);
                for j in 0..DC_PER_FRAME {
                    let dp = dphs[j];
                    if dp != last_dp {
                        last_bin = crate::plan::phase_bin(dp);
                        last_dp = dp;
                    }
                    blocks[j] = BlockTarget { phase_b: phb[j], dphase: dp, dbin: last_bin.0, dq: last_bin.1 };
                }
                jobs.push(FrameJob { frame_no: f, bis: bis[f], blocks });
            }
        }
    }
    let out = TL_PLANNER.with(|pl| {
        let mut pl = pl.borrow_mut();
        if pl.is_none() {
            let mut p = Planner::new(job.lock.params());
            p.shared = true;
            *pl = Some(p);
        }
        pl.as_mut().unwrap().plan_range(
            &jobs,
            job.lock.canon(),
            None,
            0,
            false,
            BRIDGE_BLOCKS,
            jobs.len() * DC_PER_FRAME,
        )
    });
    let out = out.expect("cluster design infeasible");
    ClusterDesign {
        idx,
        st429: out.frame_ends[LAST_DESIGN - 1],
        frames: out.frames,
        bis,
        job0: jobs[0],
        score: out.score as f64,
        nonrobust: out.nonrobust,
    }
}

#[derive(Default, Debug, Clone, Serialize)]
pub struct GenStats {
    pub clusters: u64,
    pub score: f64,
    pub frames_designed: u64,
    pub nonrobust_decisions: u64,
    pub bridge_fallbacks: u64,
    pub bridge_failures: u64,
    pub tail_mismatch: u64,
    pub seconds: f64,
}

pub struct Finisher {
    planner: Planner,
    strat: Strategy,
    link: Vec<u8>,
    pub state: ChanState,
    pub stats: GenStats,
}

impl Finisher {
    pub fn new(job: &Job) -> Finisher {
        let mut planner = Planner::new(job.lock.params());
        let mut wide = job.lock.params();
        wide.rds_max = 40;
        wide.keep = 48;
        wide.beam = 30.0;
        wide.beam_in = 0.0;
        planner.wide = Some(wide);
        Finisher {
            planner,
            strat: job.strategy.strategy(),
            link: pp17::linking(),
            state: pp17::initial_state(),
            stats: GenStats::default(),
        }
    }

    /// Returns the 65536 user bytes of the cluster and advances the channel state.
    pub fn finish(&mut self, job: &Job, d: &ClusterDesign) -> Vec<u8> {
        let _tf = prof::timer(&prof::T_FINISH);
        count(&prof::N_FINISH);
        if !job.continuous() {
            self.state = pp17::initial_state();
        }
        let canon = job.lock.canon();
        let start = BState {
            prev: self.state.prev,
            level: self.state.level,
            a: 0,
            fl: 0,
            rds: self.state.rds as i16,
            m2: NO_M2,
        };
        // ---- bridge frame 0: from the actual channel state to the canonical state ----
        // only the first BRIDGE_BLOCKS DC blocks of frame 0 are designed here (wide limits,
        // every incoming RDS / polarity); the rest of the cluster was designed in parallel
        // starting from the canonical state
        let mut bridge = None;
        {
            let _tb = prof::timer(&prof::T_BRIDGE);
            for (k, &free_sign) in [false, true].iter().enumerate() {
                bridge = self.planner.plan_range(&[d.job0], start, Some(canon), usize::MAX, free_sign, 0, BRIDGE_BLOCKS);
                if bridge.is_some() {
                    if k > 0 {
                        self.stats.bridge_fallbacks += 1;
                    }
                    break;
                }
            }
        }
        let bridged = bridge.is_some();
        let mut frame0 = d.frames[0];
        match bridge {
            Some(b) => {
                self.stats.score += b.score as f64;
                self.stats.nonrobust_decisions += b.nonrobust as u64;
                frame0[..BRIDGE_BITS].copy_from_slice(&b.frames[0][..BRIDGE_BITS]);
            }
            None => {
                // last resort: leave the bridge blocks undesigned (zero data); the full drive
                // simulation below still gives the true hand-over state, but this cluster may
                // come out with inverted polarity.
                self.stats.bridge_failures += 1;
                eprintln!("bridge failure: cluster {} incoming state {:?}", d.idx, self.state);
            }
        }
        // ---- wanted LDC bytes of frames 0..=430 ----
        let mut ldc = vec![0u8; FRAMES * LDC_COLS];
        {
            let _tl = prof::timer(&prof::T_LDC);
            for f in 0..ecc::DESIGN_FRAMES {
                let bits = if f == 0 { &frame0 } else { &d.frames[f] };
                let row = pp17::frame_row(bits);
                for v in 0..LDC_COLS {
                    ldc[f * LDC_COLS + v] = row[ldc_byte_pos(v)];
                }
            }
        }
        let psn = job.psn(d.idx);
        let user = {
            let _tu = prof::timer(&prof::T_USER);
            ecc::solve_user(&ldc, psn)
        };
        // ---- what the drive really writes after the designed part ----
        let rows = {
            let _te = prof::timer(&prof::T_ECC);
            ecc::ecc_cluster(&user, psn, job.bis_flags)
        };
        debug_assert!((0..ecc::DESIGN_FRAMES * LDC_COLS)
            .all(|i| rows[(i / LDC_COLS) * FRAME_BYTES + ldc_byte_pos(i % LDC_COLS)] == ldc[i]));
        let mut segs: Vec<Seg> = (LAST_DESIGN..FRAMES)
            .map(|f| Seg::Frame { bits: pp17::frame_bits(&rows[f * FRAME_BYTES..(f + 1) * FRAME_BYTES]), no: f })
            .collect();
        segs.push(Seg::Raw(self.link.clone()));
        let mut st = ChanState { level: d.st429.level, rds: d.st429.rds as i32, prev: d.st429.prev, term: false };
        let mut out = ModOut::new();
        let n = segs.len();
        {
            let _tm = prof::timer(&prof::T_MOD);
            pp17::modulate(&mut segs, n, &mut st, &self.strat, None, &mut out);
        }
        // the first 27 decisions of frame 430 must be the planned ones
        let planned = &d.frames[LAST_DESIGN];
        let tail_bad = (0..DC_PER_FRAME - 1).any(|j| out.dc[0][j] != planned[dc_pos(j)]);
        if tail_bad {
            self.stats.tail_mismatch += 1;
        }
        if tail_bad || !bridged {
            // the plan was not followed: get the true hand-over state from a full simulation
            let mut segs: Vec<Seg> = (0..FRAMES)
                .map(|f| Seg::Frame { bits: pp17::frame_bits(&rows[f * FRAME_BYTES..(f + 1) * FRAME_BYTES]), no: f })
                .collect();
            segs.push(Seg::Raw(self.link.clone()));
            st = self.state;
            let mut out = ModOut::new();
            let n = segs.len();
            let _tm = prof::timer(&prof::T_MOD);
            pp17::modulate(&mut segs, n, &mut st, &self.strat, None, &mut out);
        }
        self.state = st;
        self.stats.clusters += 1;
        self.stats.score += d.score;
        self.stats.frames_designed += ecc::DESIGN_FRAMES as u64;
        self.stats.nonrobust_decisions += d.nonrobust as u64;
        user
    }
}

/// Run a generation job. Writes the image (64 KiB per cluster) and `<out>.states`
/// (per cluster: level, rds, prev, term as 4 x i32 LE = state at the start of frame 0).
pub fn generate(job: &Job, progress: bool) -> GenStats {
    prof::init();
    let t0 = std::time::Instant::now();
    let map = job.load_map();
    // 256 clusters per hand-over batch: larger batches amortise the pool's chunk barrier
    // (measured 95 % vs 90 % core utilisation at 64), small enough that the finisher starts
    // after ~2 s and the batch's `frames` (256 x 547 KiB) stay bounded.
    let chunk = 256usize.max(rayon::current_num_threads() * 2) as u64;
    let (tx, rx) = std::sync::mpsc::sync_channel::<(u64, Vec<ClusterDesign>)>(2);
    let stats = std::thread::scope(|sc| {
        // sequential finisher: bridge frames, EDC/parity, hand-over state between clusters
        let h = sc.spawn(move || {
            let mut img = OpenOptions::new().create(true).write(true).open(&job.out).expect("open output");
            let mut states = std::fs::File::create(job.states_path()).expect("open states");
            let mut fin = Finisher::new(job);
            let mut done = 0u64;
            for (first, designs) in rx {
                let mut buf = Vec::with_capacity(designs.len() * CLUSTER_USER);
                let mut sbuf = Vec::with_capacity(designs.len() * 16);
                for d in &designs {
                    let s = if job.continuous() { fin.state } else { pp17::initial_state() };
                    for v in [s.level as i32, s.rds, s.prev as i32, s.term as i32] {
                        sbuf.extend_from_slice(&v.to_le_bytes());
                    }
                    buf.extend_from_slice(&fin.finish(job, d));
                }
                img.seek(SeekFrom::Start(first * CLUSTER_USER as u64)).unwrap();
                img.write_all(&buf).unwrap();
                states.write_all(&sbuf).unwrap();
                done += designs.len() as u64;
                if progress {
                    let el = t0.elapsed().as_secs_f64();
                    eprintln!(
                        "  {}/{} clusters  ({:.1} s, {:.1} clusters/s)",
                        done,
                        job.clusters,
                        el,
                        done as f64 / el
                    );
                }
            }
            fin.stats.seconds = t0.elapsed().as_secs_f64();
            fin.stats
        });
        let mut done = 0u64;
        while done < job.clusters {
            let n = chunk.min(job.clusters - done);
            let first = job.first_cluster + done;
            let designs: Vec<ClusterDesign> =
                (first..first + n).into_par_iter().map(|idx| design_cluster(job, map.as_ref(), idx)).collect();
            tx.send((first, designs)).unwrap();
            done += n;
        }
        drop(tx);
        h.join().unwrap()
    });
    prof::dump();
    stats
}
