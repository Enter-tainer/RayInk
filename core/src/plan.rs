//! Dynamic programme over DC blocks for a span of frames, with memoised
//! single-colour block transfer functions.

use crate::block::*;
use crate::consts::*;
use crate::prof::{self, count};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::{Arc, OnceLock, RwLock};

#[derive(Clone, Debug)]
pub struct LockParams {
    pub g_m: i32,
    pub g_s: i32,
    pub rds_max: i32,
    pub emargin: i32,
    /// max boundary states kept per DC block
    pub keep: usize,
    /// boundary states worse than best - beam are dropped
    pub beam: f32,
    /// try to repair transitions that are not robust under peak / sum-of-squares drives
    pub repair: bool,
    /// score penalty for a transition that stays non-robust
    pub penalty: f32,
    pub sigma0: i32,
    /// phase bins per cycle used for memoisation
    pub phi_bins: u32,
    /// max transitions stored per memoised (block, start state)
    pub tkeep: usize,
    /// in-block beam (score units; 0 = exact block trellis)
    pub beam_in: f32,
    /// opt-in split-layer suffix memo for fixed-BIS blocks (7, 14, 21)
    pub bis_suffix: bool,
}

impl Default for LockParams {
    fn default() -> Self {
        LockParams {
            g_m: 3,
            g_s: 0,
            rds_max: 12,
            emargin: 2,
            keep: 24,
            beam: 6.0,
            repair: true,
            penalty: 30.0,
            sigma0: 1,
            phi_bins: 128,
            tkeep: 12,
            beam_in: 0.0,
            bis_suffix: false,
        }
    }
}

/// Target of one DC block inside a frame.
#[derive(Clone, Copy, Debug)]
pub struct BlockTarget {
    /// phase (cycles) of the grating at the centre of the block's first channel bit
    pub phase_b: f64,
    /// phase advance per channel bit (cycles)
    pub dphase: f64,
    /// quantised phase advance per channel bit (memoisation) and its reconstruction
    pub dbin: i32,
    pub dq: f64,
}

/// Target of one frame: per-DC-block grating phase and frequency.
#[derive(Clone, Copy, Debug)]
pub struct FrameJob {
    pub frame_no: usize,
    pub bis: [u8; 3],
    pub blocks: [BlockTarget; DC_PER_FRAME],
}

impl FrameJob {
    /// Uniform frame target: one pattern across all 28 DC blocks (with optional per-block phase offsets).
    pub fn uniform(frame_no: usize, bis: [u8; 3], phase0: f64, dphase: f64, boff: [f32; DC_PER_FRAME]) -> FrameJob {
        let (dbin, dq) = phase_bin(dphase);
        let mut blocks = [BlockTarget { phase_b: 0.0, dphase, dbin, dq }; DC_PER_FRAME];
        for j in 0..DC_PER_FRAME {
            let cb0 = block_range(j).2;
            blocks[j].phase_b = phase0 + dphase * cb0 as f64 + boff[j] as f64;
        }
        FrameJob { frame_no, bis, blocks }
    }
}

#[derive(Clone, Copy)]
struct Trans {
    end: BState,
    score: f32,
    bits: u64,
    fail: u8,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct MemoKey {
    dbin: i32,
    phi: u16,
    kind: u8,
    sig: i8,
    start: u32,
}

impl Hash for MemoKey {
    // only affects bucket choice: equality stays field-wise, so this is exact
    fn hash<H: Hasher>(&self, h: &mut H) {
        h.write_u32(self.start);
        h.write_u32(self.dbin as u32);
        h.write_u32((self.phi as u32) | ((self.kind as u32) << 16) | ((self.sig as u8 as u32) << 24));
    }
}

/// multiply-xor hasher for the memo keys (SipHash was a measurable share of a lookup)
#[derive(Default)]
struct FastHasher(u64);

impl FastHasher {
    #[inline]
    fn mix(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut x = self.0;
        x ^= x >> 33;
        x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        x ^= x >> 33;
        x
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.mix(b as u64);
        }
    }
    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.mix(v as u64);
    }
    #[inline]
    fn write_u16(&mut self, v: u16) {
        self.mix(v as u64);
    }
    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.mix(v as u64);
    }
    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.mix(v);
    }
    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.mix(v as u64);
    }
}

#[derive(Clone, Copy)]
struct Node {
    st: BState,
    score: f32,
    from: u32,
    bits: u64,
    fail: u8,
}

pub struct PlanOut {
    /// modulator input bits of every frame (DC bits included, as planned)
    pub frames: Vec<[u8; FRAME_IN_BITS]>,
    pub score: f32,
    pub end: BState,
    /// boundary state after the last DC word of every frame
    pub frame_ends: Vec<BState>,
    /// number of DC decisions that are not robust under every drive variant
    pub nonrobust: u32,
    pub fail_or: u8,
}

const SHARDS: usize = 256;
type MemoMap = HashMap<MemoKey, Arc<[Trans]>, BuildHasherDefault<FastHasher>>;
type Shard = RwLock<MemoMap>;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SufKey {
    dbin: i32,
    phi: u16,
    sk: u8,
    sig: i8,
    lp_sig: u64,
}

type BisSufMap = HashMap<SufKey, Arc<BisSuffixTable>, BuildHasherDefault<FastHasher>>;
type BisSufShard = RwLock<BisSufMap>;

/// Process-wide memo of block transfer functions, shared by all planner threads.
/// (All planners of one run use the same lock parameters.)
fn shared_memo() -> &'static Vec<Shard> {
    static M: OnceLock<Vec<Shard>> = OnceLock::new();
    M.get_or_init(|| (0..SHARDS).map(|_| RwLock::new(MemoMap::default())).collect())
}

fn shared_bis_suffix() -> &'static Vec<BisSufShard> {
    static S: OnceLock<Vec<BisSufShard>> = OnceLock::new();
    S.get_or_init(|| (0..SHARDS).map(|_| RwLock::new(BisSufMap::default())).collect())
}

#[inline]
fn hash_lp_sig(lp: &LockParams) -> u64 {
    let mut h = FastHasher::default();
    h.write_u32(lp.g_m as u32);
    h.write_u32(lp.g_s as u32);
    h.write_u32(lp.rds_max as u32);
    h.write_u32(lp.emargin as u32);
    h.write_u32(lp.beam.to_bits());
    h.write_u32(lp.penalty.to_bits());
    h.write_u32(lp.phi_bins);
    h.write_u32(lp.sigma0 as u32);
    h.finish()
}

/// Shard by the block identity only, so that every start state of one block uses
/// the same lock (one read guard per block instead of one per boundary state).
#[inline]
fn shard_of_block(dbin: i32, phi: u16, kind: u8, sig: i8) -> usize {
    let mut x = (dbin as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= ((phi as u64) << 32) | ((kind as u64) << 8) | (sig as u8 as u64);
    x = (x ^ (x >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((x ^ (x >> 32)) as usize) & (SHARDS - 1)
}

pub fn shared_memo_len() -> usize {
    shared_memo().iter().map(|s| s.read().unwrap().len()).sum()
}

pub struct Planner {
    pub lp: LockParams,
    /// use the process-wide memo instead of a private one
    pub shared: bool,
    /// parameters used for the first `direct_first` blocks of a plan (bridge after garbage)
    pub wide: Option<LockParams>,
    solver: BlockSolver,
    memo: MemoMap,
    bis_suf_memo: BisSufMap,
    merge: MergeTable,
    /// kept boundary nodes of the current plan, one flat arena (a Vec per block made
    /// ~12 000 allocations and tens of MB of slack capacity per cluster)
    arena: Vec<Node>,
    layer_at: Vec<u32>,
    cand: Vec<Node>,
    next: Vec<Node>,
    mids_buf: Vec<MidPrefix>,
    suf_cand_buf: Vec<(BState, f32, u16, u16)>,
    pathbuf: PathInfo,
    pub memo_hits: u64,
    pub memo_miss: u64,
    pub direct: u64,
}

/// Small open-addressing map from packed boundary state to an index in the next layer.
/// (std HashMap with SipHash was ~13 % of the run: ~1.2 M lookups per cluster.)
/// Sized well above the largest boundary set seen (a few hundred); the table
/// lives in L1 at this size.
const MERGE_SLOTS: usize = 1024;

struct MergeTable {
    /// (generation << 32) | packed state
    entries: Box<[u64; MERGE_SLOTS]>,
    vals: Box<[u32; MERGE_SLOTS]>,
    cur: u32,
}

impl MergeTable {
    fn new() -> MergeTable {
        MergeTable { entries: Box::new([0u64; MERGE_SLOTS]), vals: Box::new([0u32; MERGE_SLOTS]), cur: 0 }
    }

    #[inline]
    fn begin(&mut self) {
        self.cur = self.cur.wrapping_add(1);
        if self.cur == 0 {
            self.entries.fill(0);
            self.cur = 1;
        }
    }

    /// Returns (index in `next`, is_new).  A new key is assigned `next_len`.
    #[inline]
    fn slot(&mut self, key: u32, next_len: usize) -> (usize, bool) {
        let mut i = (key.wrapping_mul(0x9E37_79B1) >> 20) as usize & (MERGE_SLOTS - 1);
        let tag = (self.cur as u64) << 32;
        let mut probes = 0usize;
        loop {
            let e = self.entries[i];
            if (e >> 32) as u32 != self.cur {
                self.entries[i] = tag | key as u64;
                self.vals[i] = next_len as u32;
                return (next_len, true);
            }
            if e as u32 == key {
                return (self.vals[i] as usize, false);
            }
            i = (i + 1) & (MERGE_SLOTS - 1);
            probes += 1;
            debug_assert!(probes < MERGE_SLOTS, "merge table overflow (boundary set too wide)");
        }
    }
}

#[inline]
fn fill_cbuf(cbuf: &mut [f32; BLOCK_CBS], p0: f64, dp: f64) {
    let two_pi = std::f64::consts::TAU;
    let (mut s, mut c) = (two_pi * p0).sin_cos();
    let (sd, cd) = (two_pi * dp).sin_cos();
    for x in cbuf.iter_mut() {
        *x = c as f32;
        let nc = c * cd - s * sd;
        s = s * cd + c * sd;
        c = nc;
    }
}

const DELTA_BIN: f64 = 5e-4;

/// (dbin, dq) pair used as the memo key / reconstructed phase advance of a frame.
pub fn phase_bin(dphase: f64) -> (i32, f64) {
    let dbin = (dphase.ln() / DELTA_BIN).round() as i32;
    (dbin, (dbin as f64 * DELTA_BIN).exp())
}

/// stream bit range [b0, b1) of block j and its first channel bit inside the frame
#[inline]
fn block_range(j: usize) -> (usize, usize, usize) {
    if j == 0 {
        (0, 26, 0)
    } else {
        let b0 = 26 + 46 * (j - 1);
        (b0, b0 + 46, SYNC_CBS + b0 * 3 / 2)
    }
}

impl Planner {
    pub fn new(lp: LockParams) -> Planner {
        Planner {
            lp,
            shared: false,
            wide: None,
            solver: BlockSolver::new(),
            memo: MemoMap::default(),
            bis_suf_memo: BisSufMap::default(),
            merge: MergeTable::new(),
            arena: Vec::with_capacity(1 << 15),
            layer_at: Vec::with_capacity(1 << 13),
            cand: Vec::with_capacity(4096),
            next: Vec::with_capacity(512),
            mids_buf: Vec::with_capacity(MAX_MID_PREF),
            suf_cand_buf: Vec::with_capacity(256),
            pathbuf: PathInfo::new(),
            memo_hits: 0,
            memo_miss: 0,
            direct: 0,
        }
    }

    fn get_or_build_bis_suffix(&mut self, lp: &LockParams, key: SufKey, dq: f64) -> Arc<BisSuffixTable> {
        if let Some(t) = self.bis_suf_memo.get(&key) {
            return Arc::clone(t);
        }
        if self.shared {
            let sh_idx = shard_of_block(key.dbin, key.phi, 20 + key.sk, key.sig);
            let sh = &shared_bis_suffix()[sh_idx];
            if let Some(t) = sh.read().unwrap().get(&key) {
                let t = Arc::clone(t);
                if self.bis_suf_memo.len() < 16_384 {
                    self.bis_suf_memo.insert(key, Arc::clone(&t));
                }
                return t;
            }
            let mut c = [0f32; BLOCK_CBS];
            fill_cbuf(&mut c, key.phi as f64 / lp.phi_bins as f64, dq);
            let t = Arc::new(self.solver.build_suffix_table_for_phi(
                lp.g_m,
                lp.g_s,
                lp.rds_max.min(12),
                lp.emargin,
                lp.beam + lp.penalty + 4.0,
                lp.sigma0,
                key.sk as usize,
                &c,
            ));
            sh.write().unwrap().insert(key, Arc::clone(&t));
            if self.bis_suf_memo.len() < 16_384 {
                self.bis_suf_memo.insert(key, Arc::clone(&t));
            }
            t
        } else {
            let mut c = [0f32; BLOCK_CBS];
            fill_cbuf(&mut c, key.phi as f64 / lp.phi_bins as f64, dq);
            let t = Arc::new(self.solver.build_suffix_table_for_phi(
                lp.g_m,
                lp.g_s,
                lp.rds_max.min(12),
                lp.emargin,
                lp.beam + lp.penalty + 4.0,
                lp.sigma0,
                key.sk as usize,
                &c,
            ));
            if self.bis_suf_memo.len() < 16_384 {
                self.bis_suf_memo.insert(key, Arc::clone(&t));
            }
            t
        }
    }

    pub fn memo_len(&self) -> usize {
        self.memo.len()
    }

    /// Solve one block from a single start state, verify every transition
    /// against all drive variants and repair when possible.
    fn transfer(
        &mut self,
        lp: &LockParams,
        c: &[f32],
        sync: Option<[u8; SYNC_CBS]>,
        fixed: &[u8],
        sig: i32,
        start: BState,
        end_req: Option<BState>,
        end_level: Option<i32>,
    ) -> Vec<Trans> {
        let _tt = prof::timer(&prof::T_TRANSFER);
        count(&prof::N_TRANSFER);
        let lp = lp.clone();
        let m2_in = if start.m2 == NO_M2 { None } else { Some(start.m2 as i32) };
        let spec = BlockSpec {
            c,
            sync,
            fixed,
            sig,
            gm: lp.g_m,
            gs: lp.g_s,
            rds_max: lp.rds_max,
            cap: None,
            m2_in,
            emargin: lp.emargin,
            end_req,
            end_level,
            beam: lp.beam_in,
        };
        {
            let _tsc = prof::timer(&prof::T_SCALL_XFER);
            count(&prof::N_SCALL_XFER);
            self.solver.solve(&spec, &[(start, 0.0)]);
        }
        self.solver.ends.sort_unstable_by(|x, y| y.score.total_cmp(&x.score));
        let mut out: Vec<Trans> = Vec::with_capacity(self.solver.ends.len());
        let best = self.solver.ends.first().map_or(f32::NEG_INFINITY, |e| e.score);
        let mut b_clean = f32::NEG_INFINITY;
        let mut todo: Vec<(BState, usize)> = Vec::new();
        for (k, e) in self.solver.ends.iter().enumerate() {
            if e.score < best - 2.0 * lp.beam || e.score < b_clean - lp.beam {
                break;
            }
            let _tp = prof::timer(&prof::T_PATH);
            count(&prof::N_PATH);
            self.solver.path_into(k, &mut self.pathbuf);
            let p = &self.pathbuf;
            let fail = match m2_in {
                Some(m2) => fail_mask(m2, &p),
                None => 0,
            };
            if fail == 0 {
                b_clean = b_clean.max(e.score);
            } else if lp.repair {
                todo.push((e.st, out.len()));
            }
            out.push(Trans { end: e.st, score: e.score, bits: p.bits, fail });
        }
        // repair: forbid RDS beyond the incoming mirror point (sufficient for every criterion)
        if let Some(m2) = m2_in {
            for (st, oi) in todo {
                if out[oi].score < b_clean - lp.beam {
                    continue;
                }
                let side = if m2 > 0 { 1 } else { -1 };
                for extra in [1, 0] {
                    let spec = BlockSpec {
                        c,
                        sync,
                        fixed,
                        sig,
                        gm: lp.g_m,
                        gs: lp.g_s,
                        rds_max: lp.rds_max,
                        cap: Some((side, m2.abs() / 2 + extra)),
                        m2_in,
                        emargin: lp.emargin,
                        end_req: Some(st),
                        end_level,
                        beam: 0.0,
                    };
                    self.solver.solve(&spec, &[(start, 0.0)]);
                    if self.solver.ends.is_empty() {
                        continue;
                    }
                    let p = self.solver.path(0);
                    let fail = fail_mask(m2, &p);
                    if fail == 0 {
                        let sc = self.solver.ends[0].score;
                        b_clean = b_clean.max(sc);
                        out[oi] = Trans { end: st, score: sc, bits: p.bits, fail: 0 };
                        break;
                    }
                }
            }
        }
        for t in out.iter_mut() {
            if t.fail != 0 {
                t.score -= lp.penalty;
            }
        }
        let best = out.iter().fold(f32::NEG_INFINITY, |b, t| b.max(t.score));
        out.retain(|t| t.score >= best - lp.beam);
        if out.len() > lp.tkeep {
            out.sort_unstable_by(|x, y| y.score.partial_cmp(&x.score).unwrap());
            out.truncate(lp.tkeep);
        }
        out.shrink_to_fit();
        out
    }

    /// Plan `jobs.len()` consecutive frames starting from `start`.
    /// `direct_first`: number of leading blocks solved directly with all boundary states at
    /// once and with the `wide` parameters (bridge after uncontrolled data).
    /// `free_first_sign`: let the first block end with either sign of the mirror point and
    /// solve the second block per start state with the exact test (bridge fallback).
    pub fn plan(
        &mut self,
        jobs: &[FrameJob],
        start: BState,
        end_req: Option<BState>,
        direct_first: usize,
        free_first_sign: bool,
    ) -> Option<PlanOut> {
        self.plan_range(jobs, start, end_req, direct_first, free_first_sign, 0, jobs.len() * DC_PER_FRAME)
    }

    /// Like `plan`, but only for DC blocks [bfirst, bend) (absolute block index = 28*frame + j).
    /// Bits of blocks outside the range are left zero.
    pub fn plan_range(
        &mut self,
        jobs: &[FrameJob],
        start: BState,
        end_req: Option<BState>,
        direct_first: usize,
        free_first_sign: bool,
        bfirst: usize,
        bend: usize,
    ) -> Option<PlanOut> {
        let _tp = prof::timer(&prof::T_PLAN);
        let lp_std = self.lp.clone();
        let lp_wide = self.wide.clone().unwrap_or_else(|| lp_std.clone());
        let nb = bend;
        let mut arena = std::mem::take(&mut self.arena);
        let mut layer_at = std::mem::take(&mut self.layer_at);
        let mut cand = std::mem::take(&mut self.cand);
        let mut next = std::mem::take(&mut self.next);
        arena.clear();
        layer_at.clear();
        cand.clear();
        next.clear();
        layer_at.push(0u32);
        arena.push(Node { st: start, score: 0.0, from: 0, bits: 0, fail: 0 });
        let mut cbuf = [0f32; BLOCK_CBS];
        for b in bfirst..nb {
            let (f, j) = (b / DC_PER_FRAME, b % DC_PER_FRAME);
            let lp = if b - bfirst < direct_first { &lp_wide } else { &lp_std };
            let job = &jobs[f];
            let (b0, b1, _cb0) = block_range(j);
            let bt = &job.blocks[j];
            let sig = if j % 2 == 0 { lp.sigma0 } else { -lp.sigma0 };
            let last = b == nb - 1;
            let ereq = if last { end_req } else { None };
            let end_level = if j == DC_PER_FRAME - 1 { Some(-sig) } else { None };
            // fixed bits (BIS)
            let mut fixed = [2u8; 46];
            let mut bis_nonzero = false;
            let mut bis_here = false;
            for (e, &bp) in BIS_BYTE_POS.iter().enumerate() {
                for k in 0..8 {
                    let s = stream_of_data(bp * 8 + k);
                    if s >= b0 && s < b1 {
                        fixed[s - b0] = (job.bis[e] >> (7 - k)) & 1;
                        bis_here = true;
                        bis_nonzero |= job.bis[e] != 0;
                    }
                }
            }
            let fixed = &fixed[..b1 - b0];
            let sync = if j == 0 { Some(sync_bits(job.frame_no, false)) } else { None };
            let phase_b = bt.phase_b;
            let memoizable =
                b - bfirst >= direct_first && !bis_nonzero && !last && !(free_first_sign && b - bfirst == 1);
            cand.clear();
            let cur = &arena[layer_at[b - bfirst] as usize..];
            self.merge.begin();
            next.clear();
            let mut best = f32::NEG_INFINITY;
            if memoizable {
                let dbin = bt.dbin;
                let dq = bt.dq;
                let nphi = lp.phi_bins as f64;
                let phi = ((phase_b.rem_euclid(1.0) * nphi).round() as u32 % lp.phi_bins) as u16;
                let kind: u8 = if j == 0 {
                    1 + SYNC_ORDER[job.frame_no % FRAMES_PER_AU]
                } else if bis_here {
                    8 + (j / 7) as u8
                } else if j == DC_PER_FRAME - 1 {
                    12
                } else {
                    0
                };
                let mut have_c = false;
                let sh_idx = shard_of_block(dbin, phi, kind, sig as i8);
                let mut idx = 0usize;
                macro_rules! offer_memo {
                    ($sc0:expr, $from:expr, $t:expr) => {{
                        for x in $t.iter() {
                            let sc = $sc0 + x.score;
                            let (mi, new) = self.merge.slot(x.end.pack(), next.len());
                            let node = Node { st: x.end, score: sc, from: $from, bits: x.bits, fail: x.fail };
                            if new {
                                next.push(node);
                            } else if sc > next[mi].score {
                                next[mi] = node;
                            }
                            if sc > best {
                                best = sc;
                            }
                        }
                    }};
                }
                if self.shared {
                    // Check lock-free thread-local cache first, falling back to sharded RwLock only on miss
                    while idx < cur.len() {
                        let n = cur[idx];
                        let key = MemoKey { dbin, phi, kind, sig: sig as i8, start: n.st.pack() };
                        if let Some(t) = self.memo.get(&key) {
                            count(&prof::N_MEMO_HIT);
                            self.memo_hits += 1;
                            offer_memo!(n.score, idx as u32, t);
                            idx += 1;
                            continue;
                        }
                        let sh = &shared_memo()[sh_idx];
                        let g = sh.read().unwrap();
                        if let Some(t) = g.get(&key) {
                            let t = Arc::clone(t);
                            drop(g);
                            count(&prof::N_MEMO_HIT);
                            self.memo_hits += 1;
                            if self.memo.len() < 262_144 {
                                self.memo.insert(key, Arc::clone(&t));
                            }
                            offer_memo!(n.score, idx as u32, &t);
                            idx += 1;
                            continue;
                        }
                        drop(g);
                        count(&prof::N_MEMO_MISS);
                        if !have_c {
                            fill_cbuf(&mut cbuf, phi as f64 / nphi, dq);
                            have_c = true;
                        }
                        let t: Arc<[Trans]> =
                            Arc::from(self.transfer(lp, &cbuf, sync, fixed, sig, n.st, None, end_level));
                        sh.write().unwrap().insert(key, Arc::clone(&t));
                        if self.memo.len() < 262_144 {
                            self.memo.insert(key, Arc::clone(&t));
                        }
                        self.memo_miss += 1;
                        offer_memo!(n.score, idx as u32, &t);
                        idx += 1;
                    }
                } else {
                    while idx < cur.len() {
                        let n = cur[idx];
                        let key = MemoKey { dbin, phi, kind, sig: sig as i8, start: n.st.pack() };
                        if let Some(t) = self.memo.get(&key) {
                            count(&prof::N_MEMO_HIT);
                            self.memo_hits += 1;
                            offer_memo!(n.score, idx as u32, t);
                            idx += 1;
                            continue;
                        }
                        count(&prof::N_MEMO_MISS);
                        if !have_c {
                            fill_cbuf(&mut cbuf, phi as f64 / nphi, dq);
                            have_c = true;
                        }
                        let t: Arc<[Trans]> =
                            Arc::from(self.transfer(lp, &cbuf, sync, fixed, sig, n.st, None, end_level));
                        self.memo.insert(key, Arc::clone(&t));
                        self.memo_miss += 1;
                        offer_memo!(n.score, idx as u32, &t);
                        idx += 1;
                    }
                }
            } else {
                count(&prof::N_DIRECT);
                self.direct += 1;
                fill_cbuf(&mut cbuf, phase_b, bt.dphase);
                if free_first_sign && b - bfirst <= 1 {
                    // fallback after uncontrolled data: block 0 may end with either sign of
                    // the mirror point; block 1 is then solved per start state with the exact
                    // "planned branch wins" test (covers the same-sign approach step).
                    if b == bfirst {
                        for sg in [sig, -sig] {
                            let starts: Vec<(BState, f32)> = cur.iter().map(|n| (n.st, n.score)).collect();
                            let spec = BlockSpec {
                                c: &cbuf,
                                sync,
                                fixed,
                                sig: sg,
                                gm: lp.g_m,
                                gs: lp.g_s,
                                rds_max: lp.rds_max,
                                cap: None,
                                m2_in: None,
                                emargin: lp.emargin,
                                end_req: ereq,
                                end_level,
                                beam: lp.beam_in,
                            };
                            self.solver.solve(&spec, &starts);
                            for k in 0..self.solver.ends.len() {
                                let e = self.solver.ends[k];
                                let p = self.solver.path(k);
                                cand.push(Node {
                                    st: e.st,
                                    score: e.score,
                                    from: p.start as u32,
                                    bits: p.bits,
                                    fail: 0,
                                });
                            }
                        }
                    } else {
                        for (idx, n) in cur.iter().enumerate() {
                            let t = self.transfer(lp, &cbuf, sync, fixed, sig, n.st, ereq, end_level);
                            for tr in &t {
                                cand.push(Node {
                                    st: tr.end,
                                    score: n.score + tr.score,
                                    from: idx as u32,
                                    bits: tr.bits,
                                    fail: tr.fail,
                                });
                            }
                        }
                    }
                } else {
                    let starts: Vec<(BState, f32)> = cur.iter().map(|n| (n.st, n.score)).collect();
                    let spec = BlockSpec {
                        c: &cbuf,
                        sync,
                        fixed,
                        sig,
                        gm: lp.g_m,
                        gs: lp.g_s,
                        rds_max: lp.rds_max,
                        cap: None,
                        m2_in: None,
                        emargin: lp.emargin,
                        end_req: ereq,
                        end_level,
                        beam: lp.beam_in,
                    };
                    let mut b_clean = f32::NEG_INFINITY;
                    let mut repairs: Vec<(usize, BState)> = Vec::new();
                    let mut used_bis_suf = false;

                    if lp.bis_suffix
                        && bis_nonzero
                        && (j == 7 || j == 14 || j == 21)
                        && !last
                        && ereq.is_none()
                        && lp.rds_max <= 12
                    {
                        let sk = j / 7 - 1;
                        let l_split = BIS_SPLIT_L[sk];
                        let nphi = lp.phi_bins as f64;
                        let phi = ((phase_b.rem_euclid(1.0) * nphi).round() as u32 % lp.phi_bins) as u16;
                        let suf_key = SufKey {
                            dbin: bt.dbin,
                            phi,
                            sk: sk as u8,
                            sig: sig as i8,
                            lp_sig: hash_lp_sig(lp),
                        };
                        let suf_table = self.get_or_build_bis_suffix(lp, suf_key, bt.dq);
                        let mut mids = std::mem::take(&mut self.mids_buf);
                        let mid_thr_margin = (lp.beam + 6.0).max(12.0);
                        let p0_opt = {
                            let _tsc = prof::timer(&prof::T_SCALL_DIRECT);
                            count(&prof::N_SCALL_DIRECT);
                            self.solver.solve_prefix_compact(&spec, &starts, l_split, mid_thr_margin, &mut mids)
                        };
                        if p0_opt == Some((j & 1) as i32) && !mids.is_empty() {
                            self.merge.begin();
                            self.suf_cand_buf.clear();
                            for (mi, mp) in mids.iter().enumerate() {
                                for (ki, suf) in suf_table.entries_for(mp.mid_st).iter().enumerate() {
                                    let tot_sc = mp.score + suf.score;
                                    let (si, is_new) = self.merge.slot(suf.end.pack(), self.suf_cand_buf.len());
                                    let item = (suf.end, tot_sc, mi as u16, ki as u16);
                                    if is_new {
                                        self.suf_cand_buf.push(item);
                                    } else if tot_sc > self.suf_cand_buf[si].1 {
                                        self.suf_cand_buf[si] = item;
                                    }
                                }
                            }
                            if !self.suf_cand_buf.is_empty() {
                                used_bis_suf = true;
                                self.suf_cand_buf.sort_unstable_by(|x, y| y.1.total_cmp(&x.1));
                                let best_e = self.suf_cand_buf[0].1;
                                let suf_nbits = 46 - 2 * l_split;
                                let _td = prof::timer(&prof::T_DEND);
                                prof::add(&prof::N_DEND, self.suf_cand_buf.len() as u64);
                                for &(est, tot_sc, mi, ki) in &self.suf_cand_buf {
                                    if tot_sc < best_e - lp.beam - lp.penalty || tot_sc < b_clean - lp.beam {
                                        break;
                                    }
                                    count(&prof::N_DEND_PASS);
                                    let mp = &mids[mi as usize];
                                    let suf = &suf_table.entries_for(mp.mid_st)[ki as usize];
                                    let bits = ((mp.bits_pre as u64) << suf_nbits) | suf.bits_suf;
                                    let sst = cur[mp.sidx as usize].st;
                                    let fail = if sst.m2 == NO_M2 {
                                        0
                                    } else {
                                        combined_fail_mask(sst.m2 as i32, mp, suf)
                                    };
                                    if fail == 0 {
                                        b_clean = b_clean.max(tot_sc);
                                    } else if lp.repair {
                                        repairs.push((cand.len(), est));
                                    }
                                    cand.push(Node { st: est, score: tot_sc, from: mp.sidx as u32, bits, fail });
                                }
                            }
                        }
                        self.mids_buf = mids;
                    }

                    if !used_bis_suf {
                        {
                            let _tsc = prof::timer(&prof::T_SCALL_DIRECT);
                            count(&prof::N_SCALL_DIRECT);
                            self.solver.solve(&spec, &starts);
                        }
                        self.solver.ends.sort_unstable_by(|x, y| y.score.total_cmp(&x.score));
                        let best_e = self.solver.ends.first().map_or(f32::NEG_INFINITY, |e| e.score);
                        let _td = prof::timer(&prof::T_DEND);
                        prof::add(&prof::N_DEND, self.solver.ends.len() as u64);
                        for k in 0..self.solver.ends.len() {
                            let e = self.solver.ends[k];
                            if e.score < best_e - lp.beam - lp.penalty || e.score < b_clean - lp.beam {
                                break;
                            }
                            count(&prof::N_DEND_PASS);
                            self.solver.path_into(k, &mut self.pathbuf);
                            let p = &self.pathbuf;
                            let sst = cur[p.start].st;
                            let fail = if sst.m2 == NO_M2 { 0 } else { fail_mask(sst.m2 as i32, p) };
                            if fail == 0 {
                                b_clean = b_clean.max(e.score);
                            } else if lp.repair {
                                repairs.push((cand.len(), e.st));
                            }
                            cand.push(Node { st: e.st, score: e.score, from: p.start as u32, bits: p.bits, fail });
                        }
                    }

                    {
                        let _tr = prof::timer(&prof::T_DREP);
                        for (ci, est) in repairs {
                            if cand[ci].score < b_clean - lp.beam {
                                cand[ci].score -= lp.penalty;
                                continue;
                            }
                            count(&prof::N_REPAIR);
                            let n0 = cur[cand[ci].from as usize];
                            let m2 = n0.st.m2 as i32;
                            let side = if m2 > 0 { 1 } else { -1 };
                            for extra in [1, 0] {
                                let spec = BlockSpec {
                                    c: &cbuf,
                                    sync,
                                    fixed,
                                    sig,
                                    gm: lp.g_m,
                                    gs: lp.g_s,
                                    rds_max: lp.rds_max,
                                    cap: Some((side, m2.abs() / 2 + extra)),
                                    m2_in: Some(m2),
                                    emargin: lp.emargin,
                                    end_req: Some(est),
                                    end_level,
                                    beam: 0.0,
                                };
                                self.solver.solve(&spec, &[(n0.st, n0.score)]);
                                if self.solver.ends.is_empty() {
                                    continue;
                                }
                                self.solver.path_into(0, &mut self.pathbuf);
                                let p = &self.pathbuf;
                                if fail_mask(m2, p) == 0 {
                                    let sc = self.solver.ends[0].score;
                                    b_clean = b_clean.max(sc);
                                    cand[ci] = Node {
                                        st: est,
                                        score: sc,
                                        from: cand[ci].from,
                                        bits: p.bits,
                                        fail: 0,
                                    };
                                    break;
                                }
                            }
                            if cand[ci].fail != 0 {
                                cand[ci].score -= lp.penalty;
                            }
                        }
                    }
                }
            }
            if !memoizable {
                // the direct branch builds `cand` first (repairs index into it)
                let _tm = prof::timer(&prof::T_MERGE);
                self.merge.begin();
                for n in &cand {
                    if let Some(req) = &ereq {
                        if n.st != *req {
                            continue;
                        }
                    }
                    let (i, new) = self.merge.slot(n.st.pack(), next.len());
                    if new {
                        next.push(*n);
                    } else if n.score > next[i].score {
                        next[i] = *n;
                    }
                    best = best.max(n.score);
                }
            }
            if next.is_empty() {
                return None;
            }
            next.retain(|n| n.score >= best - lp.beam);
            prof::max(&prof::N_MAXNEXT, next.len() as u64);
            if next.len() > lp.keep {
                next.sort_unstable_by(|x, y| y.score.partial_cmp(&x.score).unwrap());
                next.truncate(lp.keep);
            }
            layer_at.push(arena.len() as u32);
            arena.extend_from_slice(&next);
        }
        // ---- traceback ----
        let _tt = prof::timer(&prof::T_TRACE);
        let lastb = &arena[layer_at[nb - bfirst] as usize..];
        let (mut idx, _) = lastb.iter().enumerate().max_by(|x, y| x.1.score.partial_cmp(&y.1.score).unwrap())?;
        let end = lastb[idx].st;
        let score = lastb[idx].score;
        let mut frames = vec![[0u8; FRAME_IN_BITS]; jobs.len()];
        let mut frame_ends = vec![end; jobs.len()];
        let mut nonrobust = 0;
        let mut fail_or = 0u8;
        for b in (bfirst..nb).rev() {
            let n = arena[layer_at[b + 1 - bfirst] as usize + idx];
            let (f, j) = (b / DC_PER_FRAME, b % DC_PER_FRAME);
            if j == DC_PER_FRAME - 1 {
                frame_ends[f] = n.st;
            }
            let (b0, b1, _) = block_range(j);
            let nbits = b1 - b0;
            for k in 0..nbits {
                frames[f][b0 + k] = ((n.bits >> (nbits - 1 - k)) & 1) as u8;
            }
            if n.fail != 0 {
                nonrobust += 1;
                fail_or |= n.fail;
            }
            idx = n.from as usize;
        }
        self.arena = arena;
        self.layer_at = layer_at;
        self.cand = cand;
        self.next = next;
        Some(PlanOut { frames, score, end, frame_ends, nonrobust, fail_or })
    }
}

pub struct ExportTrans {
    pub end: u32,
    pub score: f32,
    pub bits: u64,
    pub fail: u8,
}

pub struct ExportMemoEntry {
    pub dbin: i32,
    pub phi: u16,
    pub kind: u8,
    pub sig: i8,
    pub start: u32,
    pub trans: Vec<ExportTrans>,
}

/// Snapshot all entries currently stored in the process-wide shared memo table.
pub fn export_shared_memo() -> Vec<ExportMemoEntry> {
    let mut out = Vec::with_capacity(shared_memo_len());
    for sh in shared_memo().iter() {
        let g = sh.read().unwrap();
        for (k, v) in g.iter() {
            out.push(ExportMemoEntry {
                dbin: k.dbin,
                phi: k.phi,
                kind: k.kind,
                sig: k.sig,
                start: k.start,
                trans: v
                    .iter()
                    .map(|t| ExportTrans { end: t.end.pack(), score: t.score, bits: t.bits, fail: t.fail })
                    .collect(),
            });
        }
    }
    out
}
