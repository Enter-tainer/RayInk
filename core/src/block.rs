//! Exact trellis over ONE DC control block (46 modulator bits = 69 channel
//! bits; block 0 of a frame = sync + 26 bits), from a set of start states to
//! every reachable end state.  Rules are derived in rayink/ref/trellis.py.

use crate::consts::*;
use crate::prof::{self, count};
use crate::trellis::{
    C11, CLASSMASK, CODES, DCW, DMASK_FREE, NCODES, WFIT_FREE, WORDS, W_BASE, W_CODE, W_END, W_HI, W_LO,
};

use std::sync::OnceLock;

pub const NO_M2: i16 = i16::MIN;

/// State at a DC block boundary (after the word that ends at the DC bit).
/// `m2` = twice the mirror point of the DC decision taken at that word.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BState {
    pub prev: u8,
    pub level: i8,
    pub a: u8,
    pub fl: u8,
    pub rds: i16,
    pub m2: i16,
}

impl BState {
    pub fn pack(&self) -> u32 {
        (self.prev as u32)
            | (((self.level < 0) as u32) << 1)
            | ((self.a as u32) << 2)
            | ((self.fl as u32) << 4)
            | (((self.rds as i32 + 512) as u32) << 6)
            | (((self.m2 as i32 + 32768) as u32 & 0xFFFF) << 16)
    }
}

pub struct BlockSpec<'a> {
    /// weights of the block's channel bits (69; for block 0 the sync comes first)
    pub c: &'a [f32],
    pub sync: Option<[u8; SYNC_CBS]>,
    /// stream bits of the block (26 or 46): 0/1 fixed, 2 free (DC bit entry ignored)
    pub fixed: &'a [u8],
    /// required sign of this block's mirror point
    pub sig: i32,
    pub gm: i32,
    pub gs: i32,
    pub rds_max: i32,
    /// reject paths with side*RDS > bound at any channel bit (after the sync)
    pub cap: Option<(i32, i32)>,
    /// twice the mirror point of the incoming decision: enables the exact
    /// "planned branch wins by >= emargin" test instead of the sign rule
    pub m2_in: Option<i32>,
    pub emargin: i32,
    pub end_req: Option<BState>,
    /// required level after the DC word (last block of a frame: makes the 9T/9T
    /// excursion of the following sync run towards zero)
    pub end_level: Option<i32>,
    /// states more than `beam` below the best state of their layer are not expanded (0 = exact)
    pub beam: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct EndInfo {
    pub st: BState,
    pub score: f32,
    from_layer: u16,
    from_idx: u16,
    dcw: u8,
}

pub struct PathInfo {
    pub start: usize,
    pub nbits: usize,
    /// bits MSB first (bit nbits-1 of the stream = least significant = DC bit)
    pub bits: u64,
    /// RDS after every channel bit of the block (sync included)
    pub track: Vec<i32>,
    pub alt_len: usize,
    pub alt: [i32; 12],
}

impl PathInfo {
    pub fn new() -> PathInfo {
        PathInfo {
            start: 0,
            nbits: 0,
            bits: 0,
            track: Vec::with_capacity(BLOCK_CBS + SYNC_CBS),
            alt_len: 0,
            alt: [0i32; 12],
        }
    }
}

const RDS_OFF: i32 = 64;
const NSTATE: usize = 1 << 14;
const RING: usize = 8;
const MAXL: usize = 24;

const N_CLS_DP: usize = 18;
const N_CLS_START: usize = 26;
const N_RDS: usize = 13;
const N_STATES_DP: usize = N_CLS_DP * N_RDS; // 234
const N_STATES_START: usize = N_CLS_START * N_RDS; // 338
const RING_C: usize = 8;
const END_DEDUP_SLOTS: usize = 1024;

pub const BIS_SPLIT_L: [usize; 3] = [9, 7, 6];
pub const K_SUF: usize = 8;
pub const MAX_MID_PREF: usize = 24;

#[derive(Clone, Copy)]
pub struct SuffixEntry {
    pub end: BState,
    pub score: f32,
    pub bits_suf: u64,
    pub mn: [i8; 2],
    pub mx: [i8; 2],
    pub e_end: [i8; 2],
    pub e_pre: [i8; 2],
    pub s1: [i16; 2],
    pub sq: [u16; 2],
}

#[derive(Clone, Copy)]
pub struct MidPrefix {
    pub mid_st: u16,
    pub score: f32,
    pub bits_pre: u32,
    pub mn: i8,
    pub mx: i8,
    pub s1: i16,
    pub sq: u16,
    pub sidx: u8,
}

pub struct BisSuffixTable {
    offsets: [u16; N_STATES_DP + 1],
    entries: Box<[SuffixEntry]>,
}

impl BisSuffixTable {
    #[inline]
    pub fn entries_for(&self, mid_st: u16) -> &[SuffixEntry] {
        let i = mid_st as usize;
        &self.entries[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }
}

/// Evaluate exact `fail_mask` from split `(MidPrefix, SuffixEntry)` statistics without re-simulating the track.
#[inline]
pub fn combined_fail_mask(m2_in: i32, mp: &MidPrefix, suf: &SuffixEntry) -> u8 {
    let m2 = m2_in as i64;
    let mut mask = 0u8;
    for ph in 0..2usize {
        let mn = (mp.mn as i64).min(suf.mn[ph] as i64);
        let mx = (mp.mx as i64).max(suf.mx[ph] as i64);
        let s1 = mp.s1 as i64 + suf.s1[ph] as i64;
        let sq_a = mp.sq as i64 + suf.sq[ph] as i64;
        let e_end = suf.e_end[ph] as i64;
        let e_pre = suf.e_pre[ph] as i64;
        let pk_a = mn.abs().max(mx.abs());
        let pk_b = (m2 - mn).abs().max((m2 - mx).abs());
        let sq_b = sq_a - 2 * m2 * s1 + BLOCK_CBS as i64 * m2 * m2;
        if e_end.abs() >= (m2 - e_end).abs() {
            mask |= 1 << (4 * ph);
        }
        if e_pre.abs() >= (m2 - e_pre).abs() {
            mask |= 1 << (1 + 4 * ph);
        }
        if pk_a >= pk_b {
            mask |= 1 << (2 + 4 * ph);
        }
        if sq_a >= sq_b {
            mask |= 1 << (3 + 4 * ph);
        }
    }
    mask
}

struct CompactTables {
    raw_to_compact: [i8; 128],
    compact_to_raw: [u8; N_CLS_START],
    cls_mask: [u16; N_CLS_START],
    w_pl: [u8; N_CLS_START],
    w_next_cls: [[u8; 13]; N_CLS_START],
    w_drds: [[i8; 13]; N_CLS_START],
    w_lo: [[i8; 13]; N_CLS_START],
    w_hi: [[i8; 13]; N_CLS_START],
    w_nl: [u8; 13],
}

fn compact_tables() -> &'static CompactTables {
    static CT: OnceLock<CompactTables> = OnceLock::new();
    CT.get_or_init(|| {
        let mut raw_to_compact = [-1i8; 128];
        let mut compact_to_raw = [0u8; N_CLS_START];
        let mut idx = 0usize;
        let mut add_cls = |raw_to_c: &mut [i8; 128],
                           c_to_raw: &mut [u8; N_CLS_START],
                           prev: usize,
                           lv: usize,
                           a: usize,
                           need: usize,
                           fl: usize| {
            let raw = prev | (lv << 1) | (a << 2) | (need << 4) | (fl << 5);
            raw_to_c[raw] = idx as i8;
            c_to_raw[idx] = raw as u8;
            idx += 1;
        };
        for a in 0..4 {
            for prev in 0..2 {
                if a == 2 && prev == 1 {
                    continue;
                }
                for lv in 0..2 {
                    add_cls(&mut raw_to_compact, &mut compact_to_raw, prev, lv, a, 0, 0);
                }
            }
        }
        for lv in 0..2 {
            add_cls(&mut raw_to_compact, &mut compact_to_raw, 0, lv, 0, 1, 0);
        }
        for lv in 0..2 {
            add_cls(&mut raw_to_compact, &mut compact_to_raw, 0, lv, 0, 0, 1);
        }
        assert_eq!(raw_to_compact.iter().filter(|&&v| v >= 0).count(), N_CLS_DP);
        for prev in 0..2 {
            for lv in 0..2 {
                add_cls(&mut raw_to_compact, &mut compact_to_raw, prev, lv, 1, 0, 2);
            }
        }
        for prev in 0..2 {
            for lv in 0..2 {
                add_cls(&mut raw_to_compact, &mut compact_to_raw, prev, lv, 3, 0, 2);
            }
        }
        drop(add_cls);
        assert_eq!(idx, N_CLS_START);

        let mut cls_mask = [0u16; N_CLS_START];
        let mut w_pl = [0u8; N_CLS_START];
        let mut w_next_cls = [[0u8; 13]; N_CLS_START];
        let mut w_drds = [[0i8; 13]; N_CLS_START];
        let mut w_lo = [[0i8; 13]; N_CLS_START];
        let mut w_hi = [[0i8; 13]; N_CLS_START];
        let mut w_nl = [0u8; 13];
        for wi in 0..13 {
            w_nl[wi] = (WORDS[wi].n / 2) as u8;
        }
        for c_cls in 0..N_CLS_START {
            let raw = compact_to_raw[c_cls] as usize;
            let prev = raw & 1;
            let lv = (raw >> 1) & 1;
            let a = (raw >> 2) & 3;
            let pl = prev * 2 + lv;
            w_pl[c_cls] = pl as u8;
            cls_mask[c_cls] = CLASSMASK[raw];
            for wi in 0..13 {
                if (cls_mask[c_cls] >> wi) & 1 != 0 {
                    let dst_raw = (W_BASE[pl][a][wi] & 0x7f) as usize;
                    let dst_c = raw_to_compact[dst_raw];
                    assert!(
                        dst_c >= 0 && (dst_c as usize) < N_CLS_DP,
                        "compact transition escaped 0..18: src_raw={} wi={} dst_raw={}",
                        raw,
                        wi,
                        dst_raw
                    );
                    w_next_cls[c_cls][wi] = dst_c as u8;
                    w_drds[c_cls][wi] = W_END[pl][wi] as i8;
                    w_lo[c_cls][wi] = W_LO[pl][wi] as i8;
                    w_hi[c_cls][wi] = W_HI[pl][wi] as i8;
                }
            }
        }
        CompactTables { raw_to_compact, compact_to_raw, cls_mask, w_pl, w_next_cls, w_drds, w_lo, w_hi, w_nl }
    })
}

#[inline(always)]
fn r_min_p(p: usize, rmax: i32) -> i32 {
    let lo = -rmax;
    if ((lo & 1) as usize) != p {
        lo + 1
    } else {
        lo
    }
}

#[inline]
fn sid(prev: u8, level: i32, a: u32, need: u32, fl: u32, rds: i32) -> u32 {
    (prev as u32) | (((level < 0) as u32) << 1) | (a << 2) | (need << 4) | (fl << 5) | (((rds + RDS_OFF) as u32) << 7)
}

struct Layer {
    states: Vec<u32>,
    back: Vec<(u16, u8)>, // (index in the source layer, word id); layer 0: (start index, 0)
    src: Vec<u8>,         // source layer
}

pub struct BlockSolver {
    /// score + backpointer of every reachable state, one 8-byte cell per state so that a
    /// relax touches a single cache line
    cell: Vec<Vec<Cell>>,
    touched: Vec<Vec<u32>>,
    layers: Vec<Layer>,
    pub ends: Vec<EndInfo>,
    cand: Vec<(u32, EndInfo)>,
    sync_len: usize,
    nbits: usize,
    start_rds: Vec<(i32, i32)>, // per start: (level, rds) before the sync
    sync: [u8; SYNC_CBS],
    /// for every (prev, level) and RDS value: words whose in-word RDS bounds hold
    bmask: Box<[[u16; 128]; 4]>,
    bmask_rmax: i32,
    /// L1-resident compact solver tables & ring for rds_max <= 12
    ct: &'static CompactTables,
    cell_c: [[Cell; N_STATES_START]; RING_C],
    touched_c: [Vec<u16>; RING_C],
    scores_buf: Vec<f32>,
    bmask_c: [[[u16; N_RDS]; 2]; 4],
    bmask_c_rmax: i32,
    end_keys: [u64; END_DEDUP_SLOTS],
    end_idx: [u16; END_DEDUP_SLOTS],
    end_gen: u32,
}

#[derive(Clone, Copy)]
struct Cell {
    score: f32,
    /// from index in the source layer (16) | word id (8) | source layer (8)
    bp: u32,
}

const NEG_INF: f32 = f32::NEG_INFINITY;

impl Cell {
    #[inline(always)]
    fn unpack(bp: u32) -> (u16, u8, u8) {
        (bp as u16, (bp >> 16) as u8, (bp >> 24) as u8)
    }
    #[inline(always)]
    fn pack(from: u16, word: u8, src: u8) -> u32 {
        (from as u32) | ((word as u32) << 16) | ((src as u32) << 24)
    }
}

impl BlockSolver {
    pub fn new() -> BlockSolver {
        BlockSolver {
            cell: (0..RING).map(|_| vec![Cell { score: NEG_INF, bp: 0 }; NSTATE]).collect(),
            touched: (0..RING).map(|_| Vec::with_capacity(256)).collect(),
            layers: (0..MAXL).map(|_| Layer { states: Vec::new(), back: Vec::new(), src: Vec::new() }).collect(),
            ends: Vec::new(),
            cand: Vec::new(),
            sync_len: 0,
            nbits: 0,
            start_rds: Vec::new(),
            sync: [0; SYNC_CBS],
            bmask: Box::new([[0u16; 128]; 4]),
            bmask_rmax: i32::MIN,
            ct: compact_tables(),
            cell_c: [[Cell { score: NEG_INF, bp: 0 }; N_STATES_START]; RING_C],
            touched_c: std::array::from_fn(|_| Vec::with_capacity(256)),
            scores_buf: Vec::with_capacity(256),
            bmask_c: [[[0u16; N_RDS]; 2]; 4],
            bmask_c_rmax: i32::MIN,
            end_keys: [0u64; END_DEDUP_SLOTS],
            end_idx: [0u16; END_DEDUP_SLOTS],
            end_gen: 0,
        }
    }

    #[inline(always)]
    fn relax_c(&mut self, slot: usize, cid: u16, sc: f32, from: u16, word: u8, src: u8) {
        unsafe {
            let c = self.cell_c.get_unchecked_mut(slot).get_unchecked_mut(cid as usize);
            if sc > c.score {
                if c.score == NEG_INF {
                    self.touched_c.get_unchecked_mut(slot).push(cid);
                }
                c.score = sc;
                c.bp = Cell::pack(from, word, src);
            }
        }
    }

    #[inline(always)]
    fn offer_end_dedup(&mut self, e: EndInfo) {
        let key = e.st.pack();
        let mut i = (key.wrapping_mul(0x9E37_79B1) >> 22) as usize & (END_DEDUP_SLOTS - 1);
        let tag = (self.end_gen as u64) << 32;
        loop {
            let cur = self.end_keys[i];
            if (cur >> 32) as u32 != self.end_gen {
                self.end_keys[i] = tag | key as u64;
                self.end_idx[i] = self.ends.len() as u16;
                self.ends.push(e);
                return;
            }
            if cur as u32 == key {
                let ei = self.end_idx[i] as usize;
                if e.score > self.ends[ei].score {
                    self.ends[ei] = e;
                }
                return;
            }
            i = (i + 1) & (END_DEDUP_SLOTS - 1);
        }
    }

    #[inline]
    fn relax(&mut self, slot: usize, id: u32, sc: f32, from: u16, word: u8, src: u8) {
        let c = &mut self.cell[slot][id as usize];
        if sc > c.score {
            if c.score == NEG_INF {
                self.touched[slot].push(id);
            }
            c.score = sc;
            c.bp = Cell::pack(from, word, src);
        }
    }

    /// `id` is a packed 14-bit state (rds is bounded by rds_max <= 50), so the
    /// dense arrays are always indexed inside their bounds.
    #[inline(always)]
    fn relax_fast(&mut self, slot: usize, id: u32, sc: f32, from: u16, word: u8, src: u8) {
        unsafe {
            let i = id as usize;
            let c = self.cell[slot].get_unchecked_mut(i);
            if sc > c.score {
                if c.score == NEG_INF {
                    self.touched[slot].push(id);
                }
                c.score = sc;
                c.bp = Cell::pack(from, word, src);
            }
        }
    }

    /// Solve the block.  Fills `self.ends` (best path per distinct end state).
    pub fn solve(&mut self, sp: &BlockSpec, starts: &[(BState, f32)]) {
        if !self.solve_beam_compact(sp, starts, sp.beam) {
            self.solve_beam_wide(sp, starts, sp.beam);
        }
        if self.ends.is_empty() && sp.beam > 0.0 {
            if !self.solve_beam_compact(sp, starts, 0.0) {
                self.solve_beam_wide(sp, starts, 0.0);
            }
        }
    }

    #[inline(always)]
    fn ensure_bmask_c(&mut self, rmax: i32) {
        if self.bmask_c_rmax != rmax {
            for pl in 0..4 {
                for p in 0..2 {
                    let rmin = r_min_p(p, rmax);
                    for r_idx in 0..N_RDS {
                        let rds = rmin + 2 * r_idx as i32;
                        let mut m = 0u16;
                        if rds.abs() <= rmax {
                            for wi in 0..13 {
                                if rds + W_LO[pl][wi] >= -rmax && rds + W_HI[pl][wi] <= rmax {
                                    m |= 1 << wi;
                                }
                            }
                        }
                        self.bmask_c[pl][p][r_idx] = m;
                    }
                }
            }
            self.bmask_c_rmax = rmax;
        }
    }

    fn run_compact_layers(
        &mut self,
        sp: &BlockSpec,
        p0: usize,
        start_li: usize,
        end_li: usize,
        max_dst_li: usize,
        beam: f32,
        extract_dcw: bool,
    ) {
        let ct = self.ct;
        let rmax = sp.rds_max;
        let nbits = self.nbits;
        let sync_len = self.sync_len;
        let rmin_pair = [r_min_p(0, rmax), r_min_p(1, rmax)];
        let diff_rmin_pair = [rmin_pair[0] - rmin_pair[1], rmin_pair[1] - rmin_pair[0]];
        let all_free = sp.fixed.iter().all(|&f| f == 2);

        for li in start_li..end_li {
            let slot = li & (RING_C - 1);
            let p_cur = p0 ^ (li & 1);
            let rmin_cur = rmin_pair[p_cur];
            let i = li * 2;
            let pcb = sync_len + li * 3;
            let mut states = std::mem::take(&mut self.layers[li].states);
            let mut back = std::mem::take(&mut self.layers[li].back);
            let mut src = std::mem::take(&mut self.layers[li].src);
            states.clear();
            back.clear();
            src.clear();
            self.scores_buf.clear();

            let mut touched_cur = std::mem::take(&mut self.touched_c[slot]);
            prof::add(&prof::N_STATES, touched_cur.len() as u64);
            prof::add(&prof::N_LAYERS, 1);

            let mut layer_best = NEG_INF;
            for &cid in &touched_cur {
                let c = unsafe { *self.cell_c.get_unchecked(slot).get_unchecked(cid as usize) };
                unsafe { self.cell_c.get_unchecked_mut(slot).get_unchecked_mut(cid as usize).score = NEG_INF };
                let (f, w, s) = Cell::unpack(c.bp);
                let c_cls = (cid as usize) / N_RDS;
                let r_idx = (cid as usize) - c_cls * N_RDS;
                let rds = rmin_cur + 2 * r_idx as i32;
                let raw_id = (ct.compact_to_raw[c_cls] as u32) | (((rds + RDS_OFF) as u32) << 7);
                states.push(raw_id);
                back.push((f, w));
                src.push(s);
                self.scores_buf.push(c.score);
                layer_best = layer_best.max(c.score);
            }

            let thresh = if beam > 0.0 { layer_best - beam } else { NEG_INF };
            let room = nbits - 2 - i;
            let mut dot = [0f32; NCODES];
            for (ci, code) in CODES.iter().enumerate() {
                if pcb + code.len <= sp.c.len() {
                    let mut lv = 1f32;
                    let mut acc = 0f32;
                    for k in 0..code.len {
                        if code.c[k] != 0 {
                            lv = -lv;
                        }
                        acc += lv * sp.c[pcb + k];
                    }
                    dot[ci] = acc;
                }
            }
            let fits = |bits: u8, n: usize, skip_last: bool| -> bool {
                let m = if skip_last { n - 1 } else { n };
                for k in 0..m {
                    let f = sp.fixed[i + k];
                    if f != 2 && f != (bits >> (n - 1 - k)) & 1 {
                        return false;
                    }
                }
                true
            };
            let mut wfit = WFIT_FREE[room];
            if !all_free {
                wfit = 0;
                for (wi, w) in WORDS.iter().enumerate() {
                    if w.n <= room && fits(w.bits, w.n, false) {
                        wfit |= 1 << wi;
                    }
                }
            }
            let mut wdelta = [[0f32; 13]; 4];
            for pl in 0..4 {
                let lf = if pl % 2 == 0 { 1f32 } else { -1f32 };
                let prev = pl / 2;
                for wi in 0..13 {
                    wdelta[pl][wi] = lf * dot[W_CODE[prev][wi] as usize];
                }
            }
            let mut dmask = 0u16;
            if extract_dcw {
                dmask = DMASK_FREE[room];
                if !all_free {
                    dmask = 0;
                    for (di, d) in DCW.iter().enumerate() {
                        if d.n == room + 2 && fits(d.bits, d.n, true) {
                            dmask |= 1 << di;
                        }
                    }
                }
            }

            let diff_rmin = diff_rmin_pair[p_cur];
            for (idx, &cid) in touched_cur.iter().enumerate() {
                let sc = unsafe { *self.scores_buf.get_unchecked(idx) };
                if sc < thresh {
                    continue;
                }
                let c_cls = (cid as usize) / N_RDS;
                let r_idx = (cid as usize) - c_cls * N_RDS;
                let rds = rmin_cur + 2 * r_idx as i32;
                let raw = ct.compact_to_raw[c_cls];
                let prev = raw & 1;
                let lv = (raw >> 1) & 1;
                let level: i32 = if lv == 1 { -1 } else { 1 };
                let a = (raw >> 2) & 3;
                let need = (raw >> 4) & 1;
                let fl = (raw >> 5) & 3;
                let lf = level as f32;
                let pl = ct.w_pl[c_cls] as usize;

                let mut dm = dmask;
                while dm != 0 {
                    let di = dm.trailing_zeros() as usize;
                    dm &= dm - 1;
                    let d = &DCW[di];
                    let two = d.n == 2;
                    let ca = if d.a == C11 { C11 + prev as usize } else { d.a };
                    let cb = if d.b == C11 { C11 + prev as usize } else { d.b };
                    let (ka, kb) = (&CODES[ca], &CODES[cb]);
                    if need == 1 && !(ka.s010 && kb.s010) {
                        continue;
                    }
                    if a == 3 && (ka.s010 || kb.s010) {
                        continue;
                    }
                    if fl == 1 && !two {
                        continue;
                    }
                    let (ea, eb) = (rds + level * ka.end, rds + level * kb.end);
                    if sp.sig * (ea + eb) < 2 * sp.gm {
                        continue;
                    }
                    let (pa, pb) = (rds + level * ka.pre, rds + level * kb.pre);
                    let ok = match sp.m2_in {
                        Some(m2) => [ea, eb, pa, pb].iter().all(|&e| (m2 - e).abs() - e.abs() >= sp.emargin),
                        None => [ea, eb, pa, pb].iter().all(|&e| sp.sig * e >= sp.gs),
                    };
                    if !ok {
                        continue;
                    }
                    let (lo, hi) = if level > 0 { (rds + ka.lo, rds + ka.hi) } else { (rds - ka.hi, rds - ka.lo) };
                    if lo < -rmax || hi > rmax {
                        continue;
                    }
                    if let Some((side, bound)) = sp.cap {
                        if (if side > 0 { hi } else { -lo }) > bound {
                            continue;
                        }
                    }
                    let nlevel = if ka.flip { -level } else { level };
                    if let Some(el) = sp.end_level {
                        if nlevel != el {
                            continue;
                        }
                    }
                    let (na, nfl) = if two {
                        (if a == 2 { 3 } else { 1 }, if prev == 1 { 2 } else { 0 })
                    } else {
                        (0, (d.n == 6) as u32)
                    };
                    let st = BState {
                        prev: ka.last,
                        level: nlevel as i8,
                        a: na as u8,
                        fl: nfl as u8,
                        rds: ea as i16,
                        m2: (ea + eb) as i16,
                    };
                    if let Some(req) = &sp.end_req {
                        if *req != st {
                            continue;
                        }
                    }
                    self.offer_end_dedup(EndInfo {
                        st,
                        score: sc + lf * dot[ca],
                        from_layer: li as u16,
                        from_idx: idx as u16,
                        dcw: di as u8,
                    });
                }

                let mut m = ct.cls_mask[c_cls] & wfit & self.bmask_c[pl][p_cur][r_idx];
                if let Some((side, bound)) = sp.cap {
                    while m != 0 {
                        let wi = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let dl = ct.w_nl[wi] as usize;
                        if li + dl > max_dst_li {
                            continue;
                        }
                        let lo = rds + ct.w_lo[c_cls][wi] as i32;
                        let hi = rds + ct.w_hi[c_cls][wi] as i32;
                        if (if side > 0 { hi } else { -lo }) > bound {
                            continue;
                        }
                        let drds = ct.w_drds[c_cls][wi] as i32;
                        let dr_idx = if dl & 1 == 0 { drds >> 1 } else { (drds + diff_rmin) >> 1 };
                        let ncid = (ct.w_next_cls[c_cls][wi] as usize * N_RDS + r_idx + dr_idx as usize) as u16;
                        self.relax_c(
                            (li + dl) & (RING_C - 1),
                            ncid,
                            sc + wdelta[pl][wi],
                            idx as u16,
                            wi as u8,
                            li as u8,
                        );
                    }
                } else {
                    while m != 0 {
                        let wi = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let dl = ct.w_nl[wi] as usize;
                        if li + dl > max_dst_li {
                            continue;
                        }
                        let drds = ct.w_drds[c_cls][wi] as i32;
                        let dr_idx = if dl & 1 == 0 { drds >> 1 } else { (drds + diff_rmin) >> 1 };
                        let ncid = (ct.w_next_cls[c_cls][wi] as usize * N_RDS + r_idx + dr_idx as usize) as u16;
                        self.relax_c(
                            (li + dl) & (RING_C - 1),
                            ncid,
                            sc + wdelta[pl][wi],
                            idx as u16,
                            wi as u8,
                            li as u8,
                        );
                    }
                }
            }

            touched_cur.clear();
            self.touched_c[slot] = touched_cur;
            self.layers[li].states = states;
            self.layers[li].back = back;
            self.layers[li].src = src;
        }
    }

    fn solve_beam_compact(&mut self, sp: &BlockSpec, starts: &[(BState, f32)], beam: f32) -> bool {
        let rmax = sp.rds_max;
        if rmax > 12 {
            return false;
        }
        let nbits = sp.fixed.len();
        debug_assert!(nbits == 26 || nbits == 46);
        let nl = nbits / 2;
        let sync_len = if sp.sync.is_some() { SYNC_CBS } else { 0 };
        debug_assert_eq!(sp.c.len(), sync_len + nbits * 3 / 2);

        let ct = self.ct;
        let mut p0: Option<usize> = None;
        let mut init_list = [(0u16, 0.0f32, 0usize); 64];
        let mut n_init = 0usize;
        if starts.len() > init_list.len() {
            return false;
        }
        for (k, (st, sc0)) in starts.iter().enumerate() {
            let (mut level, mut rds) = (st.level as i32, st.rds as i32);
            let mut sc = *sc0;
            let (mut prev, mut a, mut fl) = (st.prev, st.a as u32, st.fl as u32);
            if let Some(sync) = &sp.sync {
                for t in 0..SYNC_CBS {
                    if sync[t] != 0 {
                        level = -level;
                    }
                    rds += level;
                    sc += level as f32 * sp.c[t];
                }
                prev = sync[SYNC_CBS - 1];
                a = 0;
                fl = 0;
            }
            if rds.abs() > rmax {
                continue;
            }
            let p = (rds & 1) as usize;
            match p0 {
                None => p0 = Some(p),
                Some(ep) if ep != p => return false,
                _ => {}
            }
            let raw_cls =
                ((prev as usize) & 1) | (((level < 0) as usize) << 1) | ((a as usize) << 2) | ((fl as usize) << 5);
            let c_cls = ct.raw_to_compact[raw_cls];
            if c_cls < 0 {
                return false;
            }
            let r_idx = ((rds - r_min_p(p, rmax)) >> 1) as usize;
            let cid = (c_cls as usize * N_RDS + r_idx) as u16;
            init_list[n_init] = (cid, sc, k);
            n_init += 1;
        }

        let _ts = prof::timer(&prof::T_SOLVE);
        count(&prof::N_SOLVE);
        crate::dump::maybe_dump(sp, starts);
        self.nbits = nbits;
        self.sync_len = sync_len;
        self.ends.clear();
        self.cand.clear();
        self.start_rds.clear();
        for (st, _) in starts {
            self.start_rds.push((st.level as i32, st.rds as i32));
        }
        if let Some(sync) = &sp.sync {
            self.sync = *sync;
        }
        let Some(p0) = p0 else {
            return true;
        };

        for slot in 0..RING_C {
            for &cid in &self.touched_c[slot] {
                self.cell_c[slot][cid as usize].score = NEG_INF;
            }
            self.touched_c[slot].clear();
        }
        self.ensure_bmask_c(rmax);

        self.end_gen = self.end_gen.wrapping_add(1);
        if self.end_gen == 0 {
            self.end_keys.fill(0);
            self.end_gen = 1;
        }

        for i in 0..n_init {
            let (cid, sc, k) = init_list[i];
            self.relax_c(0, cid, sc, k as u16, 0, 0);
        }

        self.run_compact_layers(sp, p0, 0, nl, nl, beam, true);
        prof::add(&prof::N_CAND, self.ends.len() as u64);
        true
    }

    /// Run prefix DP up to `l_split` for a fixed-BIS block and extract top `<= MAX_MID_PREF`
    /// prefix paths for suffix-memo assembly. Returns `None` if fallback to full 23-layer DP is needed.
    pub fn solve_prefix_compact(
        &mut self,
        sp: &BlockSpec,
        starts: &[(BState, f32)],
        l_split: usize,
        mid_thr_margin: f32,
        out_mids: &mut Vec<MidPrefix>,
    ) -> Option<i32> {
        out_mids.clear();
        let rmax = sp.rds_max;
        if rmax > 12 || sp.fixed.len() != 46 || sp.sync.is_some() || starts.len() > 64 {
            return None;
        }
        let ct = self.ct;
        let mut p0: Option<usize> = None;
        let mut init_list = [(0u16, 0.0f32, 0usize); 64];
        let mut n_init = 0usize;
        for (k, (st, sc0)) in starts.iter().enumerate() {
            let (level, rds) = (st.level as i32, st.rds as i32);
            if rds.abs() > rmax {
                continue;
            }
            let p = (rds & 1) as usize;
            match p0 {
                None => p0 = Some(p),
                Some(ep) if ep != p => return None,
                _ => {}
            }
            let raw_cls = ((st.prev as usize) & 1)
                | (((level < 0) as usize) << 1)
                | ((st.a as usize) << 2)
                | ((st.fl as usize) << 5);
            let c_cls = ct.raw_to_compact[raw_cls];
            if c_cls < 0 {
                return None;
            }
            let r_idx = ((rds - r_min_p(p, rmax)) >> 1) as usize;
            let cid = (c_cls as usize * N_RDS + r_idx) as u16;
            init_list[n_init] = (cid, *sc0, k);
            n_init += 1;
        }

        let _ts = prof::timer(&prof::T_SOLVE);
        count(&prof::N_SOLVE);
        self.nbits = 46;
        self.sync_len = 0;
        self.start_rds.clear();
        for (st, _) in starts {
            self.start_rds.push((st.level as i32, st.rds as i32));
        }
        let p0 = p0?;

        for slot in 0..RING_C {
            for &cid in &self.touched_c[slot] {
                self.cell_c[slot][cid as usize].score = NEG_INF;
            }
            self.touched_c[slot].clear();
        }
        self.ensure_bmask_c(rmax);

        for i in 0..n_init {
            let (cid, sc, k) = init_list[i];
            self.relax_c(0, cid, sc, k as u16, 0, 0);
        }

        self.run_compact_layers(sp, p0, 0, l_split, l_split, sp.beam, false);

        let l_slot = l_split & (RING_C - 1);
        let touched_mid = std::mem::take(&mut self.touched_c[l_slot]);
        let mut cands = [(0u16, 0.0f32, 0u32); N_STATES_DP];
        let mut n_cand = 0usize;
        let mut best_mid = NEG_INF;
        for &cid in &touched_mid {
            let c = unsafe { *self.cell_c.get_unchecked(l_slot).get_unchecked(cid as usize) };
            unsafe { self.cell_c.get_unchecked_mut(l_slot).get_unchecked_mut(cid as usize).score = NEG_INF };
            if (cid as usize) < N_STATES_DP && c.score > -1e29 {
                cands[n_cand] = (cid, c.score, c.bp);
                best_mid = best_mid.max(c.score);
                n_cand += 1;
            }
        }
        self.touched_c[l_slot] = touched_mid;
        self.touched_c[l_slot].clear();
        if n_cand == 0 {
            return Some(p0 as i32);
        }

        let thr = best_mid - mid_thr_margin;
        let mut keep_n = 0usize;
        for i in 0..n_cand {
            if cands[i].1 >= thr {
                cands.swap(keep_n, i);
                keep_n += 1;
            }
        }
        cands[..keep_n].sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        if keep_n > MAX_MID_PREF {
            keep_n = MAX_MID_PREF;
        }

        for &(mid_st, score, bp0) in &cands[..keep_n] {
            let mut words = [(0u8, 0u16, 0u8); 16];
            let mut nw = 0usize;
            let (f, w, s) = Cell::unpack(bp0);
            words[nw] = (s, f, w);
            nw += 1;
            let mut li = s as usize;
            let mut idx = f as usize;
            while li > 0 {
                let l = &self.layers[li];
                let (pf, pw) = l.back[idx];
                let ps = l.src[idx];
                words[nw] = (ps, pf, pw);
                nw += 1;
                li = ps as usize;
                idx = pf as usize;
            }
            let sidx = self.layers[0].back[idx].0 as usize;
            let (mut level, mut rds) = self.start_rds[sidx];
            let (mut mn, mut mx) = (i32::MAX, i32::MIN);
            let (mut s1, mut sq) = (0i32, 0i32);
            let mut bits_pre = 0u32;
            for k in (0..nw).rev() {
                let (wl, widx, word) = words[k];
                let prev = (self.layers[wl as usize].states[widx as usize] & 1) as usize;
                let wd = &WORDS[word as usize];
                bits_pre = (bits_pre << wd.n) | wd.bits as u32;
                let ka = &CODES[if wd.code == C11 { C11 + prev } else { wd.code }];
                for &c in &ka.c[..ka.len] {
                    if c != 0 {
                        level = -level;
                    }
                    rds += level;
                    mn = mn.min(rds);
                    mx = mx.max(rds);
                    s1 += rds;
                    sq += rds * rds;
                }
            }
            out_mids.push(MidPrefix {
                mid_st,
                score,
                bits_pre,
                mn: mn as i8,
                mx: mx as i8,
                s1: s1 as i16,
                sq: sq as u16,
                sidx: sidx as u8,
            });
        }
        Some(p0 as i32)
    }

    /// Precompute suffix transitions `[l_split .. 23)` across all `234` intermediate states
    /// for one quantized `(sk, phi)` BIS block.
    pub fn build_suffix_table_for_phi(
        &mut self,
        gm: i32,
        gs: i32,
        rmax: i32,
        emargin: i32,
        beam_pen_thr: f32,
        sigma0: i32,
        sk: usize,
        c: &[f32; BLOCK_CBS],
    ) -> BisSuffixTable {
        let j = (sk + 1) * 7;
        let l_split = BIS_SPLIT_L[sk];
        let p0 = j & 1;
        let sig = if j % 2 == 0 { sigma0 } else { -sigma0 };
        let free46 = [2u8; 46];
        let spec = BlockSpec {
            c,
            sync: None,
            fixed: &free46,
            sig,
            gm,
            gs,
            rds_max: rmax,
            cap: None,
            m2_in: None,
            emargin,
            end_req: None,
            end_level: None,
            beam: 0.0,
        };

        for slot in 0..RING_C {
            for &cid in &self.touched_c[slot] {
                self.cell_c[slot][cid as usize].score = NEG_INF;
            }
            self.touched_c[slot].clear();
        }
        self.ensure_bmask_c(rmax);
        self.nbits = 46;
        self.sync_len = 0;

        let ct = self.ct;
        let rmin_mid = r_min_p(p0 ^ (l_split & 1), rmax);
        let mut offsets = [0u16; N_STATES_DP + 1];
        let mut entries = Vec::with_capacity(N_STATES_DP * K_SUF);
        let mut track_suf = [0i32; 52];
        let mut alt = [0i32; 12];

        for mid_st in 0..N_STATES_DP {
            let c_cls = mid_st / N_RDS;
            let r_idx = mid_st - c_cls * N_RDS;
            let rds0 = rmin_mid + 2 * r_idx as i32;
            if rds0.abs() > rmax {
                offsets[mid_st + 1] = entries.len() as u16;
                continue;
            }

            self.ends.clear();
            self.end_gen = self.end_gen.wrapping_add(1);
            if self.end_gen == 0 {
                self.end_keys.fill(0);
                self.end_gen = 1;
            }
            self.relax_c(l_split & (RING_C - 1), mid_st as u16, 0.0, 0, 0, 0);
            self.run_compact_layers(&spec, p0, l_split, 23, 23, 0.0, true);

            if !self.ends.is_empty() {
                self.ends.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
                let thr = self.ends[0].score - beam_pen_thr;
                let nk = self.ends.len().min(K_SUF);
                let raw0 = ct.compact_to_raw[c_cls];
                let level0 = if (raw0 >> 1) & 1 == 1 { -1 } else { 1 };
                for k in 0..nk {
                    let e = self.ends[k];
                    if e.score < thr {
                        break;
                    }
                    let mut words = [(0u8, 0u16, 0u8); MAXL + 1];
                    let mut nw = 0usize;
                    let (mut li, mut idx) = (e.from_layer as usize, e.from_idx as usize);
                    words[nw] = (li as u8, idx as u16, 16 + e.dcw);
                    nw += 1;
                    while li > l_split {
                        let l = &self.layers[li];
                        let (f, w) = l.back[idx];
                        let s = l.src[idx] as usize;
                        words[nw] = (s as u8, f, w);
                        nw += 1;
                        li = s;
                        idx = f as usize;
                    }

                    let mut level = level0;
                    let mut rds = rds0;
                    let mut tp = 0usize;
                    let mut alt_len = 0usize;
                    let mut bits_suf = 0u64;
                    for i in (0..nw).rev() {
                        let (wl, widx, word) = words[i];
                        let prev = (self.layers[wl as usize].states[widx as usize] & 1) as usize;
                        let (wb, n, ca, cb) = if word >= 16 {
                            let d = &DCW[(word - 16) as usize];
                            (
                                d.bits,
                                d.n,
                                if d.a == C11 { C11 + prev } else { d.a },
                                Some(if d.b == C11 { C11 + prev } else { d.b }),
                            )
                        } else {
                            let w = &WORDS[word as usize];
                            (w.bits, w.n, if w.code == C11 { C11 + prev } else { w.code }, None)
                        };
                        bits_suf = (bits_suf << n) | wb as u64;
                        if let Some(cb) = cb {
                            let kb = &CODES[cb];
                            let (mut lv, mut r2) = (level, rds);
                            for t in 0..kb.len {
                                if kb.c[t] != 0 {
                                    lv = -lv;
                                }
                                r2 += lv;
                                alt[t] = r2;
                            }
                            alt_len = kb.len;
                        }
                        let ka = &CODES[ca];
                        for &cc in &ka.c[..ka.len] {
                            if cc != 0 {
                                level = -level;
                            }
                            rds += level;
                            track_suf[tp] = rds;
                            tp += 1;
                        }
                    }

                    let dc_bit = (bits_suf & 1) as usize;
                    let mut entry = SuffixEntry {
                        end: e.st,
                        score: e.score,
                        bits_suf,
                        mn: [0; 2],
                        mx: [0; 2],
                        e_end: [0; 2],
                        e_pre: [0; 2],
                        s1: [0; 2],
                        sq: [0; 2],
                    };
                    for ph in 0..2usize {
                        let sw = if ph != dc_bit { tp - alt_len } else { tp };
                        let (mut mn, mut mx) = (i32::MAX, i32::MIN);
                        let (mut s1, mut sq) = (0i32, 0i32);
                        let (mut e_end, mut e_pre) = (0i32, 0i32);
                        for q in 0..tp {
                            let x = if q < sw { track_suf[q] } else { alt[q - sw] };
                            mn = mn.min(x);
                            mx = mx.max(x);
                            s1 += x;
                            sq += x * x;
                            if q + 1 == tp {
                                e_end = x;
                            }
                            if q + 4 == tp {
                                e_pre = x;
                            }
                        }
                        entry.mn[ph] = mn as i8;
                        entry.mx[ph] = mx as i8;
                        entry.e_end[ph] = e_end as i8;
                        entry.e_pre[ph] = e_pre as i8;
                        entry.s1[ph] = s1 as i16;
                        entry.sq[ph] = sq as u16;
                    }
                    entries.push(entry);
                }
            }
            offsets[mid_st + 1] = entries.len() as u16;
        }
        BisSuffixTable { offsets, entries: entries.into_boxed_slice() }
    }

    fn solve_beam_wide(&mut self, sp: &BlockSpec, starts: &[(BState, f32)], beam: f32) {
        let _ts = prof::timer(&prof::T_SOLVE);
        count(&prof::N_SOLVE);
        crate::dump::maybe_dump(sp, starts);
        let nbits = sp.fixed.len();
        debug_assert!(nbits == 26 || nbits == 46);
        let nl = nbits / 2; // layer index where the block ends
        let sync_len = if sp.sync.is_some() { SYNC_CBS } else { 0 };
        debug_assert_eq!(sp.c.len(), sync_len + nbits * 3 / 2);
        self.nbits = nbits;
        self.sync_len = sync_len;
        self.ends.clear();
        self.cand.clear();
        self.start_rds.clear();
        for slot in 0..RING {
            for &id in &self.touched[slot] {
                self.cell[slot][id as usize].score = NEG_INF;
            }
            self.touched[slot].clear();
        }
        let rmax = sp.rds_max.min(RDS_OFF - 14);
        let all_free = sp.fixed.iter().all(|&f| f == 2);
        if self.bmask_rmax != rmax {
            for pl in 0..4 {
                for r in 0..128 {
                    let rds = r as i32 - RDS_OFF;
                    let mut m = 0u16;
                    for wi in 0..13 {
                        if rds + W_LO[pl][wi] >= -rmax && rds + W_HI[pl][wi] <= rmax {
                            m |= 1 << wi;
                        }
                    }
                    self.bmask[pl][r] = m;
                }
            }
            self.bmask_rmax = rmax;
        }
        // ---- start states (apply the sync if any) ----
        for (k, (st, sc)) in starts.iter().enumerate() {
            let (mut level, mut rds) = (st.level as i32, st.rds as i32);
            self.start_rds.push((level, rds));
            let mut sc = *sc;
            let (mut prev, mut a, mut fl) = (st.prev, st.a as u32, st.fl as u32);
            if let Some(sync) = &sp.sync {
                self.sync = *sync;
                for t in 0..SYNC_CBS {
                    if sync[t] != 0 {
                        level = -level;
                    }
                    rds += level;
                    sc += level as f32 * sp.c[t];
                }
                prev = sync[SYNC_CBS - 1];
                a = 0;
                fl = 0;
            }
            if rds.abs() > rmax {
                continue;
            }
            self.relax(0, sid(prev, level, a, 0, fl, rds), sc, k as u16, 0, 0);
        }
        for li in 0..nl {
            let slot = li % RING;
            let i = li * 2;
            let pcb = sync_len + li * 3;
            let mut states = std::mem::take(&mut self.layers[li].states);
            let mut back = std::mem::take(&mut self.layers[li].back);
            let mut src = std::mem::take(&mut self.layers[li].src);
            states.clear();
            back.clear();
            src.clear();
            states.extend_from_slice(&self.touched[slot]);
            prof::add(&prof::N_STATES, states.len() as u64);
            prof::add(&prof::N_LAYERS, 1);
            let mut layer_best = f32::NEG_INFINITY;
            for &id in &states {
                let c = self.cell[slot][id as usize];
                let (f, w, s) = Cell::unpack(c.bp);
                back.push((f, w));
                src.push(s);
                layer_best = layer_best.max(c.score);
            }
            let thresh = if beam > 0.0 { layer_best - beam } else { f32::NEG_INFINITY };
            let room = nbits - 2 - i;
            let mut dot = [0f32; NCODES];
            for (ci, code) in CODES.iter().enumerate() {
                if pcb + code.len <= sp.c.len() {
                    let mut lv = 1f32;
                    let mut acc = 0f32;
                    for k in 0..code.len {
                        if code.c[k] != 0 {
                            lv = -lv;
                        }
                        acc += lv * sp.c[pcb + k];
                    }
                    dot[ci] = acc;
                }
            }
            let fits = |bits: u8, n: usize, skip_last: bool| -> bool {
                let m = if skip_last { n - 1 } else { n };
                for k in 0..m {
                    let f = sp.fixed[i + k];
                    if f != 2 && f != (bits >> (n - 1 - k)) & 1 {
                        return false;
                    }
                }
                true
            };
            let mut wfit = WFIT_FREE[room];
            if !all_free {
                wfit = 0;
                for (wi, w) in WORDS.iter().enumerate() {
                    if w.n <= room && fits(w.bits, w.n, false) {
                        wfit |= 1 << wi;
                    }
                }
            }
            let mut wdelta = [[0f32; 13]; 4];
            for pl in 0..4 {
                let lf = if pl % 2 == 0 { 1f32 } else { -1f32 };
                let prev = pl / 2;
                for wi in 0..13 {
                    wdelta[pl][wi] = lf * dot[W_CODE[prev][wi] as usize];
                }
            }
            let mut dmask = DMASK_FREE[room];
            if !all_free {
                dmask = 0;
                for (di, d) in DCW.iter().enumerate() {
                    if d.n == room + 2 && fits(d.bits, d.n, true) {
                        dmask |= 1 << di;
                    }
                }
            }
            for (idx, &id) in states.iter().enumerate() {
                let sc = self.cell[slot][id as usize].score;
                if sc < thresh {
                    continue;
                }
                let prev = (id & 1) as u8;
                let level: i32 = if (id >> 1) & 1 == 1 { -1 } else { 1 };
                let a = (id >> 2) & 3;
                let need = (id >> 4) & 1;
                let fl = (id >> 5) & 3;
                let lv = ((id >> 1) & 1) as usize;
                let rds = ((id >> 7) as i32) - RDS_OFF;
                let lf = level as f32;
                let pl = (prev as usize) * 2 + lv;
                // ---- words ending at the DC bit ----
                let mut dm = dmask;
                while dm != 0 {
                    let di = dm.trailing_zeros() as usize;
                    dm &= dm - 1;
                    let d = &DCW[di];
                    let two = d.n == 2;
                    let ca = if d.a == C11 { C11 + prev as usize } else { d.a };
                    let cb = if d.b == C11 { C11 + prev as usize } else { d.b };
                    let (ka, kb) = (&CODES[ca], &CODES[cb]);
                    if need == 1 && !(ka.s010 && kb.s010) {
                        continue;
                    }
                    if a == 3 && (ka.s010 || kb.s010) {
                        continue;
                    }
                    if fl == 1 && !two {
                        continue;
                    }
                    let (ea, eb) = (rds + level * ka.end, rds + level * kb.end);
                    if sp.sig * (ea + eb) < 2 * sp.gm {
                        continue;
                    }
                    let (pa, pb) = (rds + level * ka.pre, rds + level * kb.pre);
                    let ok = match sp.m2_in {
                        Some(m2) => [ea, eb, pa, pb].iter().all(|&e| (m2 - e).abs() - e.abs() >= sp.emargin),
                        None => [ea, eb, pa, pb].iter().all(|&e| sp.sig * e >= sp.gs),
                    };
                    if !ok {
                        continue;
                    }
                    let (lo, hi) = if level > 0 { (rds + ka.lo, rds + ka.hi) } else { (rds - ka.hi, rds - ka.lo) };
                    if lo < -rmax || hi > rmax {
                        continue;
                    }
                    if let Some((side, bound)) = sp.cap {
                        if (if side > 0 { hi } else { -lo }) > bound {
                            continue;
                        }
                    }
                    let nlevel = if ka.flip { -level } else { level };
                    if let Some(el) = sp.end_level {
                        if nlevel != el {
                            continue;
                        }
                    }
                    let (na, nfl) = if two {
                        (if a == 2 { 3 } else { 1 }, if prev == 1 { 2 } else { 0 })
                    } else {
                        (0, (d.n == 6) as u32)
                    };
                    let st = BState {
                        prev: ka.last,
                        level: nlevel as i8,
                        a: na as u8,
                        fl: nfl as u8,
                        rds: ea as i16,
                        m2: (ea + eb) as i16,
                    };
                    if let Some(req) = &sp.end_req {
                        if *req != st {
                            continue;
                        }
                    }
                    self.cand.push((
                        st.pack(),
                        EndInfo {
                            st,
                            score: sc + lf * dot[ca],
                            from_layer: li as u16,
                            from_idx: idx as u16,
                            dcw: di as u8,
                        },
                    ));
                }
                // ---- regular words ----
                // The class mask applied every (need, a, fl, prev) rule, the RDS bound table
                // did the in-word bound check, so the fast path only builds the successor.
                let mut m = CLASSMASK[(id & 0x7f) as usize] & wfit & self.bmask[pl][(id >> 7) as usize];
                if let Some((side, bound)) = sp.cap {
                    while m != 0 {
                        let wi = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let lo = rds + W_LO[pl][wi];
                        let hi = rds + W_HI[pl][wi];
                        if (if side > 0 { hi } else { -lo }) > bound {
                            continue;
                        }
                        let nr = (id >> 7) as i32 + W_END[pl][wi];
                        let nid = W_BASE[pl][a as usize][wi] | ((nr as u32) << 7);
                        self.relax_fast(
                            (li + WORDS[wi].n / 2) % RING,
                            nid,
                            sc + wdelta[pl][wi],
                            idx as u16,
                            wi as u8,
                            li as u8,
                        );
                    }
                } else {
                    while m != 0 {
                        let wi = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let nr = (id >> 7) as i32 + W_END[pl][wi];
                        let nid = W_BASE[pl][a as usize][wi] | ((nr as u32) << 7);
                        self.relax_fast(
                            (li + WORDS[wi].n / 2) % RING,
                            nid,
                            sc + wdelta[pl][wi],
                            idx as u16,
                            wi as u8,
                            li as u8,
                        );
                    }
                }
            }
            for &id in &self.touched[slot] {
                self.cell[slot][id as usize].score = NEG_INF;
            }
            self.touched[slot].clear();
            self.layers[li].states = states;
            self.layers[li].back = back;
            self.layers[li].src = src;
        }
        // ---- best candidate per end state ----
        prof::add(&prof::N_CAND, self.cand.len() as u64);
        self.cand.sort_unstable_by(|x, y| x.0.cmp(&y.0).then(y.1.score.partial_cmp(&x.1.score).unwrap()));
        let mut last = u32::MAX;
        for (key, e) in &self.cand {
            if *key != last {
                self.ends.push(*e);
                last = *key;
            }
        }
    }

    /// Reconstruct the best path into `self.ends[e]` (allocates a fresh track).
    pub fn path(&self, e: usize) -> PathInfo {
        let mut p = PathInfo::new();
        self.path_into(e, &mut p);
        p
    }

    /// Reconstruct the best path of `self.ends[e]` into `out`, reusing its buffers.
    pub fn path_into(&self, e: usize, out: &mut PathInfo) {
        let end = &self.ends[e];
        // collect (layer, idx-in-layer, word) backwards
        let mut words = [(0u8, 0u16, 0u8); MAXL + 1]; // (start layer, idx, word id (16+ = dc))
        let mut nw = 0usize;
        let (mut li, mut idx) = (end.from_layer as usize, end.from_idx as usize);
        words[nw] = (li as u8, idx as u16, 16 + end.dcw);
        nw += 1;
        while li > 0 {
            let l = &self.layers[li];
            let (f, w) = l.back[idx];
            let s = l.src[idx] as usize;
            words[nw] = (s as u8, f, w);
            nw += 1;
            li = s;
            idx = f as usize;
        }
        let start = self.layers[0].back[idx].0 as usize;
        let mut bits: u64 = 0;
        out.track.clear();
        let (mut level, mut rds) = self.start_rds[start];
        for t in 0..self.sync_len {
            if self.sync[t] != 0 {
                level = -level;
            }
            rds += level;
            out.track.push(rds);
        }
        let mut alt = [0i32; 12];
        let mut alt_len = 0;
        for i in (0..nw).rev() {
            let (wl, widx, word) = words[i];
            let id = self.layers[wl as usize].states[widx as usize];
            let prev = (id & 1) as usize;
            debug_assert_eq!(if (id >> 1) & 1 == 1 { -1 } else { 1 }, level);
            debug_assert_eq!(((id >> 7) as i32) - RDS_OFF, rds);
            let (wb, n, ca, cb) = if word >= 16 {
                let d = &DCW[(word - 16) as usize];
                (
                    d.bits,
                    d.n,
                    if d.a == C11 { C11 + prev } else { d.a },
                    Some(if d.b == C11 { C11 + prev } else { d.b }),
                )
            } else {
                let w = &WORDS[word as usize];
                (w.bits, w.n, if w.code == C11 { C11 + prev } else { w.code }, None)
            };
            bits = (bits << n) | wb as u64;
            if let Some(cb) = cb {
                let kb = &CODES[cb];
                let (mut lv, mut r2) = (level, rds);
                for t in 0..kb.len {
                    if kb.c[t] != 0 {
                        lv = -lv;
                    }
                    r2 += lv;
                    alt[t] = r2;
                }
                alt_len = kb.len;
            }
            let k = &CODES[ca];
            for t in 0..k.len {
                if k.c[t] != 0 {
                    level = -level;
                }
                rds += level;
                out.track.push(rds);
            }
        }
        out.start = start;
        out.nbits = self.nbits;
        out.bits = bits;
        out.alt_len = alt_len;
        out.alt = alt;
    }
}

/// Exact robustness test of the decision that precedes a block.
/// `m2`: twice its mirror point; `track`: planned RDS over the block's 69 cbs.
/// Returns a bit mask: bit (crit + 4*placeholder) set = the drive would NOT
/// strictly prefer the planned branch under that variant.
pub fn fail_mask(m2: i32, p: &PathInfo) -> u8 {
    let n = p.track.len();
    debug_assert_eq!(n, BLOCK_CBS);
    let dc_bit = (p.bits & 1) as u8;
    let m2 = m2 as i64;
    let mut mask = 0u8;
    let mut e = [0i32; BLOCK_CBS];
    for ph in 0..2u8 {
        e.copy_from_slice(&p.track);
        if ph != dc_bit {
            e[n - p.alt_len..].copy_from_slice(&p.alt[..p.alt_len]);
        }
        // peak and sum-of-squares of both signs from min/max/sum/sumsq:
        //   sq_b = sum (m2-x)^2 = sq_a - 2*m2*sum_x + n*m2^2
        //   peak_b = max |m2-x| = max(|m2-min|, |m2-max|)
        let (mut mn, mut mx) = (i32::MAX, i32::MIN);
        let mut s1 = 0i64;
        let mut sq_a = 0i64;
        for &x in e.iter() {
            if x < mn {
                mn = x;
            }
            if x > mx {
                mx = x;
            }
            let x = x as i64;
            s1 += x;
            sq_a += x * x;
        }
        let pk_a = (mn as i64).abs().max((mx as i64).abs());
        let pk_b = (m2 - mn as i64).abs().max((m2 - mx as i64).abs());
        let sq_b = sq_a - 2 * m2 * s1 + n as i64 * m2 * m2;
        let (e_end, e_pre) = (e[n - 1], e[n - 4]);
        let end = ((e_end as i64).abs(), (m2 - e_end as i64).abs());
        let pre = ((e_pre as i64).abs(), (m2 - e_pre as i64).abs());
        if end.0 >= end.1 {
            mask |= 1 << (4 * ph);
        }
        if pre.0 >= pre.1 {
            mask |= 1 << (1 + 4 * ph);
        }
        if pk_a >= pk_b {
            mask |= 1 << (2 + 4 * ph);
        }
        if sq_a >= sq_b {
            mask |= 1 << (3 + 4 * ph);
        }
    }
    mask
}
