//! Exact trellis over ONE DC control block (46 modulator bits = 69 channel
//! bits; block 0 of a frame = sync + 26 bits), from a set of start states to
//! every reachable end state.  Rules are derived in rayink/ref/trellis.py.

use crate::consts::*;
use crate::prof::{self, count};
use crate::trellis::{CLASSMASK, CODES, DCW, DMASK_FREE, NCODES, WFIT_FREE, WORDS, W_BASE, W_CODE, W_END, W_HI, W_LO, C11};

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
        self.solve_beam(sp, starts, sp.beam);
        if self.ends.is_empty() && sp.beam > 0.0 {
            self.solve_beam(sp, starts, 0.0);
        }
    }

    fn solve_beam(&mut self, sp: &BlockSpec, starts: &[(BState, f32)], beam: f32) {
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
