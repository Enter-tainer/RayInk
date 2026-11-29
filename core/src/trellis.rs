//! 17PP code tables shared by the solvers, and the exact Viterbi design of one whole
//! recording frame (port of rayink/ref/trellis.py; see that file for the rules).
//!
//! The frame solver is the reference the per-block solver (block.rs, plan.rs) is
//! compared against; the generator itself uses the per-block version.

use crate::consts::*;

// ---------------------------------------------------------------- codes ----
#[derive(Clone, Copy)]
pub struct Code {
    pub len: usize, // channel bits
    pub c: [u8; 12],
    pub end: i32,   // RDS change (level +1 at start)
    pub pre: i32,   // RDS change up to 3 cbs before the end
    pub lo: i32,    // min partial sum
    pub hi: i32,    // max partial sum
    pub flip: bool, // odd number of transitions
    pub last: u8,
    pub s010: bool,
}

const fn mk(bits: &[u8]) -> Code {
    let mut c = [0u8; 12];
    let (mut end, mut pre, mut lo, mut hi, mut lv) = (0i32, 0i32, 0i32, 0i32, 1i32);
    let mut k = 0;
    while k < bits.len() {
        c[k] = bits[k];
        if bits[k] != 0 {
            lv = -lv;
        }
        end += lv;
        if end < lo {
            lo = end;
        }
        if end > hi {
            hi = end;
        }
        if k + 4 == bits.len() {
            pre = end;
        }
        k += 1;
    }
    Code {
        len: bits.len(),
        c,
        end,
        pre,
        lo,
        hi,
        flip: lv < 0,
        last: bits[bits.len() - 1],
        s010: bits[0] == 0 && bits[1] == 1,
    }
}

pub const NCODES: usize = 16;
pub const CODES: [Code; NCODES] = [
    mk(&[0, 1, 0]),                            // 0  "01"
    mk(&[0, 0, 1]),                            // 1  "10"
    mk(&[1, 0, 1]),                            // 2  "11" after 0
    mk(&[0, 0, 0]),                            // 3  "11" after 1
    mk(&[0, 0, 0, 1, 0, 0]),                   // 4  0001
    mk(&[0, 1, 0, 0, 0, 0]),                   // 5  0010
    mk(&[0, 1, 0, 1, 0, 0]),                   // 6  0011
    mk(&[0, 1, 0, 1, 0, 0, 0, 0, 0]),          // 7  000000
    mk(&[0, 1, 0, 1, 0, 0, 1, 0, 0]),          // 8  000001
    mk(&[0, 0, 0, 1, 0, 0, 0, 0, 0]),          // 9  000010
    mk(&[0, 0, 0, 1, 0, 0, 1, 0, 0]),          // 10 000011
    mk(&[0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0]), // 11 00000000
    mk(&[0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0]), // 12 00001000
    mk(&[0, 0, 1, 0, 0, 0, 0, 0, 0]),          // 13 110111 (substitution)
    mk(&[0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0]), // 14 000000 + 01
    mk(&[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0]), // 15 000010 + 01
];
pub const C11: usize = 2; // context dependent: 2 after a 0, 3 after a 1

/// regular words: (data bits, bit count, code id, starts with "00")
pub(crate) struct Word {
    pub(crate) bits: u8,
    pub(crate) n: usize,
    pub(crate) code: usize,
    pub(crate) s00: bool,
}
pub(crate) const WORDS: [Word; 13] = [
    Word { bits: 0b01, n: 2, code: 0, s00: false },
    Word { bits: 0b10, n: 2, code: 1, s00: false },
    Word { bits: 0b11, n: 2, code: C11, s00: false },
    Word { bits: 0b0001, n: 4, code: 4, s00: true },
    Word { bits: 0b0010, n: 4, code: 5, s00: true },
    Word { bits: 0b0011, n: 4, code: 6, s00: true },
    Word { bits: 0b000000, n: 6, code: 7, s00: true },
    Word { bits: 0b000001, n: 6, code: 8, s00: true },
    Word { bits: 0b000010, n: 6, code: 9, s00: true },
    Word { bits: 0b000011, n: 6, code: 10, s00: true },
    Word { bits: 0b00000000, n: 8, code: 11, s00: true },
    Word { bits: 0b00001000, n: 8, code: 12, s00: true },
    Word { bits: 0b110111, n: 6, code: 13, s00: false },
];
pub(crate) const W_SUB: usize = 12;

// ---- tables for the block solver's inner loop (block.rs) -------------------
// The class of a DP state (prev, level, a, need, fl) decides which words are
// legal and what the successor's non-RDS bits are.  Both are layer- and
// RDS-independent, so they are constant tables; the block solver then only
// adds the RDS offset and checks the bounds per transition.

#[inline]
const fn w_code(prev: usize, wi: usize) -> usize {
    if WORDS[wi].code == C11 {
        C11 + prev
    } else {
        WORDS[wi].code
    }
}

/// words legal for a state class (bit wi set = word wi may be used)
pub(crate) const CLASSMASK: [u16; 128] = build_classmask();

const fn build_classmask() -> [u16; 128] {
    let mut t = [0u16; 128];
    let mut c = 0;
    while c < 128 {
        let prev = c & 1;
        let a = (c >> 2) & 3;
        let need = (c >> 4) & 1;
        let fl = (c >> 5) & 3;
        let mut m = 0u16;
        let mut wi = 0;
        while wi < 13 {
            let w = &WORDS[wi];
            let k = &CODES[w_code(prev, wi)];
            let ok = (need == 0 || k.s010)
                && (a != 3 || !k.s010)
                && (fl != 1 || !w.s00)
                && (fl != 2 || wi != 2)
                && (a != 2 || wi != W_SUB);
            if ok {
                m |= 1 << wi;
            }
            wi += 1;
        }
        t[c] = m;
        c += 1;
    }
    t
}

/// [prev][word]: code id after resolving the context-dependent "11" code
pub(crate) const W_CODE: [[u8; 13]; 2] = build_w_code();

const fn build_w_code() -> [[u8; 13]; 2] {
    let mut t = [[0u8; 13]; 2];
    let mut prev = 0;
    while prev < 2 {
        let mut wi = 0;
        while wi < 13 {
            t[prev][wi] = w_code(prev, wi) as u8;
            wi += 1;
        }
        prev += 1;
    }
    t
}

/// [prev*2 + level][word]: RDS change bounds inside the word (level 0 = +1, 1 = -1)
pub(crate) const W_LO: [[i32; 13]; 4] = build_w_bounds(false);
pub(crate) const W_HI: [[i32; 13]; 4] = build_w_bounds(true);
pub(crate) const W_END: [[i32; 13]; 4] = build_w_end();
/// [prev*2 + level][a][word]: non-RDS bits of the successor state
pub(crate) const W_BASE: [[[u32; 13]; 4]; 4] = build_w_base();

/// words that fit a layer with `room` free bits left when the block has no fixed bits
pub(crate) const WFIT_FREE: [u16; 46] = build_wfit_free();
/// DC words that end exactly at this layer when the block has no fixed bits
pub(crate) const DMASK_FREE: [u16; 46] = build_dmask_free();

const fn build_wfit_free() -> [u16; 46] {
    let mut t = [0u16; 46];
    let mut r = 0;
    while r < 46 {
        let mut m = 0u16;
        let mut wi = 0;
        while wi < 13 {
            if WORDS[wi].n <= r {
                m |= 1 << wi;
            }
            wi += 1;
        }
        t[r] = m;
        r += 1;
    }
    t
}

const fn build_dmask_free() -> [u16; 46] {
    let mut t = [0u16; 46];
    let mut r = 0;
    while r < 46 {
        let mut m = 0u16;
        let mut di = 0;
        while di < 12 {
            if DCW[di].n == r + 2 {
                m |= 1 << di;
            }
            di += 1;
        }
        t[r] = m;
        r += 1;
    }
    t
}

const fn build_w_bounds(hi: bool) -> [[i32; 13]; 4] {
    let mut t = [[0i32; 13]; 4];
    let mut pl = 0;
    while pl < 4 {
        let prev = pl / 2;
        let lv = pl % 2;
        let mut wi = 0;
        while wi < 13 {
            let k = &CODES[w_code(prev, wi)];
            let v = if hi {
                if lv == 0 {
                    k.hi
                } else {
                    -k.lo
                }
            } else if lv == 0 {
                k.lo
            } else {
                -k.hi
            };
            t[pl][wi] = v;
            wi += 1;
        }
        pl += 1;
    }
    t
}

const fn build_w_end() -> [[i32; 13]; 4] {
    let mut t = [[0i32; 13]; 4];
    let mut pl = 0;
    while pl < 4 {
        let prev = pl / 2;
        let lv = pl % 2;
        let mut wi = 0;
        while wi < 13 {
            let k = &CODES[w_code(prev, wi)];
            t[pl][wi] = if lv == 0 { k.end } else { -k.end };
            wi += 1;
        }
        pl += 1;
    }
    t
}

const fn build_w_base() -> [[[u32; 13]; 4]; 4] {
    let mut t = [[[0u32; 13]; 4]; 4];
    let mut pl = 0;
    while pl < 4 {
        let prev = pl / 2;
        let lv = pl % 2;
        let mut a = 0;
        while a < 4 {
            let mut wi = 0;
            while wi < 13 {
                let k = &CODES[w_code(prev, wi)];
                let na = match wi {
                    2 => {
                        if a == 2 {
                            3
                        } else {
                            1
                        }
                    }
                    0 => {
                        if a == 1 || a == 3 {
                            2
                        } else {
                            0
                        }
                    }
                    _ => 0,
                } as u32;
                let nneg = (lv ^ k.flip as usize) as u32;
                let nneed = (wi == W_SUB) as u32;
                let nfl = (wi == 6 || wi == 8) as u32;
                t[pl][a][wi] = k.last as u32 | (nneg << 1) | (na << 2) | (nneed << 4) | (nfl << 5);
                wi += 1;
            }
            a += 1;
        }
        pl += 1;
    }
    t
}

/// words that end exactly at a DC bit: (bits, n, planned code, alternative code)
pub(crate) struct DcWord {
    pub(crate) bits: u8,
    pub(crate) n: usize,
    pub(crate) a: usize,
    pub(crate) b: usize,
}
pub(crate) const DCW: [DcWord; 12] = [
    DcWord { bits: 0b10, n: 2, a: 1, b: C11 },
    DcWord { bits: 0b11, n: 2, a: C11, b: 1 },
    DcWord { bits: 0b0010, n: 4, a: 5, b: 6 },
    DcWord { bits: 0b0011, n: 4, a: 6, b: 5 },
    DcWord { bits: 0b000010, n: 6, a: 9, b: 10 },
    DcWord { bits: 0b000011, n: 6, a: 10, b: 9 },
    DcWord { bits: 0b000000, n: 6, a: 7, b: 8 },
    DcWord { bits: 0b000001, n: 6, a: 8, b: 7 },
    DcWord { bits: 0b00000000, n: 8, a: 11, b: 14 },
    DcWord { bits: 0b00000001, n: 8, a: 14, b: 11 },
    DcWord { bits: 0b00001000, n: 8, a: 12, b: 15 },
    DcWord { bits: 0b00001001, n: 8, a: 15, b: 12 },
];

// ---------------------------------------------------------------- state ----
// id bits: prev(1) | level(1) | a(2) | need010(1) | fl(2) | rds(7)
const RDS_OFF: i32 = 64;
const NSTATE: usize = 1 << 14;

#[inline]
fn sid(prev: u8, level: i32, a: u32, need: u32, fl: u32, rds: i32) -> u32 {
    (prev as u32) | (((level < 0) as u32) << 1) | (a << 2) | (need << 4) | (fl << 5) | (((rds + RDS_OFF) as u32) << 7)
}

#[derive(Clone, Debug)]
pub struct Params {
    /// minimum sigma*m at every DC point (m = mirror point); >= 1
    pub g_m: i32,
    /// minimum sigma*RDS at the evaluation points of the previous decision
    pub g_s: i32,
    /// |RDS| bound at every channel bit of the designed part
    pub rds_max: i32,
    /// sign of the mirror point at DC 0 of the frame
    pub sigma0: i32,
    /// required (level, rds) at the end of the frame
    pub end_state: Option<(i32, i32)>,
    /// beam width in score units (0 = exact)
    pub beam: f32,
    /// per DC block overrides: minimum sigma*m (0 = use g_m)
    pub gm_block: [i32; DC_PER_FRAME],
    /// per DC block: bound on sigma_{j-1}*RDS inside block j (0 = use rds_max)
    pub cap_block: [i32; DC_PER_FRAME],
    /// canonical block boundaries: if canon_m2 != 0 every DC word must have
    /// sigma*(2*mirror) == canon_m2, sigma*RDS_after == canon_e, clean parser flags
    /// and (if level_req[j] != 0) the given level after the word.
    pub canon_m2: i32,
    pub canon_e: i32,
    pub level_req: [i8; DC_PER_FRAME],
}

impl Default for Params {
    fn default() -> Self {
        Params {
            g_m: 2,
            g_s: 0,
            rds_max: 12,
            sigma0: 1,
            end_state: None,
            beam: 0.0,
            gm_block: [0; DC_PER_FRAME],
            cap_block: [0; DC_PER_FRAME],
            canon_m2: 0,
            canon_e: 0,
            level_req: [0; DC_PER_FRAME],
        }
    }
}

pub struct Design {
    pub bits: [u8; FRAME_IN_BITS],
    pub score: f32,
    /// (prev, level, rds) after the last channel bit of the frame
    pub end: (u8, i32, i32),
    /// planned RDS after every channel bit of the frame (1932)
    pub rds: Vec<i32>,
    /// per DC bit: twice the mirror point, and the (len, RDS track) of the alternative code
    pub m2: [i32; DC_PER_FRAME],
    pub alt: [(usize, [i32; 12]); DC_PER_FRAME],
}

struct Layer {
    states: Vec<u32>,
    back: Vec<(u32, u8)>, // (previous state, word id: 0..12 regular, 16.. DC word)
}

pub struct Trellis {
    score: Vec<Vec<f32>>, // ring of dense score arrays
    bp: Vec<Vec<(u32, u8)>>,
    touched: Vec<Vec<u32>>,
    layers: Vec<Layer>,
}

const RING: usize = 8;
const NLAYER: usize = FRAME_IN_BITS / 2 + 1;

impl Trellis {
    pub fn new() -> Trellis {
        Trellis {
            score: (0..RING).map(|_| vec![f32::NEG_INFINITY; NSTATE]).collect(),
            bp: (0..RING).map(|_| vec![(0u32, 0u8); NSTATE]).collect(),
            touched: (0..RING).map(|_| Vec::with_capacity(512)).collect(),
            layers: (0..NLAYER).map(|_| Layer { states: Vec::new(), back: Vec::new() }).collect(),
        }
    }

    #[inline]
    fn relax(&mut self, slot: usize, id: u32, sc: f32, from: u32, word: u8) {
        let s = &mut self.score[slot][id as usize];
        if sc > *s {
            if *s == f32::NEG_INFINITY {
                self.touched[slot].push(id);
            }
            *s = sc;
            self.bp[slot][id as usize] = (from, word);
        }
    }

    /// c: 1932 target weights; start = (prev, level, rds) BEFORE the sync;
    /// fixed: per stream bit, 0/1 = fixed value, 2 = free.
    pub fn design(
        &mut self,
        c: &[f32],
        frame_no: usize,
        start: (u8, i32, i32),
        fixed: &[u8; FRAME_IN_BITS],
        p: &Params,
    ) -> Option<Design> {
        debug_assert_eq!(c.len(), FRAME_CBS);
        for slot in 0..RING {
            for &id in &self.touched[slot] {
                self.score[slot][id as usize] = f32::NEG_INFINITY;
            }
            self.touched[slot].clear();
        }
        // ---- sync (fixed channel bits) ----
        let sync = sync_bits(frame_no, false);
        let (mut level, mut rds) = (start.1, start.2);
        let mut sc0 = 0f32;
        let mut rds_sync = [0i32; SYNC_CBS];
        for k in 0..SYNC_CBS {
            if sync[k] != 0 {
                level = -level;
            }
            rds += level;
            rds_sync[k] = rds;
            sc0 += level as f32 * c[k];
        }
        if rds.abs() >= RDS_OFF - 13 {
            return None;
        }
        self.relax(0, sid(sync[SYNC_CBS - 1], level, 0, 0, 0, rds), sc0, 0, 0);

        let rmax = p.rds_max.min(RDS_OFF - 13);
        for li in 0..NLAYER - 1 {
            let slot = li % RING;
            let i = li * 2;
            let pcb = SYNC_CBS + li * 3;
            // finalize this layer
            let mut states = std::mem::take(&mut self.layers[li].states);
            let mut back = std::mem::take(&mut self.layers[li].back);
            states.clear();
            back.clear();
            states.extend_from_slice(&self.touched[slot]);
            states.sort_unstable();
            let mut best = f32::NEG_INFINITY;
            for &id in &states {
                back.push(self.bp[slot][id as usize]);
                best = best.max(self.score[slot][id as usize]);
            }
            // geometry of this position
            let j = if i < 25 { 0 } else { (i - 25) / 46 + 1 }; // index of the next DC bit (>= i)
            let j = if i + 1 > dc_pos(j.min(DC_PER_FRAME - 1)) { j + 1 } else { j };
            debug_assert!(j < DC_PER_FRAME);
            let q = dc_pos(j);
            let room = q - 1 - i; // bits before the DC pair
            let sig = if j % 2 == 0 { p.sigma0 } else { -p.sigma0 };
            let gm = if p.gm_block[j] != 0 { p.gm_block[j] } else { p.g_m };
            // inside block j the previous decision's sign is -sig
            let cap_prev = if p.cap_block[j] != 0 { p.cap_block[j] } else { rmax };
            // dot products of every code with the target at this position
            let mut dot = [0f32; NCODES];
            for (ci, code) in CODES.iter().enumerate() {
                if pcb + code.len <= FRAME_CBS {
                    let mut lv = 1f32;
                    let mut acc = 0f32;
                    for k in 0..code.len {
                        if code.c[k] != 0 {
                            lv = -lv;
                        }
                        acc += lv * c[pcb + k];
                    }
                    dot[ci] = acc;
                }
            }
            // which words are compatible with fixed bits
            let fits = |bits: u8, n: usize, skip_last: bool| -> bool {
                let m = if skip_last { n - 1 } else { n };
                for k in 0..m {
                    let f = fixed[i + k];
                    if f != 2 && f != (bits >> (n - 1 - k)) & 1 {
                        return false;
                    }
                }
                true
            };
            let mut wfit = [false; 13];
            for (wi, w) in WORDS.iter().enumerate() {
                wfit[wi] = w.n <= room && fits(w.bits, w.n, false);
            }
            let mut dfit = [false; 12];
            for (di, d) in DCW.iter().enumerate() {
                dfit[di] = d.n == room + 2 && fits(d.bits, d.n, true);
            }
            let last_dc = j == DC_PER_FRAME - 1;

            for (idx, &id) in states.iter().enumerate() {
                let _ = idx;
                let sc = self.score[slot][id as usize];
                if p.beam > 0.0 && sc < best - p.beam {
                    continue;
                }
                let prev = (id & 1) as u8;
                let level: i32 = if (id >> 1) & 1 == 1 { -1 } else { 1 };
                let a = (id >> 2) & 3;
                let need = (id >> 4) & 1;
                let fl = (id >> 5) & 3;
                let rds = ((id >> 7) as i32) - RDS_OFF;
                let lf = level as f32;
                // ---- DC words ----
                for (di, d) in DCW.iter().enumerate() {
                    if !dfit[di] {
                        continue;
                    }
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
                    if sig * (ea + eb) < 2 * gm {
                        continue;
                    }
                    let (pa, pb) = (rds + level * ka.pre, rds + level * kb.pre);
                    if sig * ea < p.g_s || sig * eb < p.g_s || sig * pa < p.g_s || sig * pb < p.g_s {
                        continue;
                    }
                    // RDS bounds inside the word (planned branch)
                    let (lo, hi) = if level > 0 { (rds + ka.lo, rds + ka.hi) } else { (rds - ka.hi, rds - ka.lo) };
                    if lo < -rmax || hi > rmax || (-sig) * (if sig > 0 { lo } else { hi }) > cap_prev {
                        continue;
                    }
                    let nlevel = if ka.flip { -level } else { level };
                    if p.canon_m2 != 0 {
                        if two || d.n == 6 || sig * (ea + eb) != p.canon_m2 || sig * ea != p.canon_e {
                            continue;
                        }
                        if p.level_req[j] != 0 && nlevel != p.level_req[j] as i32 {
                            continue;
                        }
                    }
                    if last_dc {
                        if let Some((el, er)) = p.end_state {
                            if nlevel != el || ea != er {
                                continue;
                            }
                        }
                    }
                    let (na, nfl) = if two {
                        (if a == 2 { 3 } else { 1 }, if prev == 1 { 2 } else { 0 })
                    } else {
                        (0, (d.n == 6) as u32)
                    };
                    let nid = sid(ka.last, nlevel, na, 0, nfl, ea);
                    self.relax((li + d.n / 2) % RING, nid, sc + lf * dot[ca], id, 16 + di as u8);
                }
                // ---- regular words ----
                for (wi, w) in WORDS.iter().enumerate() {
                    if !wfit[wi] {
                        continue;
                    }
                    let ci = if w.code == C11 { C11 + prev as usize } else { w.code };
                    let k = &CODES[ci];
                    if need == 1 && !k.s010 {
                        continue;
                    }
                    if a == 3 && k.s010 {
                        continue;
                    }
                    if fl == 1 && w.s00 {
                        continue;
                    }
                    if fl == 2 && wi == 2 {
                        continue;
                    }
                    // "11","01" + substitution word: the modulator would already have
                    // substituted at the first "11" (its look-ahead sees 11 01 11 + 010...)
                    if a == 2 && wi == W_SUB {
                        continue;
                    }
                    let (lo, hi) = if level > 0 { (rds + k.lo, rds + k.hi) } else { (rds - k.hi, rds - k.lo) };
                    if lo < -rmax || hi > rmax {
                        continue;
                    }
                    // side of the previous mirror point: (-sig) * RDS <= cap_prev
                    if (-sig) * (if sig > 0 { lo } else { hi }) > cap_prev {
                        continue;
                    }
                    let nlevel = if k.flip { -level } else { level };
                    let na = match wi {
                        2 => {
                            if a == 2 {
                                3
                            } else {
                                1
                            }
                        }
                        0 => {
                            if a == 1 || a == 3 {
                                2
                            } else {
                                0
                            }
                        }
                        _ => 0,
                    };
                    let nneed = (wi == W_SUB) as u32;
                    let nfl = (wi == 6 || wi == 8) as u32; // after 000000 / 000010
                    let nid = sid(k.last, nlevel, na, nneed, nfl, rds + level * k.end);
                    self.relax((li + w.n / 2) % RING, nid, sc + lf * dot[ci], id, wi as u8);
                }
            }
            // release this ring slot
            for &id in &self.touched[slot] {
                self.score[slot][id as usize] = f32::NEG_INFINITY;
            }
            // keep scores of the final layer only; store layer
            self.touched[slot].clear();
            self.layers[li].states = states;
            self.layers[li].back = back;
        }
        // ---- final layer ----
        let li = NLAYER - 1;
        let slot = li % RING;
        let mut bestid = None;
        let mut best = f32::NEG_INFINITY;
        let mut fstates: Vec<u32> = self.touched[slot].clone();
        fstates.sort_unstable();
        for &id in &fstates {
            if (id >> 4) & 1 == 1 {
                continue;
            }
            let s = self.score[slot][id as usize];
            if s > best {
                best = s;
                bestid = Some(id);
            }
        }
        let fback: Vec<(u32, u8)> = fstates.iter().map(|&id| self.bp[slot][id as usize]).collect();
        let bestid = bestid?;
        // ---- traceback ----
        let mut bits = [0u8; FRAME_IN_BITS];
        let mut li_cur = li;
        let mut id = bestid;
        let mut words: Vec<(usize, u8, u32)> = Vec::with_capacity(700); // (layer start, word, state before)
        while li_cur > 0 {
            let (from, word) = if li_cur == li {
                fback[fstates.binary_search(&id).unwrap()]
            } else {
                let l = &self.layers[li_cur];
                l.back[l.states.binary_search(&id).unwrap()]
            };
            let (wb, n) = if word >= 16 {
                let d = &DCW[(word - 16) as usize];
                (d.bits, d.n)
            } else {
                let w = &WORDS[word as usize];
                (w.bits, w.n)
            };
            li_cur -= n / 2;
            for k in 0..n {
                bits[li_cur * 2 + k] = (wb >> (n - 1 - k)) & 1;
            }
            words.push((li_cur, word, from));
            id = from;
        }
        // ---- planned RDS track + mirror info ----
        let mut rdsv = Vec::with_capacity(FRAME_CBS);
        rdsv.extend_from_slice(&rds_sync);
        let mut m2 = [0i32; DC_PER_FRAME];
        let mut alt = [(0usize, [0i32; 12]); DC_PER_FRAME];
        let mut jdc = 0;
        for &(_l0, word, from) in words.iter().rev() {
            let prev = (from & 1) as usize;
            let level: i32 = if (from >> 1) & 1 == 1 { -1 } else { 1 };
            let rds0 = ((from >> 7) as i32) - RDS_OFF;
            let (ca, cb) = if word >= 16 {
                let d = &DCW[(word - 16) as usize];
                (if d.a == C11 { C11 + prev } else { d.a }, Some(if d.b == C11 { C11 + prev } else { d.b }))
            } else {
                let w = &WORDS[word as usize];
                (if w.code == C11 { C11 + prev } else { w.code }, None)
            };
            let k = &CODES[ca];
            let (mut lv, mut r) = (level, rds0);
            for t in 0..k.len {
                if k.c[t] != 0 {
                    lv = -lv;
                }
                r += lv;
                rdsv.push(r);
            }
            if let Some(cb) = cb {
                let kb = &CODES[cb];
                let (mut lv, mut r2) = (level, rds0);
                let mut tr = [0i32; 12];
                for t in 0..kb.len {
                    if kb.c[t] != 0 {
                        lv = -lv;
                    }
                    r2 += lv;
                    tr[t] = r2;
                }
                m2[jdc] = r + r2;
                alt[jdc] = (kb.len, tr);
                jdc += 1;
            }
        }
        debug_assert_eq!(rdsv.len(), FRAME_CBS);
        debug_assert_eq!(jdc, DC_PER_FRAME);
        let end = ((bestid & 1) as u8, if (bestid >> 1) & 1 == 1 { -1 } else { 1 }, ((bestid >> 7) as i32) - RDS_OFF);
        Some(Design { bits, score: best, end, rds: rdsv, m2, alt })
    }
}
