//! 17PP modulator with drive-side greedy DC control (port of rayink/ref/pp17.py).

use crate::consts::*;
use crate::trellis::CODES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChanState {
    pub level: i8,
    pub rds: i32,
    pub prev: u8,
    pub term: bool,
}

impl Default for ChanState {
    fn default() -> Self {
        ChanState { level: 1, rds: 0, prev: 0, term: false }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Criterion {
    End,
    Pre,
    Peak,
    SumSq,
}

#[derive(Clone, Copy, Debug)]
pub struct Strategy {
    pub crit: Criterion,
    pub placeholder: u8,
    pub tie: u8,
}

impl Default for Strategy {
    fn default() -> Self {
        Strategy { crit: Criterion::End, placeholder: 0, tie: 0 }
    }
}

impl Strategy {
    pub fn from_code(code: u32) -> Strategy {
        // code = crit + 4*placeholder + 8*tie
        let crit = match code & 3 {
            0 => Criterion::End,
            1 => Criterion::Pre,
            2 => Criterion::Peak,
            _ => Criterion::SumSq,
        };
        Strategy { crit, placeholder: ((code >> 2) & 1) as u8, tie: ((code >> 3) & 1) as u8 }
    }
    fn score(&self, track: &[i32]) -> i64 {
        let n = track.len();
        if n < 4 {
            return 0;
        }
        let w = &track[n.saturating_sub(BLOCK_CBS)..];
        match self.crit {
            Criterion::End => track[n - 1].abs() as i64,
            Criterion::Pre => track[n - 4].abs() as i64,
            Criterion::Peak => w.iter().map(|x| x.abs() as i64).max().unwrap(),
            Criterion::SumSq => w.iter().map(|&x| (x as i64) * (x as i64)).sum(),
        }
    }
}

pub enum Seg {
    /// 1268 modulator input bits of one frame (DC slots included) + frame number
    Frame { bits: Box<[u8; FRAME_IN_BITS]>, no: usize },
    /// raw channel bits (linking areas)
    Raw(Vec<u8>),
}

pub fn frame_bits(row: &[u8]) -> Box<[u8; FRAME_IN_BITS]> {
    let mut out = Box::new([0u8; FRAME_IN_BITS]);
    for d in 0..FRAME_DATA_BITS {
        out[stream_of_data(d)] = (row[d >> 3] >> (7 - (d & 7))) & 1;
    }
    out
}

pub fn frame_row(bits: &[u8; FRAME_IN_BITS]) -> [u8; FRAME_BYTES] {
    let mut row = [0u8; FRAME_BYTES];
    for d in 0..FRAME_DATA_BITS {
        row[d >> 3] |= bits[stream_of_data(d)] << (7 - (d & 7));
    }
    row
}

#[inline]
fn next_starts_010(b: &[u8], i: usize) -> bool {
    let n = b.len();
    if i >= n {
        return false;
    }
    if b[i] == 0 && b[i + 1] == 1 {
        return true;
    }
    if b[i] == 1 {
        return false;
    }
    if i + 4 > n {
        return false;
    }
    if b[i + 2] == 1 {
        return true;
    }
    if b[i + 3] == 1 {
        return false;
    }
    if i + 6 > n {
        return true;
    }
    b[i + 4] == 0
}

/// Encode one word starting at even offset i. Returns (code, code len, bits used, terminated).
#[inline]
pub fn encode_word(b: &[u8], i: usize, prev: u8) -> ([u8; 12], usize, usize, bool) {
    let n = b.len();
    let r = n - i;
    let mut c = [0u8; 12];
    let (b0, b1) = (b[i], b[i + 1]);
    if b0 == 0 && b1 == 1 {
        c[1] = 1;
        return (c, 3, 2, false);
    }
    if b0 == 1 && b1 == 0 {
        c[2] = 1;
        return (c, 3, 2, false);
    }
    if b0 == 1 {
        if r >= 6 && b[i + 2] == 0 && b[i + 3] == 1 && b[i + 4] == 1 && b[i + 5] == 1 && next_starts_010(b, i + 6) {
            c[2] = 1;
            return (c, 9, 6, false);
        }
        if prev == 0 {
            c[0] = 1;
            c[2] = 1;
        }
        return (c, 3, 2, false);
    }
    // "00"
    if r >= 4 {
        let (b2, b3) = (b[i + 2], b[i + 3]);
        if b2 == 1 || b3 == 1 {
            // 0001 -> 000100, 0010 -> 010000, 0011 -> 010100
            if b2 == 1 {
                c[1] = 1;
            }
            if b3 == 1 {
                c[3] = 1;
            }
            return (c, 6, 4, false);
        }
        // "0000"
        if r >= 6 {
            let (b4, b5) = (b[i + 4], b[i + 5]);
            if r >= 8 && b5 == 0 && b[i + 6] == 0 && b[i + 7] == 0 {
                // 00000000 -> 010100100100, 00001000 -> 000100100100
                if b4 == 0 {
                    c[1] = 1;
                }
                c[3] = 1;
                c[6] = 1;
                c[9] = 1;
                return (c, 12, 8, false);
            }
            // 000000 -> 010100000, 000001 -> 010100100, 000010 -> 000100000, 000011 -> 000100100
            if b4 == 0 {
                c[1] = 1;
            }
            c[3] = 1;
            if b5 == 1 {
                c[6] = 1;
            }
            return (c, 9, 6, false);
        }
        // termination 0000 -> 010 100
        c[1] = 1;
        c[3] = 1;
        return (c, 6, 4, true);
    }
    (c, 3, 2, true) // termination 00 -> 000
}

#[inline]
fn push(st: &mut ChanState, code: &[u8], out: &mut Vec<u8>) {
    for &c in code {
        if c != 0 {
            st.level = -st.level;
        }
        st.rds += st.level as i32;
    }
    st.prev = *code.last().unwrap();
    out.extend_from_slice(code);
}

/// Look-ahead simulation: encode from frame segs[si], bit i (frame already started)
/// for `limit` channel bits; RDS after every channel bit goes to `track`.
fn simulate(segs: &[Seg], mut si: usize, mut i: usize, st: &ChanState, limit: usize, track: &mut Vec<i32>) {
    track.clear();
    let mut level = st.level as i32;
    let mut rds = st.rds;
    let mut prev = st.prev;
    let mut term = st.term;
    let mut at_start = false; // true: positioned before the first bit of segs[si]
    while track.len() < limit && si < segs.len() {
        match &segs[si] {
            Seg::Raw(r) => {
                let take = (limit - track.len()).min(r.len());
                for &c in &r[..take] {
                    if c != 0 {
                        level = -level;
                    }
                    rds += level;
                    track.push(rds);
                }
                if take > 0 {
                    prev = r[take - 1];
                }
                term = false;
                si += 1;
                at_start = true;
            }
            Seg::Frame { bits, no } => {
                if at_start {
                    let s = sync_bits(*no, term);
                    term = false;
                    for &c in s.iter() {
                        if c != 0 {
                            level = -level;
                        }
                        rds += level;
                        track.push(rds);
                    }
                    prev = s[SYNC_CBS - 1];
                    i = 0;
                    at_start = false;
                    continue;
                }
                if i >= FRAME_IN_BITS {
                    si += 1;
                    at_start = true;
                    continue;
                }
                let (code, clen, used, t) = encode_word(&bits[..], i, prev);
                for &c in &code[..clen] {
                    if c != 0 {
                        level = -level;
                    }
                    rds += level;
                    track.push(rds);
                }
                prev = code[clen - 1];
                term = t;
                i += used;
            }
        }
    }
    track.truncate(limit);
}

pub struct ModOut {
    pub cbs: Vec<u8>,
    /// per committed frame: chosen DC bits and decision margins (score(other) - score(chosen))
    pub dc: Vec<[u8; DC_PER_FRAME]>,
    pub margin: Vec<[i64; DC_PER_FRAME]>,
}

impl ModOut {
    pub fn new() -> ModOut {
        ModOut { cbs: Vec::new(), dc: Vec::new(), margin: Vec::new() }
    }
}

/// Encode segs[..commit]; segs[commit..] are used for look-ahead only.
/// `forced`: DC bits to use instead of the drive model (one array per frame segment).
pub fn modulate(
    segs: &mut [Seg],
    commit: usize,
    st: &mut ChanState,
    strat: &Strategy,
    forced: Option<&[[u8; DC_PER_FRAME]]>,
    out: &mut ModOut,
) {
    const LOOK: usize = 16;
    let mut track: Vec<i32> = Vec::with_capacity(256);
    let mut frame_idx = 0usize;
    for si in 0..commit {
        // raw segment: copy
        if let Seg::Raw(r) = &segs[si] {
            let r = r.clone();
            push(st, &r, &mut out.cbs);
            st.term = false;
            continue;
        }
        let no = match &segs[si] {
            Seg::Frame { no, .. } => *no,
            _ => unreachable!(),
        };
        let s = sync_bits(no, st.term);
        st.term = false;
        push(st, &s, &mut out.cbs);
        let mut dcv = [0u8; DC_PER_FRAME];
        let mut mg = [0i64; DC_PER_FRAME];
        let mut decided = 0usize;
        let mut i = 0usize;
        while i < FRAME_IN_BITS {
            while decided < DC_PER_FRAME && dc_pos(decided) < i + LOOK {
                let j = decided;
                let q = dc_pos(j);
                if let Some(f) = forced {
                    let v = f[frame_idx][j];
                    if let Seg::Frame { bits, .. } = &mut segs[si] {
                        bits[q] = v;
                    }
                    dcv[j] = v;
                } else {
                    let limit;
                    if j + 1 < DC_PER_FRAME {
                        let nq = q + 46;
                        limit = (nq + 1) * 3 / 2 - i * 3 / 2;
                        if let Seg::Frame { bits, .. } = &mut segs[si] {
                            bits[nq] = strat.placeholder;
                        }
                    } else {
                        limit = (FRAME_IN_BITS - i) * 3 / 2 + BLOCK_CBS;
                        if si + 1 < segs.len() {
                            if let Seg::Frame { bits, .. } = &mut segs[si + 1] {
                                bits[dc_pos(0)] = strat.placeholder;
                            }
                        }
                    }
                    let mut sc = [0i64; 2];
                    for v in 0..2u8 {
                        if let Seg::Frame { bits, .. } = &mut segs[si] {
                            bits[q] = v;
                        }
                        simulate(segs, si, i, st, limit, &mut track);
                        sc[v as usize] = strat.score(&track);
                    }
                    let v = if sc[0] == sc[1] {
                        strat.tie
                    } else if sc[0] < sc[1] {
                        0
                    } else {
                        1
                    };
                    if let Seg::Frame { bits, .. } = &mut segs[si] {
                        bits[q] = v;
                    }
                    dcv[j] = v;
                    mg[j] = sc[1 - v as usize] - sc[v as usize];
                }
                decided += 1;
            }
            let (code, clen, used, t) = match &segs[si] {
                Seg::Frame { bits, .. } => encode_word(&bits[..], i, st.prev),
                _ => unreachable!(),
            };
            push(st, &code[..clen], &mut out.cbs);
            st.term = t;
            i += used;
        }
        out.dc.push(dcv);
        out.margin.push(mg);
        frame_idx += 1;
    }
}

/// Summary of a precomputed Run-Out + Run-In linking area for O(1) channel-state advance.
pub struct LinkSummary {
    pub raw: Vec<u8>,
    pub delta_rds_plus: i32,
    pub flip: i8,
    pub last: u8,
}

impl LinkSummary {
    pub fn new(raw: Vec<u8>) -> Self {
        let mut lv = 1i8;
        let mut rds = 0i32;
        for &c in &raw {
            if c != 0 {
                lv = -lv;
            }
            rds += lv as i32;
        }
        LinkSummary { delta_rds_plus: rds, flip: lv, last: *raw.last().unwrap(), raw }
    }
}

#[inline(always)]
fn next_starts_010_arr(b: &[u8; FRAME_IN_BITS], i: usize) -> bool {
    if i >= FRAME_IN_BITS {
        return false;
    }
    if b[i] == 0 && b[i + 1] == 1 {
        return true;
    }
    if b[i] == 1 {
        return false;
    }
    if i + 4 > FRAME_IN_BITS {
        return false;
    }
    if b[i + 2] == 1 {
        return true;
    }
    if b[i + 3] == 1 {
        return false;
    }
    if i + 6 > FRAME_IN_BITS {
        return true;
    }
    b[i + 4] == 0
}

#[inline(always)]
fn encode_word_id(b: &[u8; FRAME_IN_BITS], i: usize, prev: u8) -> (usize, usize, bool) {
    let r = FRAME_IN_BITS - i;
    let (b0, b1) = (b[i], b[i + 1]);
    if b0 == 0 && b1 == 1 {
        return (0, 2, false);
    }
    if b0 == 1 && b1 == 0 {
        return (1, 2, false);
    }
    if b0 == 1 {
        if r >= 6 && b[i + 2] == 0 && b[i + 3] == 1 && b[i + 4] == 1 && b[i + 5] == 1 && next_starts_010_arr(b, i + 6) {
            return (13, 6, false);
        }
        return (2 + prev as usize, 2, false);
    }
    if r >= 4 {
        let (b2, b3) = (b[i + 2], b[i + 3]);
        if b2 == 1 || b3 == 1 {
            let cid = match (b2, b3) {
                (0, 1) => 4,
                (1, 0) => 5,
                _ => 6,
            };
            return (cid, 4, false);
        }
        if r >= 6 {
            let (b4, b5) = (b[i + 4], b[i + 5]);
            if r >= 8 && b5 == 0 && b[i + 6] == 0 && b[i + 7] == 0 {
                return (if b4 == 0 { 11 } else { 12 }, 8, false);
            }
            let cid = 7 + ((b4 as usize) << 1) + (b5 as usize);
            return (cid, 6, false);
        }
        return (6, 4, true);
    }
    (3, 2, true)
}

#[inline(always)]
fn fill_frame_bits(row: &[u8], out: &mut [u8; FRAME_IN_BITS]) {
    out.fill(0);
    for d in 0..FRAME_DATA_BITS {
        out[stream_of_data(d)] = (row[d >> 3] >> (7 - (d & 7))) & 1;
    }
}

#[inline]
fn simulate_score_fast(
    cur_bits: &[u8; FRAME_IN_BITS],
    next_bits: Option<&[u8; FRAME_IN_BITS]>,
    link: &[u8],
    f_cur: usize,
    i_start: usize,
    st: &ChanState,
    limit: usize,
    crit: u32,
) -> i64 {
    let mut level = st.level as i32;
    let mut rds = st.rds;
    let mut prev = st.prev;
    let mut term = st.term;
    let mut si = 0usize;
    let mut i = i_start;
    let mut at_start = false;
    let mut tlen = 0usize;
    let w0 = limit.saturating_sub(BLOCK_CBS);
    let mut sc_peak = 0i64;
    let mut sc_sumsq = 0i64;
    let mut sc_end = 0i64;
    let mut sc_pre = 0i64;

    macro_rules! step_cb {
        ($c:expr) => {{
            if $c != 0 {
                level = -level;
            }
            rds += level;
            match crit {
                0 => {
                    if tlen + 1 == limit {
                        sc_end = rds.abs() as i64;
                    }
                }
                1 => {
                    if tlen + 4 == limit {
                        sc_pre = rds.abs() as i64;
                    }
                }
                2 => {
                    if tlen >= w0 {
                        let a = rds.abs() as i64;
                        if a > sc_peak {
                            sc_peak = a;
                        }
                    }
                }
                _ => {
                    if tlen >= w0 {
                        let x = rds as i64;
                        sc_sumsq += x * x;
                    }
                }
            }
            tlen += 1;
        }};
    }

    while tlen < limit {
        if si == 1 && next_bits.is_none() {
            let take = (limit - tlen).min(link.len());
            for &c in &link[..take] {
                step_cb!(c);
            }
            break;
        }
        if si >= 2 {
            let take = (limit - tlen).min(link.len());
            for &c in &link[..take] {
                step_cb!(c);
            }
            break;
        }
        let b = if si == 0 { cur_bits } else { next_bits.unwrap() };
        if at_start {
            let s = sync_bits(f_cur + si, term);
            term = false;
            for &c in s.iter() {
                if tlen >= limit {
                    break;
                }
                step_cb!(c);
            }
            prev = s[SYNC_CBS - 1];
            i = 0;
            at_start = false;
            continue;
        }
        if i >= FRAME_IN_BITS {
            si += 1;
            at_start = true;
            continue;
        }
        let (cid, used, t) = encode_word_id(b, i, prev);
        let code = &CODES[cid];
        if crit == 0 && tlen + code.len < limit {
            rds += level * code.end;
            if code.flip {
                level = -level;
            }
            tlen += code.len;
        } else if crit == 1 && tlen + code.len <= limit.saturating_sub(4) {
            rds += level * code.end;
            if code.flip {
                level = -level;
            }
            tlen += code.len;
        } else {
            for &c in &code.c[..code.len] {
                if tlen >= limit {
                    break;
                }
                step_cb!(c);
            }
        }
        prev = code.last;
        term = t;
        i += used;
    }

    match crit {
        0 => sc_end,
        1 => sc_pre,
        2 => sc_peak,
        _ => sc_sumsq,
    }
}

/// Zero-allocation fast modulator for tail frames starting at `f_start` followed by `link`.
/// Returns `dc_mask` for the first 27 DC bits of frame `f_start` and advances `st`.
pub fn modulate_tail_fast(
    rows_tail: &[u8],
    f_start: usize,
    st: &mut ChanState,
    strat: &Strategy,
    link: &LinkSummary,
) -> u32 {
    let tail_frames = rows_tail.len() / FRAME_BYTES;
    debug_assert_eq!(rows_tail.len(), tail_frames * FRAME_BYTES);
    const LOOK: usize = 16;
    let crit = match strat.crit {
        Criterion::End => 0,
        Criterion::Pre => 1,
        Criterion::Peak => 2,
        Criterion::SumSq => 3,
    };

    let mut buf_a = [0u8; FRAME_IN_BITS];
    let mut buf_b = [0u8; FRAME_IN_BITS];
    fill_frame_bits(&rows_tail[0..FRAME_BYTES], &mut buf_a);
    let mut dc0_mask = 0u32;

    for si in 0..tail_frames {
        if si + 1 < tail_frames {
            fill_frame_bits(&rows_tail[(si + 1) * FRAME_BYTES..(si + 2) * FRAME_BYTES], &mut buf_b);
        }
        let f_no = f_start + si;
        let s = sync_bits(f_no, st.term);
        st.term = false;
        for &c in &s {
            if c != 0 {
                st.level = -st.level;
            }
            st.rds += st.level as i32;
        }
        st.prev = s[SYNC_CBS - 1];

        let mut decided = 0usize;
        let mut i = 0usize;
        while i < FRAME_IN_BITS {
            while decided < DC_PER_FRAME && dc_pos(decided) < i + LOOK {
                let j = decided;
                let q = dc_pos(j);
                let limit;
                if j + 1 < DC_PER_FRAME {
                    let nq = q + 46;
                    limit = (nq + 1) * 3 / 2 - i * 3 / 2;
                    buf_a[nq] = strat.placeholder;
                } else {
                    limit = (FRAME_IN_BITS - i) * 3 / 2 + BLOCK_CBS;
                    if si + 1 < tail_frames {
                        buf_b[dc_pos(0)] = strat.placeholder;
                    }
                }
                let next_opt = if si + 1 < tail_frames { Some(&buf_b) } else { None };
                let mut sc = [0i64; 2];
                for v in 0..2u8 {
                    buf_a[q] = v;
                    sc[v as usize] = simulate_score_fast(&buf_a, next_opt, &link.raw, f_no, i, st, limit, crit);
                }
                let v = if sc[0] == sc[1] {
                    strat.tie
                } else if sc[0] < sc[1] {
                    0
                } else {
                    1
                };
                buf_a[q] = v;
                if si == 0 && j < DC_PER_FRAME - 1 {
                    dc0_mask |= (v as u32) << j;
                }
                decided += 1;
            }
            let (cid, used, t) = encode_word_id(&buf_a, i, st.prev);
            let code = &CODES[cid];
            st.rds += (st.level as i32) * code.end;
            if code.flip {
                st.level = -st.level;
            }
            st.prev = code.last;
            st.term = t;
            i += used;
        }
        std::mem::swap(&mut buf_a, &mut buf_b);
    }

    st.rds += (st.level as i32) * link.delta_rds_plus;
    st.level *= link.flip;
    st.prev = link.last;
    st.term = false;

    dc0_mask
}

// ----------------------------------------------------------- linking -------
/// 20-channel-bit guard pattern 3T/3T/2T/2T/5T/5T
const GUARD20: [u8; 20] = [1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0];

fn link_sync(id: usize) -> [u8; SYNC_CBS] {
    let mut s = [0u8; SYNC_CBS];
    s[1..24].copy_from_slice(&SYNC_BODY_TAIL);
    s[24..30].copy_from_slice(&SYNC_ID[id]);
    s
}

/// Run-out (1104 cbs) of a RUB followed by the run-in (2760 cbs) of the next one.
/// Best-effort reconstruction (see README: the exact content only matters for the
/// polarity / RDS hand-over between clusters).
pub fn linking() -> Vec<u8> {
    let mut v = Vec::with_capacity(RUN_OUT_CBS + RUN_IN_CBS);
    // run-out: PoA = Sync_3 (FS0) + 6 x 9T + 24 x guard ; Guard_2 = 27 x guard
    v.extend_from_slice(&link_sync(0));
    for _ in 0..6 {
        v.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0]);
    }
    for _ in 0..24 + 27 {
        v.extend_from_slice(&GUARD20);
    }
    // run-in: Guard_1 = 55 x guard ; PrA = 77 x guard + Sync_1 (FS4) + 2 x guard + Sync_2 (FS6) + guard
    for _ in 0..55 + 77 {
        v.extend_from_slice(&GUARD20);
    }
    v.extend_from_slice(&link_sync(4));
    for _ in 0..2 {
        v.extend_from_slice(&GUARD20);
    }
    v.extend_from_slice(&link_sync(6));
    v.extend_from_slice(&GUARD20);
    debug_assert_eq!(v.len(), RUN_OUT_CBS + RUN_IN_CBS);
    v
}

/// Channel state at the first frame of a recording: the drive starts the run-in of the
/// first RUB from (level +1, RDS 0) and the run-in is plain channel bits.
pub fn initial_state() -> ChanState {
    static INIT: std::sync::OnceLock<ChanState> = std::sync::OnceLock::new();
    *INIT.get_or_init(|| {
        let link = linking();
        let run_in = &link[RUN_OUT_CBS..];
        let mut st = ChanState::default();
        for &c in run_in {
            if c != 0 {
                st.level = -st.level;
            }
            st.rds += st.level as i32;
        }
        st.prev = *run_in.last().unwrap();
        st.term = false;
        st
    })
}
