//! Optional CUDA cluster generator (Plan C):
//!   1. Warms up the shared memo table on CPU across spaced clusters.
//!   2. Uploads memo table + solver params to `rayink_gpugen.dll` / `librayink_gpugen.so`.
//!   3. Runs a 3-stage double-buffered pipeline:
//!        CPU target prep + GPU batch solve -> CPU parallel baseline ECC -> Fast serial Finisher
//!      using cached bridge + GF(2) delta ECC + allocation-free fast tail modulator.
//!
//! Usage:
//!   gpugen <job.json> [--dll <path>] [--batch <N>] [--warmup <N>] [--bis-suffix] [--json] [--verify-delta]

use rayink_core::block::BState;
use rayink_core::consts::*;
use rayink_core::ecc;
use rayink_core::gen::{self, GenStats, Job, BRIDGE_BLOCKS, LAST_DESIGN};
use rayink_core::plan::{self, FrameJob};
use rayink_core::pp17::{self, ChanState, ModOut, Seg, Strategy};
use rayink_core::trellis::CODES;
use rayon::prelude::*;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::sync::mpsc::sync_channel;
use std::sync::Arc;
use std::time::Instant;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(name: *const u8) -> *mut c_void;
    fn GetProcAddress(h: *mut c_void, name: *const u8) -> *mut c_void;
}

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
}

type InitFn = unsafe extern "C" fn(i32, i32, i32, i32, i32, f32, f32, i32, i32) -> i32;
type UploadMemoFn = unsafe extern "C" fn(
    i32,           // n_entries
    *const i32,    // dbin
    *const u16,    // phi
    *const u8,     // kind
    *const i8,     // sig
    *const u32,    // start
    *const u32,    // trans_off
    *const u8,     // trans_cnt
    i32,           // n_trans
    *const u32,    // t_end
    *const f32,    // t_score
    *const u64,    // t_bits
    *const u8,     // t_fail
) -> i32;
type BuildSuffixTableFn = unsafe extern "C" fn(i32, *const i32, *const f32) -> i32;
type DesignBatchFn = unsafe extern "C" fn(
    i32,           // n_clusters
    *const u8,     // bis_all
    *const f32,    // phase_b_all
    *const f32,    // dphase_all
    *const i32,    // dbin_all
    *const u16,    // phi_all
    u32,           // canon_packed
    i32,           // use_bis_suffix
    *mut u8,       // ldc_out
    *mut u32,      // st429_out
    *mut u32,      // dc430_out
    *mut u32,      // nonrobust_out
    *mut f64,      // score_out
    *mut f64,      // timings_ms_out
) -> i32;

struct GpuGenApi {
    init: InitFn,
    upload_memo: UploadMemoFn,
    build_suffix_table: Option<BuildSuffixTableFn>,
    design_batch: DesignBatchFn,
}

fn load_dll(path: &str) -> GpuGenApi {
    #[cfg(windows)]
    unsafe {
        let mut name = path.as_bytes().to_vec();
        name.push(0);
        let h = LoadLibraryA(name.as_ptr());
        assert!(!h.is_null(), "cannot load {}", path);
        let get_opt = |sym: &[u8]| -> *mut c_void { GetProcAddress(h, sym.as_ptr()) };
        let get = |sym: &[u8]| -> *mut c_void {
            let p = get_opt(sym);
            assert!(!p.is_null(), "symbol {} not found in {}", String::from_utf8_lossy(sym), path);
            p
        };
        let bs = get_opt(b"ri_gpugen_build_suffix_table\0");
        GpuGenApi {
            init: std::mem::transmute(get(b"ri_gpugen_init\0")),
            upload_memo: std::mem::transmute(get(b"ri_gpugen_upload_memo\0")),
            build_suffix_table: if bs.is_null() { None } else { Some(std::mem::transmute(bs)) },
            design_batch: std::mem::transmute(get(b"ri_gpugen_design_batch\0")),
        }
    }
    #[cfg(unix)]
    unsafe {
        const RTLD_NOW: i32 = 2;
        let mut name = path.as_bytes().to_vec();
        name.push(0);
        let h = dlopen(name.as_ptr(), RTLD_NOW);
        assert!(!h.is_null(), "cannot load {}", path);
        let get_opt = |sym: &[u8]| -> *mut c_void { dlsym(h, sym.as_ptr()) };
        let get = |sym: &[u8]| -> *mut c_void {
            let p = get_opt(sym);
            assert!(!p.is_null(), "symbol {} not found in {}", String::from_utf8_lossy(sym), path);
            p
        };
        let bs = get_opt(b"ri_gpugen_build_suffix_table\0");
        GpuGenApi {
            init: std::mem::transmute(get(b"ri_gpugen_init\0")),
            upload_memo: std::mem::transmute(get(b"ri_gpugen_upload_memo\0")),
            build_suffix_table: if bs.is_null() { None } else { Some(std::mem::transmute(bs)) },
            design_batch: std::mem::transmute(get(b"ri_gpugen_design_batch\0")),
        }
    }
}

#[inline]
fn unpack_bstate(p: u32) -> BState {
    BState {
        prev: (p & 1) as u8,
        level: if (p >> 1) & 1 == 1 { -1 } else { 1 },
        a: ((p >> 2) & 3) as u8,
        fl: ((p >> 4) & 3) as u8,
        rds: (((p >> 6) & 1023) as i32 - 512) as i16,
        m2: (((p >> 16) & 0xFFFF) as i32 - 32768) as i16,
    }
}

struct GpuBatchOut {
    first: u64,
    bn: usize,
    ldc_all: Vec<u8>,       // [bn][431 * 152]
    st429_all: Vec<u32>,    // [bn]
    dc430_all: Vec<u32>,    // [bn]
    nonrobust_all: Vec<u32>,// [bn]
    score_all: Vec<f64>,    // [bn]
}

struct EccBatch {
    first: u64,
    bn: usize,
    ldc_all: Vec<u8>,       // [bn][431 * 152]
    user_base_all: Vec<u8>, // [bn][65536]
    rows_tail_all: Vec<u8>, // [bn][66 * 155] (frames 430..495)
    st429_all: Vec<u32>,
    dc430_all: Vec<u32>,
    nonrobust_all: Vec<u32>,
    score_all: Vec<f64>,
}

struct LinkSummary {
    raw: Vec<u8>,
    delta_rds_plus: i32,
    flip: i8,
    last: u8,
}

impl LinkSummary {
    fn new(raw: Vec<u8>) -> Self {
        let mut lv = 1i8;
        let mut rds = 0i32;
        for &c in &raw {
            if c != 0 {
                lv = -lv;
            }
            rds += lv as i32;
        }
        LinkSummary {
            delta_rds_plus: rds,
            flip: lv,
            last: *raw.last().unwrap(),
            raw,
        }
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

/// Encode one word starting at even offset `i`. Returns `(code_id, bits_used, terminated)`.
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
        if r >= 6 && b[i + 2] == 0 && b[i + 3] == 1 && b[i + 4] == 1 && b[i + 5] == 1 && next_starts_010_arr(b, i + 6)
        {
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
    let mut si = 0usize; // 0 = cur, 1 = next (or link if next_bits is None), 2 = link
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

/// Zero-allocation fast modulator for tail frames `430..495` + constant `link`.
/// Returns `(end_state, dc_mask_frame_430)`.
fn modulate_tail_fast(rows_tail: &[u8], st: &mut ChanState, strat: &Strategy, link: &LinkSummary) -> u32 {
    const TAIL_FRAMES: usize = FRAMES - LAST_DESIGN; // 66
    const LOOK: usize = 16;
    let crit = match strat.crit {
        pp17::Criterion::End => 0,
        pp17::Criterion::Pre => 1,
        pp17::Criterion::Peak => 2,
        pp17::Criterion::SumSq => 3,
    };

    let mut buf_a = [0u8; FRAME_IN_BITS];
    let mut buf_b = [0u8; FRAME_IN_BITS];
    fill_frame_bits(&rows_tail[0..FRAME_BYTES], &mut buf_a);
    let mut dc0_mask = 0u32;

    for si in 0..TAIL_FRAMES {
        if si + 1 < TAIL_FRAMES {
            fill_frame_bits(&rows_tail[(si + 1) * FRAME_BYTES..(si + 2) * FRAME_BYTES], &mut buf_b);
        }
        let f_no = LAST_DESIGN + si;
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
                    if si + 1 < TAIL_FRAMES {
                        buf_b[dc_pos(0)] = strat.placeholder;
                    }
                }
                let next_opt = if si + 1 < TAIL_FRAMES { Some(&buf_b) } else { None };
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

    // Apply constant link O(1)
    st.rds += (st.level as i32) * link.delta_rds_plus;
    st.level *= link.flip;
    st.prev = link.last;
    st.term = false;

    dc0_mask
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "usage: gpugen <job.json> [--dll <path>] [--batch <N>] [--warmup <N>] [--bis-suffix] [--json] [--verify-delta]"
        );
        std::process::exit(2);
    }
    let text = std::fs::read_to_string(&args[1]).expect("read job file");
    let job: Job = serde_json::from_str(&text).expect("parse job file");
    if job.threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(job.threads).build_global().unwrap();
    }

    let mut dll = if cfg!(windows) { "out/rayink_gpugen.dll" } else { "out/librayink_gpugen.so" }.to_string();
    let mut batch: u64 = 1024;
    let mut warmup: u64 = 256;
    let mut verify_delta = false;
    let mut bis_suffix = false;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--dll" => {
                dll = args[i + 1].clone();
                i += 2;
            }
            "--batch" => {
                batch = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--warmup" => {
                warmup = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--bis-suffix" => {
                bis_suffix = true;
                i += 1;
            }
            "--json" => {
                i += 1;
            }
            "--verify-delta" => {
                verify_delta = true;
                i += 1;
            }
            other => panic!("unknown flag {}", other),
        }
    }
    if batch == 0 {
        batch = 1024;
    }
    if warmup == 0 {
        warmup = 256;
    }
    batch = batch.min(job.clusters).max(1);
    warmup = warmup.min(job.clusters).max(1);

    assert!(job.lock.rds_max <= 12, "gpugen requires rds_max <= 12");
    assert!(job.lock.keep <= 24, "gpugen requires keep <= 24");

    let api = load_dll(&dll);
    let lp = job.lock.params();
    unsafe {
        let rc = (api.init)(
            lp.g_m,
            lp.g_s,
            lp.rds_max,
            lp.emargin,
            lp.keep as i32,
            lp.beam,
            lp.penalty,
            lp.phi_bins as i32,
            lp.repair as i32,
        );
        assert_eq!(rc, 0, "ri_gpugen_init failed: {}", rc);
    }

    let map = Arc::new(job.load_map());
    let t_total = Instant::now();

    // ---- Step 1: Spaced CPU warmup to populate shared_memo ----
    let t_warm = Instant::now();
    let w_n = warmup.min(job.clusters).max(1);
    (0..w_n).into_par_iter().for_each(|k| {
        let idx = job.first_cluster + (k * job.clusters) / w_n;
        let _ = gen::design_cluster(&job, map.as_ref().as_ref(), idx);
    });
    let warm_s = t_warm.elapsed().as_secs_f64();

    // ---- Step 2: Export & upload memo table to GPU ----
    let t_up = Instant::now();
    let entries = plan::export_shared_memo();
    let n_entries = entries.len();
    let mut e_dbin = Vec::with_capacity(n_entries);
    let mut e_phi = Vec::with_capacity(n_entries);
    let mut e_kind = Vec::with_capacity(n_entries);
    let mut e_sig = Vec::with_capacity(n_entries);
    let mut e_start = Vec::with_capacity(n_entries);
    let mut e_off = Vec::with_capacity(n_entries);
    let mut e_cnt = Vec::with_capacity(n_entries);
    let mut t_end = Vec::new();
    let mut t_score = Vec::new();
    let mut t_bits = Vec::new();
    let mut t_fail = Vec::new();
    for e in &entries {
        e_dbin.push(e.dbin);
        e_phi.push(e.phi);
        e_kind.push(e.kind);
        e_sig.push(e.sig);
        e_start.push(e.start);
        e_off.push(t_end.len() as u32);
        e_cnt.push(e.trans.len() as u8);
        for tr in &e.trans {
            t_end.push(tr.end);
            t_score.push(tr.score);
            t_bits.push(tr.bits);
            t_fail.push(tr.fail);
        }
    }
    unsafe {
        let rc = (api.upload_memo)(
            n_entries as i32,
            e_dbin.as_ptr(),
            e_phi.as_ptr(),
            e_kind.as_ptr(),
            e_sig.as_ptr(),
            e_start.as_ptr(),
            e_off.as_ptr(),
            e_cnt.as_ptr(),
            t_end.len() as i32,
            t_end.as_ptr(),
            t_score.as_ptr(),
            t_bits.as_ptr(),
            t_fail.as_ptr(),
        );
        assert_eq!(rc, 0, "ri_gpugen_upload_memo failed");
    }
    let up_s = t_up.elapsed().as_secs_f64();
    eprintln!(
        "warmup {} clusters in {:.2} s -> {} memo entries ({} trans), uploaded in {:.3} s",
        w_n,
        warm_s,
        n_entries,
        t_end.len(),
        up_s
    );

    if bis_suffix {
        let t_suf = Instant::now();
        let build_fn = api
            .build_suffix_table
            .expect("ri_gpugen_build_suffix_table not found in CUDA library; rebuild rayink_gpugen");
        let mut s_dbins = Vec::new();
        let mut s_dqs = Vec::new();
        for pat in &job.palette {
            let (dbin, dq) = plan::phase_bin(1.0 / pat.period_cb);
            if !s_dbins.contains(&dbin) && s_dbins.len() < 16 {
                s_dbins.push(dbin);
                s_dqs.push(dq as f32);
            }
        }
        for e in &entries {
            if s_dbins.len() >= 16 {
                break;
            }
            if !s_dbins.contains(&e.dbin) {
                let (_, dq) = plan::phase_bin((e.dbin as f64 * 5e-4).exp());
                s_dbins.push(e.dbin);
                s_dqs.push(dq as f32);
            }
        }
        unsafe {
            let rc = build_fn(s_dbins.len() as i32, s_dbins.as_ptr(), s_dqs.as_ptr());
            assert_eq!(rc, 0, "ri_gpugen_build_suffix_table failed");
        }
        eprintln!(
            "precomputed BIS suffix table for {} period bin(s) in {:.3} s",
            s_dbins.len(),
            t_suf.elapsed().as_secs_f64()
        );
    }

    // ---- Step 3: 3-stage pipeline ----
    let t_run = Instant::now();
    let job_arc = Arc::new(job.clone());
    let canon_packed = job.lock.canon().pack();
    let nphi = lp.phi_bins as f64;
    let phi_bins = lp.phi_bins;

    let (tx_gpu, rx_gpu) = sync_channel::<GpuBatchOut>(1);
    let (tx_ecc, rx_ecc) = sync_channel::<EccBatch>(1);

    let (stats, perf) = std::thread::scope(|scope| {
        // Stage 1: CPU target prep + GPU design_batch
        let j1 = job_arc.clone();
        let m1 = map.clone();
        let api_ref = &api;
        let h_gpu = scope.spawn(move || {
            let mut prep_s = 0.0f64;
            let mut gpu_s = 0.0f64;
            let mut h2d_ms = 0.0f64;
            let mut dp_ms = 0.0f64;
            let mut tb_ms = 0.0f64;
            let mut d2h_ms = 0.0f64;
            let mut memo_misses = 0u64;

            let mut done = 0u64;
            while done < j1.clusters {
                let bn = batch.min(j1.clusters - done) as usize;
                let first = j1.first_cluster + done;

                let tp0 = Instant::now();
                let b_len = ecc::DESIGN_FRAMES * DC_PER_FRAME;
                let per_c: Vec<(Vec<u8>, Vec<f32>, Vec<f32>, Vec<i32>, Vec<u16>)> = (0..bn)
                    .into_par_iter()
                    .map(|ci| {
                        let idx = first + ci as u64;
                        let bis = ecc::bis_cluster(j1.psn(idx), j1.bis_flags);
                        let mut bis_flat = Vec::with_capacity(ecc::DESIGN_FRAMES * 3);
                        let mut phb_flat = Vec::with_capacity(b_len);
                        let mut dp_flat = Vec::with_capacity(b_len);
                        let mut dbin_flat = Vec::with_capacity(b_len);
                        let mut phi_flat = Vec::with_capacity(b_len);
                        let step = j1.color_step();
                        for f in 0..ecc::DESIGN_FRAMES {
                            bis_flat.extend_from_slice(&bis[f]);
                            if step >= DC_PER_FRAME {
                                let (_pat, p0, dp, boff) = j1.frame_target(m1.as_ref().as_ref(), idx, f);
                                let (dbin, _) = plan::phase_bin(dp);
                                for j in 0..DC_PER_FRAME {
                                    let pb = p0 + dp * (j * BLOCK_CBS) as f64 + boff[j] as f64;
                                    let phi = ((pb.rem_euclid(1.0) * nphi).round() as u32 % phi_bins) as u16;
                                    phb_flat.push(pb as f32);
                                    dp_flat.push(dp as f32);
                                    dbin_flat.push(dbin);
                                    phi_flat.push(phi);
                                }
                            } else {
                                let (_pats, phbs, dphs) = j1.frame_block_targets(m1.as_ref().as_ref(), idx, f);
                                let mut last_dp = f64::NAN;
                                let mut last_dbin = 0i32;
                                for j in 0..DC_PER_FRAME {
                                    let dp = dphs[j];
                                    if dp != last_dp {
                                        last_dbin = plan::phase_bin(dp).0;
                                        last_dp = dp;
                                    }
                                    let pb = phbs[j];
                                    let phi = ((pb.rem_euclid(1.0) * nphi).round() as u32 % phi_bins) as u16;
                                    phb_flat.push(pb as f32);
                                    dp_flat.push(dp as f32);
                                    dbin_flat.push(last_dbin);
                                    phi_flat.push(phi);
                                }
                            }
                        }
                        (bis_flat, phb_flat, dp_flat, dbin_flat, phi_flat)
                    })
                    .collect();

                let mut bis_all = Vec::with_capacity(bn * ecc::DESIGN_FRAMES * 3);
                let mut phb_all = Vec::with_capacity(bn * b_len);
                let mut dp_all = Vec::with_capacity(bn * b_len);
                let mut dbin_all = Vec::with_capacity(bn * b_len);
                let mut phi_all = Vec::with_capacity(bn * b_len);
                for x in per_c {
                    bis_all.extend_from_slice(&x.0);
                    phb_all.extend_from_slice(&x.1);
                    dp_all.extend_from_slice(&x.2);
                    dbin_all.extend_from_slice(&x.3);
                    phi_all.extend_from_slice(&x.4);
                }
                prep_s += tp0.elapsed().as_secs_f64();

                let tg0 = Instant::now();
                let mut ldc_all = vec![0u8; bn * ecc::DESIGN_FRAMES * LDC_COLS];
                let mut st429_all = vec![0u32; bn];
                let mut dc430_all = vec![0u32; bn];
                let mut nonrobust_all = vec![0u32; bn];
                let mut score_all = vec![0f64; bn];
                let mut tm = [0f64; 8];
                let rc = unsafe {
                    (api_ref.design_batch)(
                        bn as i32,
                        bis_all.as_ptr(),
                        phb_all.as_ptr(),
                        dp_all.as_ptr(),
                        dbin_all.as_ptr(),
                        phi_all.as_ptr(),
                        canon_packed,
                        i32::from(bis_suffix),
                        ldc_all.as_mut_ptr(),
                        st429_all.as_mut_ptr(),
                        dc430_all.as_mut_ptr(),
                        nonrobust_all.as_mut_ptr(),
                        score_all.as_mut_ptr(),
                        tm.as_mut_ptr(),
                    )
                };
                assert_eq!(rc, 0, "ri_gpugen_design_batch failed: {}", rc);
                gpu_s += tg0.elapsed().as_secs_f64();
                h2d_ms += tm[0];
                dp_ms += tm[1];
                tb_ms += tm[2];
                d2h_ms += tm[3];
                memo_misses += tm[4] as u64;

                tx_gpu
                    .send(GpuBatchOut { first, bn, ldc_all, st429_all, dc430_all, nonrobust_all, score_all })
                    .unwrap();
                done += bn as u64;
            }
            drop(tx_gpu);
            (prep_s, gpu_s, h2d_ms, dp_ms, tb_ms, d2h_ms, memo_misses)
        });

        // Stage 2: Parallel CPU baseline ECC (overlaps GPU batch)
        let j2 = job_arc.clone();
        let h_ecc = scope.spawn(move || {
            let mut base_ecc_s = 0.0f64;
            for gb in rx_gpu {
                let te0 = Instant::now();
                let bn = gb.bn;
                let ldc_stride = ecc::DESIGN_FRAMES * LDC_COLS;
                let tail_frames = FRAMES - LAST_DESIGN; // 66
                let per_c: Vec<(Vec<u8>, Vec<u8>)> = (0..bn)
                    .into_par_iter()
                    .map(|ci| {
                        let idx = gb.first + ci as u64;
                        let psn = j2.psn(idx);
                        let mut ldc_pad = vec![0u8; (ecc::DESIGN_FRAMES + 1) * LDC_COLS];
                        ldc_pad[..ldc_stride].copy_from_slice(&gb.ldc_all[ci * ldc_stride..(ci + 1) * ldc_stride]);
                        let user_base = ecc::solve_user(&ldc_pad, psn);
                        let rows = ecc::ecc_cluster(&user_base, psn, j2.bis_flags);
                        let tail = rows[LAST_DESIGN * FRAME_BYTES..FRAMES * FRAME_BYTES].to_vec();
                        (user_base, tail)
                    })
                    .collect();
                let mut user_base_all = Vec::with_capacity(bn * CLUSTER_USER);
                let mut rows_tail_all = Vec::with_capacity(bn * tail_frames * FRAME_BYTES);
                for (u, t) in per_c {
                    user_base_all.extend_from_slice(&u);
                    rows_tail_all.extend_from_slice(&t);
                }
                base_ecc_s += te0.elapsed().as_secs_f64();
                tx_ecc
                    .send(EccBatch {
                        first: gb.first,
                        bn,
                        ldc_all: gb.ldc_all,
                        user_base_all,
                        rows_tail_all,
                        st429_all: gb.st429_all,
                        dc430_all: gb.dc430_all,
                        nonrobust_all: gb.nonrobust_all,
                        score_all: gb.score_all,
                    })
                    .unwrap();
            }
            drop(tx_ecc);
            base_ecc_s
        });

        // Stage 3: Fast Serial Finisher
        let mut img = OpenOptions::new().create(true).write(true).open(&job.out).expect("open output");
        let mut states_file = std::fs::File::create(job.states_path()).expect("open states");

        let strat = job.strategy.strategy();
        let link = LinkSummary::new(pp17::linking());
        let mut planner = plan::Planner::new(job.lock.params());
        let mut wide = job.lock.params();
        wide.rds_max = 40;
        wide.keep = 48;
        wide.beam = 30.0;
        wide.beam_in = 0.0;
        planner.wide = Some(wide);

        let canon = job.lock.canon();
        let neutral_job0 = FrameJob::uniform(0, [0, 0, 0], 0.0, 1.0 / 12.0, [0.0; DC_PER_FRAME]);
        let mut bridge_cache: HashMap<(u8, i8, i16), Option<([u8; 20], f32, u32, bool)>> = HashMap::new();
        let mut state = pp17::initial_state();
        let mut stats = GenStats::default();

        let mut bridge_s = 0.0f64;
        let mut delta_s = 0.0f64;
        let mut mod_s = 0.0f64;
        let mut io_s = 0.0f64;
        let mut bridge_hits = 0u64;
        let mut bridge_misses = 0u64;
        let mut verified_count = 0u64;

        let ldc_stride = ecc::DESIGN_FRAMES * LDC_COLS;
        let tail_stride = (FRAMES - LAST_DESIGN) * FRAME_BYTES;
        let mut ldc_work = vec![0u8; (ecc::DESIGN_FRAMES + 1) * LDC_COLS];
        let mut done = 0u64;

        for eb in rx_ecc {
            let mut out_buf = Vec::with_capacity(eb.bn * CLUSTER_USER);
            let mut sbuf = Vec::with_capacity(eb.bn * 16);

            for ci in 0..eb.bn {
                let idx = eb.first + ci as u64;
                let psn = job.psn(idx);
                if !job.continuous() {
                    state = pp17::initial_state();
                }
                for v in [state.level as i32, state.rds, state.prev as i32, state.term as i32] {
                    sbuf.extend_from_slice(&v.to_le_bytes());
                }

                // 1) Cached Bridge
                let tb0 = Instant::now();
                let key = (state.prev, state.level, state.rds as i16);
                let bridged_entry = if let Some(cached) = bridge_cache.get(&key) {
                    bridge_hits += 1;
                    *cached
                } else {
                    bridge_misses += 1;
                    let start = BState {
                        prev: state.prev,
                        level: state.level,
                        a: 0,
                        fl: 0,
                        rds: state.rds as i16,
                        m2: rayink_core::block::NO_M2,
                    };
                    let mut found = None;
                    for (k, &free_sign) in [false, true].iter().enumerate() {
                        if let Some(b) = planner.plan_range(
                            &[neutral_job0],
                            start,
                            Some(canon),
                            usize::MAX,
                            free_sign,
                            0,
                            BRIDGE_BLOCKS,
                        ) {
                            let row0 = pp17::frame_row(&b.frames[0]);
                            let mut b20 = [0u8; 20];
                            b20.copy_from_slice(&row0[..20]);
                            found = Some((b20, b.score, b.nonrobust, k > 0));
                            break;
                        }
                    }
                    bridge_cache.insert(key, found);
                    found
                };
                bridge_s += tb0.elapsed().as_secs_f64();

                // 2) Delta User + Delta ECC
                let td0 = Instant::now();
                ldc_work[..ldc_stride].copy_from_slice(&eb.ldc_all[ci * ldc_stride..(ci + 1) * ldc_stride]);
                let mut user = eb.user_base_all[ci * CLUSTER_USER..(ci + 1) * CLUSTER_USER].to_vec();
                let mut rows_tail = eb.rows_tail_all[ci * tail_stride..(ci + 1) * tail_stride].to_vec();
                let mut bridged = false;
                if let Some((b20, bsc, bnr, fb)) = bridged_entry {
                    bridged = true;
                    if fb {
                        stats.bridge_fallbacks += 1;
                    }
                    stats.score += bsc as f64;
                    stats.nonrobust_decisions += bnr as u64;
                    ldc_work[..20].copy_from_slice(&b20);
                    ecc::apply_bridge_delta(&ldc_work, psn, &mut user, &mut rows_tail);
                } else {
                    stats.bridge_failures += 1;
                    eprintln!("bridge failure: cluster {} incoming state {:?}", idx, state);
                }
                delta_s += td0.elapsed().as_secs_f64();

                if verify_delta && verified_count < 16 {
                    if ci == 0 && eb.first == job.first_cluster {
                        let ref_d = gen::design_cluster(&job, map.as_ref().as_ref(), idx);
                        let mut ref_ldc = vec![0u8; ecc::DESIGN_FRAMES * LDC_COLS];
                        for f in 0..ecc::DESIGN_FRAMES {
                            let row = pp17::frame_row(&ref_d.frames[f]);
                            for v in 0..LDC_COLS {
                                ref_ldc[f * LDC_COLS + v] = row[ldc_byte_pos(v)];
                            }
                        }
                        let mut diff_frames = Vec::new();
                        for f in 0..ecc::DESIGN_FRAMES {
                            let s0 = if f == 0 { 20 } else { 0 };
                            if ref_ldc[f * LDC_COLS + s0..(f + 1) * LDC_COLS]
                                != eb.ldc_all[ci * ldc_stride + f * LDC_COLS + s0..ci * ldc_stride + (f + 1) * LDC_COLS]
                            {
                                diff_frames.push(f);
                            }
                        }
                        let mut ref_dc430 = 0u32;
                        for j in 0..DC_PER_FRAME - 1 {
                            ref_dc430 |= (ref_d.frames[LAST_DESIGN][dc_pos(j)] as u32) << j;
                        }
                        eprintln!(
                            "VERIFY_GPU c={}: st429 gpu={:?} ref={:?} | dc430 gpu=0x{:07x} ref=0x{:07x} | nonrobust gpu={} ref={} | diff_frames(len={}) first5={:?}",
                            idx,
                            unpack_bstate(eb.st429_all[ci]),
                            ref_d.st429,
                            eb.dc430_all[ci],
                            ref_dc430,
                            eb.nonrobust_all[ci],
                            ref_d.nonrobust,
                            diff_frames.len(),
                            &diff_frames[..diff_frames.len().min(5)]
                        );
                    }
                    let full_user = ecc::solve_user(&ldc_work, psn);
                    assert_eq!(user, full_user, "delta user mismatch at cluster {}", idx);
                    let full_rows = ecc::ecc_cluster(&full_user, psn, job.bis_flags);
                    assert_eq!(
                        rows_tail,
                        &full_rows[LAST_DESIGN * FRAME_BYTES..FRAMES * FRAME_BYTES],
                        "delta rows_tail mismatch at cluster {}",
                        idx
                    );
                }

                // 3) Fast Tail Modulator
                let tm0 = Instant::now();
                let st429 = unpack_bstate(eb.st429_all[ci]);
                let mut st_tail =
                    ChanState { level: st429.level, rds: st429.rds as i32, prev: st429.prev, term: false };
                let mut st_ref_check = st_tail;
                let dc0_mask = modulate_tail_fast(&rows_tail, &mut st_tail, &strat, &link);
                let tail_bad = dc0_mask != eb.dc430_all[ci];

                if verify_delta && verified_count < 16 {
                    let mut segs: Vec<Seg> = (LAST_DESIGN..FRAMES)
                        .map(|f| {
                            let o = (f - LAST_DESIGN) * FRAME_BYTES;
                            Seg::Frame { bits: pp17::frame_bits(&rows_tail[o..o + FRAME_BYTES]), no: f }
                        })
                        .collect();
                    segs.push(Seg::Raw(link.raw.clone()));
                    let mut out = ModOut::new();
                    let n = segs.len();
                    pp17::modulate(&mut segs, n, &mut st_ref_check, &strat, None, &mut out);
                    assert_eq!(st_tail, st_ref_check, "modulate_tail_fast state mismatch at cluster {}", idx);
                    let mut ref_mask = 0u32;
                    for j in 0..DC_PER_FRAME - 1 {
                        ref_mask |= (out.dc[0][j] as u32) << j;
                    }
                    assert_eq!(dc0_mask, ref_mask, "modulate_tail_fast dc0 mismatch at cluster {}", idx);
                    verified_count += 1;
                }

                if tail_bad {
                    stats.tail_mismatch += 1;
                }
                if tail_bad || !bridged {
                    let full_rows = ecc::ecc_cluster(&user, psn, job.bis_flags);
                    let mut segs: Vec<Seg> = (0..FRAMES)
                        .map(|f| Seg::Frame { bits: pp17::frame_bits(&full_rows[f * FRAME_BYTES..(f + 1) * FRAME_BYTES]), no: f })
                        .collect();
                    segs.push(Seg::Raw(link.raw.clone()));
                    st_tail = state;
                    let mut out = ModOut::new();
                    let n = segs.len();
                    pp17::modulate(&mut segs, n, &mut st_tail, &strat, None, &mut out);
                }
                mod_s += tm0.elapsed().as_secs_f64();

                state = st_tail;
                stats.clusters += 1;
                stats.score += eb.score_all[ci];
                stats.frames_designed += ecc::DESIGN_FRAMES as u64;
                stats.nonrobust_decisions += eb.nonrobust_all[ci] as u64;
                out_buf.extend_from_slice(&user);
            }

            let ti0 = Instant::now();
            img.seek(SeekFrom::Start(eb.first * CLUSTER_USER as u64)).unwrap();
            img.write_all(&out_buf).unwrap();
            states_file.write_all(&sbuf).unwrap();
            io_s += ti0.elapsed().as_secs_f64();

            done += eb.bn as u64;
            let el = t_run.elapsed().as_secs_f64();
            eprintln!("  gpugen {}/{} clusters ({:.2} s, {:.1} clusters/s)", done, job.clusters, el, done as f64 / el);
        }

        let gpu_perf = h_gpu.join().unwrap();
        let ecc_perf = h_ecc.join().unwrap();
        stats.seconds = t_total.elapsed().as_secs_f64();
        (stats, (gpu_perf, ecc_perf, bridge_s, delta_s, mod_s, io_s, bridge_hits, bridge_misses))
    });

    if std::env::var_os("RAYINK_GTIME").is_some() {
        let run_s = t_run.elapsed().as_secs_f64();
        let ((prep_s, gpu_s, h2d_ms, dp_ms, tb_ms, d2h_ms, memo_misses), ecc_s, bridge_s, delta_s, mod_s, io_s, bh, bm) =
            perf;
        const N_BLOCKS: usize = ecc::DESIGN_FRAMES * DC_PER_FRAME - BRIDGE_BLOCKS;
        let total_blocks = job.clusters * (N_BLOCKS as u64);
        eprintln!(
            "== gpugen breakdown ({} clusters, {:.2} s pipeline / {:.2} s total = {:.1} clusters/s pipeline) ==",
            job.clusters,
            run_s,
            stats.seconds,
            job.clusters as f64 / run_s
        );
        eprintln!(
            "  stage1 CPU prep : {:.3} s | GPU batch total {:.3} s (h2d {:.1} ms, dp {:.1} ms, tb {:.1} ms, d2h {:.1} ms, memo_misses {}/{})",
            prep_s, gpu_s, h2d_ms, dp_ms, tb_ms, d2h_ms, memo_misses, total_blocks
        );
        eprintln!("  stage2 CPU base ECC (parallel): {:.3} s", ecc_s);
        eprintln!(
            "  stage3 Finisher (serial)      : {:.3} s (bridge {:.3} s [hit {}/miss {}], delta_ecc {:.3} s, mod_tail {:.3} s, io {:.3} s)",
            bridge_s + delta_s + mod_s + io_s,
            bridge_s,
            bh,
            bm,
            delta_s,
            mod_s,
            io_s
        );
        eprintln!(
            "  extrapolated 25 GB (381,856 clusters, excl. one-time {:.1}s warmup): {:.1} min",
            warm_s + up_s,
            (381856.0 / (job.clusters as f64 / run_s)) / 60.0
        );
    }
    println!("{}", serde_json::to_string_pretty(&stats).unwrap());
}
