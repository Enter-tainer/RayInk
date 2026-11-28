pub mod block;
pub mod consts;
pub mod dump;
pub mod ecc;
pub mod gen;
pub mod geom;
pub mod gf;
pub mod plan;
pub mod pp17;
pub mod prof;
pub mod trellis;
pub mod verify;

use consts::*;
use pp17::*;

/// C ABI: standard encoding of one cluster. rows_out: 496*155 bytes.
#[no_mangle]
pub unsafe extern "C" fn ri_ecc_cluster(user: *const u8, psn: u32, flags: u8, rows_out: *mut u8) {
    let user = std::slice::from_raw_parts(user, CLUSTER_USER);
    let rows = ecc::ecc_cluster(user, psn, flags);
    std::ptr::copy_nonoverlapping(rows.as_ptr(), rows_out, rows.len());
}

/// C ABI: modulate `nframes` rows (155 bytes each, frame numbers frame0..).
/// state = [level, rds, prev, term] in/out.  Returns number of channel bits written.
#[no_mangle]
pub unsafe extern "C" fn ri_modulate(
    rows: *const u8,
    nframes: usize,
    frame0: usize,
    state: *mut i32,
    strategy: u32,
    forced_dc: *const u8,
    cbs_out: *mut u8,
    dc_out: *mut u8,
    margin_out: *mut i64,
) -> usize {
    let rows = std::slice::from_raw_parts(rows, nframes * FRAME_BYTES);
    let stv = std::slice::from_raw_parts_mut(state, 4);
    let mut st = ChanState { level: stv[0] as i8, rds: stv[1], prev: stv[2] as u8, term: stv[3] != 0 };
    let mut segs: Vec<Seg> = (0..nframes)
        .map(|f| Seg::Frame { bits: frame_bits(&rows[f * FRAME_BYTES..(f + 1) * FRAME_BYTES]), no: frame0 + f })
        .collect();
    let forced: Option<Vec<[u8; DC_PER_FRAME]>> = if forced_dc.is_null() {
        None
    } else {
        let f = std::slice::from_raw_parts(forced_dc, nframes * DC_PER_FRAME);
        Some(f.chunks(DC_PER_FRAME).map(|c| c.try_into().unwrap()).collect())
    };
    let mut out = ModOut::new();
    modulate(&mut segs, nframes, &mut st, &Strategy::from_code(strategy), forced.as_deref(), &mut out);
    stv[0] = st.level as i32;
    stv[1] = st.rds;
    stv[2] = st.prev as i32;
    stv[3] = st.term as i32;
    std::ptr::copy_nonoverlapping(out.cbs.as_ptr(), cbs_out, out.cbs.len());
    for (f, d) in out.dc.iter().enumerate() {
        std::ptr::copy_nonoverlapping(d.as_ptr(), dc_out.add(f * DC_PER_FRAME), DC_PER_FRAME);
        if !margin_out.is_null() {
            std::ptr::copy_nonoverlapping(out.margin[f].as_ptr(), margin_out.add(f * DC_PER_FRAME), DC_PER_FRAME);
        }
    }
    out.cbs.len()
}

/// C ABI: design one frame.  c: 1932 f32 weights.  start/end: [prev, level, rds].
/// fixed: 1268 bytes (0/1 fixed, 2 free).  iparams: [g_m, g_s, rds_max, sigma0, has_end, end_level, end_rds].
/// Returns 1 on success.
#[no_mangle]
pub unsafe extern "C" fn ri_design_frame(
    c: *const f32,
    frame_no: usize,
    start: *const i32,
    fixed: *const u8,
    iparams: *const i32,
    beam: f32,
    gm_block: *const i32,
    cap_block: *const i32,
    canon: *const i32,
    bits_out: *mut u8,
    score_out: *mut f32,
    end_out: *mut i32,
    rds_out: *mut i32,
    m2_out: *mut i32,
) -> i32 {
    let c = std::slice::from_raw_parts(c, FRAME_CBS);
    let st = std::slice::from_raw_parts(start, 3);
    let fixed: &[u8; FRAME_IN_BITS] = &*(fixed as *const [u8; FRAME_IN_BITS]);
    let ip = std::slice::from_raw_parts(iparams, 7);
    let mut p = trellis::Params::default();
    p.g_m = ip[0];
    p.g_s = ip[1];
    p.rds_max = ip[2];
    p.sigma0 = ip[3];
    if ip[4] != 0 {
        p.end_state = Some((ip[5], ip[6]));
    }
    p.beam = beam;
    if !gm_block.is_null() {
        p.gm_block.copy_from_slice(std::slice::from_raw_parts(gm_block, DC_PER_FRAME));
    }
    if !cap_block.is_null() {
        p.cap_block.copy_from_slice(std::slice::from_raw_parts(cap_block, DC_PER_FRAME));
    }
    if !canon.is_null() {
        let cv = std::slice::from_raw_parts(canon, 2 + DC_PER_FRAME);
        p.canon_m2 = cv[0];
        p.canon_e = cv[1];
        for j in 0..DC_PER_FRAME {
            p.level_req[j] = cv[2 + j] as i8;
        }
    }
    thread_local! {
        static TR: std::cell::RefCell<trellis::Trellis> = std::cell::RefCell::new(trellis::Trellis::new());
    }
    let res = TR.with(|t| t.borrow_mut().design(c, frame_no, (st[0] as u8, st[1], st[2]), fixed, &p));
    match res {
        None => 0,
        Some(d) => {
            std::ptr::copy_nonoverlapping(d.bits.as_ptr(), bits_out, FRAME_IN_BITS);
            *score_out = d.score;
            *end_out = d.end.0 as i32;
            *end_out.add(1) = d.end.1;
            *end_out.add(2) = d.end.2;
            if !rds_out.is_null() {
                std::ptr::copy_nonoverlapping(d.rds.as_ptr(), rds_out, FRAME_CBS);
            }
            if !m2_out.is_null() {
                std::ptr::copy_nonoverlapping(d.m2.as_ptr(), m2_out, DC_PER_FRAME);
            }
            1
        }
    }
}

fn bstate_from(v: &[i32]) -> block::BState {
    block::BState {
        prev: v[0] as u8,
        level: v[1] as i8,
        a: v[2] as u8,
        fl: v[3] as u8,
        rds: v[4] as i16,
        m2: if v[5] == i32::MIN { block::NO_M2 } else { v[5] as i16 },
    }
}

thread_local! {
    static PLANNER: std::cell::RefCell<Option<plan::Planner>> = std::cell::RefCell::new(None);
}

/// C ABI: plan `n` consecutive frames with the block planner.
/// start / end_req: [prev, level, a, fl, rds, m2] (m2 = i32::MIN for "none"); end_req may be null.
/// lock: [g_m, g_s, rds_max, emargin, keep, repair, sigma0, phi_bins, tkeep]; fl: [beam, penalty].
/// stats_out: [score*1000 as i64, nonrobust, fail_or, memo_hits, memo_miss, direct, memo_len, end(6)...]
#[no_mangle]
pub unsafe extern "C" fn ri_plan_frames(
    n: usize,
    frame_no: *const u32,
    bis: *const u8,
    phase0: *const f64,
    dphase: *const f64,
    start: *const i32,
    end_req: *const i32,
    lock: *const i32,
    fl: *const f32,
    direct_all: i32,
    reset_memo: i32,
    bits_out: *mut u8,
    stats_out: *mut i64,
) -> i32 {
    let fno = std::slice::from_raw_parts(frame_no, n);
    let bis = std::slice::from_raw_parts(bis, 3 * n);
    let ph = std::slice::from_raw_parts(phase0, n);
    let dp = std::slice::from_raw_parts(dphase, n);
    let lk = std::slice::from_raw_parts(lock, 9);
    let flv = std::slice::from_raw_parts(fl, 3);
    let lp = plan::LockParams {
        g_m: lk[0],
        g_s: lk[1],
        rds_max: lk[2],
        emargin: lk[3],
        keep: lk[4] as usize,
        repair: lk[5] != 0,
        sigma0: lk[6],
        phi_bins: lk[7] as u32,
        tkeep: lk[8] as usize,
        beam: flv[0],
        penalty: flv[1],
        beam_in: flv[2],
        bis_suffix: false,
    };
    let jobs: Vec<plan::FrameJob> = (0..n)
        .map(|i| {
            plan::FrameJob::uniform(
                fno[i] as usize,
                [bis[3 * i], bis[3 * i + 1], bis[3 * i + 2]],
                ph[i],
                dp[i],
                [0.0; DC_PER_FRAME],
            )
        })
        .collect();
    let st = bstate_from(std::slice::from_raw_parts(start, 6));
    let er = if end_req.is_null() { None } else { Some(bstate_from(std::slice::from_raw_parts(end_req, 6))) };
    PLANNER.with(|pl| {
        let mut pl = pl.borrow_mut();
        if pl.is_none() || reset_memo != 0 {
            *pl = Some(plan::Planner::new(lp.clone()));
        }
        let planner = pl.as_mut().unwrap();
        planner.lp = lp;
        match planner.plan(&jobs, st, er, if direct_all != 0 { usize::MAX } else { 0 }, false) {
            None => 0,
            Some(out) => {
                for (f, fr) in out.frames.iter().enumerate() {
                    std::ptr::copy_nonoverlapping(fr.as_ptr(), bits_out.add(f * FRAME_IN_BITS), FRAME_IN_BITS);
                }
                let so = std::slice::from_raw_parts_mut(stats_out, 13);
                so[0] = (out.score as f64 * 1000.0) as i64;
                so[1] = out.nonrobust as i64;
                so[2] = out.fail_or as i64;
                so[3] = planner.memo_hits as i64;
                so[4] = planner.memo_miss as i64;
                so[5] = planner.direct as i64;
                so[6] = planner.memo_len() as i64;
                so[7] = out.end.prev as i64;
                so[8] = out.end.level as i64;
                so[9] = out.end.a as i64;
                so[10] = out.end.fl as i64;
                so[11] = out.end.rds as i64;
                so[12] = out.end.m2 as i64;
                1
            }
        }
    })
}
