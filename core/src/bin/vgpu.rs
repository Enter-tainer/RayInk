//! GPU verifier driver: a producer thread does ECC and the per-block-group target phases
//! while the consumer calls the CUDA DLL (encode + amplitude + per-cluster & accmap GPU
//! accumulation + variants). Double-buffered so CPU preparation overlaps the GPU kernels.
//!
//! Usage:
//!   vgpu <job.json> [dll] [batch] [--dll <path>] [--batch <N>]
//!        [--variants-every <N>] [--acc <file> <nr> <nt> <r_in_mm> <r_out_mm>] [--json]

use rayink_core::consts::*;
use rayink_core::ecc;
use rayink_core::gen::Job;
use rayink_core::geom::MixMap;
use rayink_core::pp17::ChanState;
use rayink_core::verify::{PatStats, VerifyStats};
use rayon::prelude::*;
use std::ffi::c_void;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::mpsc::sync_channel;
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

type AccResetFn = unsafe extern "C" fn(i32, i32, i32) -> i32;
type AccFinishFn = unsafe extern "C" fn(i32, i32, i32, *mut f32, *mut f32) -> i32;
type BatchFn = unsafe extern "C" fn(
    i32,           // n
    i32,           // step
    i32,           // k_pal
    i32,           // strat_code
    *const u8,     // rows
    *const u8,     // states
    *const f32,    // phb
    *const f32,    // dp
    *const u32,    // pat_cell
    *const i32,    // vlist
    i32,           // nv
    *mut f32,      // pat_f32_out
    *mut u32,      // pat_u32_out
    *mut i32,      // rds
    *mut u64,      // hist
    *mut i32,      // end
    *mut u64,      // vardiff
) -> i32;

struct GpuApi {
    acc_reset: AccResetFn,
    acc_finish: AccFinishFn,
    batch: BatchFn,
}

fn load_dll(path: &str) -> GpuApi {
    #[cfg(windows)]
    unsafe {
        let mut name = path.as_bytes().to_vec();
        name.push(0);
        let h = LoadLibraryA(name.as_ptr());
        if h.is_null() {
            panic!("cannot load {}", path);
        }
        let get = |sym: &[u8]| -> *mut c_void {
            let p = GetProcAddress(h, sym.as_ptr());
            if p.is_null() {
                panic!("symbol {} not found in {}", String::from_utf8_lossy(sym), path);
            }
            p
        };
        GpuApi {
            acc_reset: std::mem::transmute(get(b"ri_gpu_acc_reset\0")),
            acc_finish: std::mem::transmute(get(b"ri_gpu_acc_finish\0")),
            batch: std::mem::transmute(get(b"ri_gpu_verify_batch\0")),
        }
    }
    #[cfg(unix)]
    unsafe {
        const RTLD_NOW: i32 = 2;
        let mut name = path.as_bytes().to_vec();
        name.push(0);
        let h = dlopen(name.as_ptr(), RTLD_NOW);
        if h.is_null() {
            panic!("cannot load {}", path);
        }
        let get = |sym: &[u8]| -> *mut c_void {
            let p = dlsym(h, sym.as_ptr());
            if p.is_null() {
                panic!("symbol {} not found in {}", String::from_utf8_lossy(sym), path);
            }
            p
        };
        GpuApi {
            acc_reset: std::mem::transmute(get(b"ri_gpu_acc_reset\0")),
            acc_finish: std::mem::transmute(get(b"ri_gpu_acc_finish\0")),
            batch: std::mem::transmute(get(b"ri_gpu_verify_batch\0")),
        }
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = path;
        panic!("vgpu dynamic library loading is only supported on Windows and Unix");
    }
}

fn read_state(hints: &[u8], i: u64) -> Option<ChanState> {
    let o = i as usize * 16;
    if hints.len() < o + 16 {
        return None;
    }
    let v: Vec<i32> = (0..4).map(|q| i32::from_le_bytes(hints[o + 4 * q..o + 4 * q + 4].try_into().unwrap())).collect();
    Some(ChanState { level: v[0] as i8, rds: v[1], prev: v[2] as u8, term: v[3] != 0 })
}

#[derive(Clone, Copy)]
struct AccGrid {
    nr: usize,
    nt: usize,
    r_in: f64,
    r_out: f64,
}

struct Batch {
    done: u64,
    bn: u64,
    rows: Vec<u8>,
    states: Vec<u8>,
    phb: Vec<f32>,
    dp: Vec<f32>,
    pat_cell: Vec<u32>,
    var: Vec<u8>,
    vlist: Vec<i32>,
}

fn prepare(
    job: &Job,
    map: Option<&MixMap>,
    hints: &[u8],
    img: &mut std::fs::File,
    done: u64,
    bn: u64,
    ve: u64,
    step: usize,
    groups: usize,
    acc_grid: Option<AccGrid>,
) -> Batch {
    let mut data = vec![0u8; bn as usize * CLUSTER_USER];
    img.seek(SeekFrom::Start((job.first_cluster + done) * CLUSTER_USER as u64)).unwrap();
    img.read_exact(&mut data).unwrap();
    let preps: Vec<(Vec<u8>, [u8; 8], Vec<f32>, Vec<f32>, Vec<u32>, u8)> = (0..bn)
        .into_par_iter()
        .map(|i| {
            let idx = job.first_cluster + done + i;
            let user = &data[i as usize * CLUSTER_USER..(i as usize + 1) * CLUSTER_USER];
            let rows = ecc::ecc_cluster(user, job.psn(idx), job.bis_flags);
            let mut phb = vec![0f32; FRAMES * DC_PER_FRAME];
            let mut dp = vec![0f32; FRAMES * groups];
            let mut pat_cell = vec![0u32; FRAMES * groups];
            let g_geom = &job.geometry;
            let zc = job.zone_cluster(idx);
            let cb_mm = g_geom.cb_nm * 1e-6;
            for fr in 0..FRAMES {
                let (pats, phbs, dphs) = job.frame_block_targets(map, idx, fr);
                for j in 0..DC_PER_FRAME {
                    phb[fr * DC_PER_FRAME + j] = phbs[j].rem_euclid(1.0) as f32;
                }
                let (ri_base, t0_acc, dturns_acc) = if let Some(ag) = acc_grid {
                    let x0 = g_geom.frame_x(zc, fr);
                    let r_mm = g_geom.radius_mm(x0);
                    let ri = ((r_mm - ag.r_in) / (ag.r_out - ag.r_in) * ag.nr as f64).floor();
                    if ri >= 0.0 && (ri as usize) < ag.nr {
                        let t0 = g_geom.turns(x0) + g_geom.theta0_turns;
                        let dt = cb_mm / (std::f64::consts::TAU * r_mm);
                        (Some(ri as usize * ag.nt), t0, dt)
                    } else {
                        (None, 0.0, 0.0)
                    }
                } else {
                    (None, 0.0, 0.0)
                };
                for g in 0..groups {
                    let j0 = g * step;
                    let j1 = (j0 + step).min(DC_PER_FRAME);
                    let pat = pats[j0] as u32;
                    dp[fr * groups + g] = dphs[j0] as f32;
                    let cell_plus_1: u32 = if let (Some(ag), Some(rb)) = (acc_grid, ri_base) {
                        let dx = ((j0 + j1) * BLOCK_CBS) as f64 * 0.5;
                        let az = (t0_acc + dx * dturns_acc).rem_euclid(1.0);
                        let ti = (az * ag.nt as f64) as usize % ag.nt;
                        (rb + ti + 1) as u32
                    } else {
                        0
                    };
                    pat_cell[fr * groups + g] = (cell_plus_1 << 4) | (pat & 0xF);
                }
            }
            let st = read_state(hints, done + i).expect("state");
            let r = (st.rds as u32).to_le_bytes();
            let do_var = if ve > 0 && ((done + i) % ve == 0) { 1u8 } else { 0u8 };
            (
                rows,
                [st.level as u8, st.prev, st.term as u8, 0, r[0], r[1], r[2], r[3]],
                phb,
                dp,
                pat_cell,
                do_var,
            )
        })
        .collect();
    let mut rows = Vec::with_capacity(bn as usize * FRAMES * FRAME_BYTES);
    let mut states = Vec::with_capacity(bn as usize * 8);
    let mut phb = Vec::with_capacity(bn as usize * FRAMES * DC_PER_FRAME);
    let mut dp = Vec::with_capacity(bn as usize * FRAMES * groups);
    let mut pat_cell = Vec::with_capacity(bn as usize * FRAMES * groups);
    let mut var = Vec::with_capacity(bn as usize);
    for p in &preps {
        rows.extend_from_slice(&p.0);
        states.extend_from_slice(&p.1);
        phb.extend_from_slice(&p.2);
        dp.extend_from_slice(&p.3);
        pat_cell.extend_from_slice(&p.4);
        var.push(p.5);
    }
    let vlist: Vec<i32> = (0..bn as usize).filter(|&i| var[i] != 0).map(|i| i as i32).collect();
    Batch { done, bn, rows, states, phb, dp, pat_cell, var, vlist }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "usage: vgpu <job.json> [dll] [batch] [--dll <path>] [--batch <N>] [--variants-every <N>] [--acc <file> <nr> <nt> <r_in_mm> <r_out_mm>] [--json]"
        );
        std::process::exit(2);
    }
    let text = std::fs::read_to_string(&args[1]).unwrap();
    let job: Job = serde_json::from_str(&text).unwrap();
    if job.threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(job.threads).build_global().unwrap();
    }
    let step = job.color_step();
    let groups = (DC_PER_FRAME + step - 1) / step;
    let mut dll = if cfg!(windows) { "out/rayink_cuda.dll" } else { "out/librayink_cuda.so" }.to_string();
    let mut batch: u64 = 8192;
    let mut ve: u64 = std::env::var("RAYINK_VAR").ok().and_then(|s| s.parse().ok()).unwrap_or(64);
    let mut acc_path: Option<String> = None;
    let mut acc_grid: Option<AccGrid> = None;
    let mut as_json = false;
    let mut pos = 0usize;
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
            "--variants-every" => {
                ve = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--acc" => {
                acc_path = Some(args[i + 1].clone());
                acc_grid = Some(AccGrid {
                    nr: args[i + 2].parse().unwrap(),
                    nt: args[i + 3].parse().unwrap(),
                    r_in: args[i + 4].parse().unwrap(),
                    r_out: args[i + 5].parse().unwrap(),
                });
                i += 6;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other if !other.starts_with("--") => {
                if pos == 0 {
                    dll = other.to_string();
                } else if pos == 1 {
                    batch = other.parse().unwrap();
                } else {
                    panic!("unexpected positional arg {}", other);
                }
                pos += 1;
                i += 1;
            }
            other => panic!("unknown flag {}", other),
        }
    }
    if batch == 0 {
        batch = 8192;
    }
    let api = load_dll(&dll);
    let map = job.load_map();
    let mut hints = Vec::new();
    std::fs::File::open(job.states_path()).unwrap().read_to_end(&mut hints).unwrap();
    let n = job.clusters;
    let t0 = Instant::now();
    let mut chain_breaks = 0u64;
    let mut carry: Option<ChanState> = read_state(&hints, 0);
    let k = job.palette.len();
    let (nr, nt) = acc_grid.map(|a| (a.nr, a.nt)).unwrap_or((0, 0));
    unsafe {
        let rc = (api.acc_reset)(nr as i32, nt as i32, k as i32);
        assert_eq!(rc, 0, "gpu acc_reset failed");
    }
    let mut sum_a = vec![(0f64, 0f64); k];
    let mut sum_a_all = vec![(0f64, 0f64); k];
    let mut sum_abs = vec![0f64; k];
    let mut sum_re = vec![0f64; k];
    let mut sum_bound = vec![0f64; k];
    let mut ncbs = vec![0u64; k];
    let mut ncbs_all = vec![0u64; k];
    let mut variant_diff = vec![0u64; 16];
    let mut variant_clusters = 0u64;
    let mut designed_bits = 0u64;
    let mut rmin = i32::MAX;
    let mut rmax = i32::MIN;
    let mut hist = [0u64; 12];
    let strat_code = {
        let s = &job.strategy;
        let c = match s.criterion.as_str() {
            "" | "end" => 0,
            "pre" => 1,
            "peak" => 2,
            "sumsq" => 3,
            other => panic!("unknown DC criterion {}", other),
        };
        (c + 4 * s.placeholder as i32 + 8 * s.tie as i32) as i32
    };
    let map_arc = std::sync::Arc::new(map);
    let hints_arc = std::sync::Arc::new(hints);
    std::thread::scope(|scope| {
        let (tx, rx) = sync_channel::<Batch>(1);
        let jobp = job.clone();
        let ma = map_arc.clone();
        let ha = hints_arc.clone();
        scope.spawn(move || {
            let mut img = std::fs::File::open(&jobp.out).unwrap();
            let mut done = 0u64;
            while done < n {
                let bn = batch.min(n - done);
                let b = prepare(&jobp, ma.as_ref().as_ref(), &ha, &mut img, done, bn, ve, step, groups, acc_grid);
                if tx.send(b).is_err() {
                    break;
                }
                done += bn;
            }
        });
        for b in rx {
            let mut pf32 = vec![0f32; b.bn as usize * k * 7];
            let mut pu32 = vec![0u32; b.bn as usize * k * 2];
            let mut rds = vec![0i32; b.bn as usize * 2];
            let mut histv = vec![0u64; b.bn as usize * 12];
            let mut end = vec![0i32; b.bn as usize * 4];
            let mut vd = vec![0u64; b.bn as usize * 16];
            let rc = unsafe {
                (api.batch)(
                    b.bn as i32,
                    step as i32,
                    k as i32,
                    strat_code,
                    b.rows.as_ptr(),
                    b.states.as_ptr(),
                    b.phb.as_ptr(),
                    b.dp.as_ptr(),
                    b.pat_cell.as_ptr(),
                    b.vlist.as_ptr(),
                    b.vlist.len() as i32,
                    pf32.as_mut_ptr(),
                    pu32.as_mut_ptr(),
                    rds.as_mut_ptr(),
                    histv.as_mut_ptr(),
                    end.as_mut_ptr(),
                    vd.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0, "gpu batch failed");
            for i in 0..b.bn as usize {
                if job.continuous() {
                    if let Some(prev) = carry {
                        let h = read_state(&hints_arc, b.done + i as u64).unwrap();
                        if h != prev {
                            chain_breaks += 1;
                        }
                    }
                    carry = Some(ChanState {
                        level: end[i * 4] as i8,
                        rds: end[i * 4 + 1],
                        prev: end[i * 4 + 2] as u8,
                        term: end[i * 4 + 3] != 0,
                    });
                }
                rmin = rmin.min(rds[i * 2]);
                rmax = rmax.max(rds[i * 2 + 1]);
                for q in 0..12 {
                    hist[q] += histv[i * 12 + q];
                }
                if b.var[i] != 0 {
                    variant_clusters += 1;
                    designed_bits += ((ecc::DESIGN_FRAMES - 1) * FRAME_CBS - 12) as u64;
                    for q in 0..16 {
                        variant_diff[q] += vd[i * 16 + q];
                    }
                }
                for p in 0..k {
                    let foff = (i * k + p) * 7;
                    let uoff = (i * k + p) * 2;
                    sum_a[p].0 += pf32[foff + 0] as f64;
                    sum_a[p].1 += pf32[foff + 1] as f64;
                    sum_a_all[p].0 += pf32[foff + 2] as f64;
                    sum_a_all[p].1 += pf32[foff + 3] as f64;
                    sum_abs[p] += pf32[foff + 4] as f64;
                    sum_re[p] += pf32[foff + 5] as f64;
                    sum_bound[p] += pf32[foff + 6] as f64;
                    ncbs[p] += pu32[uoff + 0] as u64;
                    ncbs_all[p] += pu32[uoff + 1] as u64;
                }
            }
            if (b.done + b.bn) % (batch * 2) == 0 || b.done + b.bn == n {
                eprintln!("  gpu verified {}/{} clusters ({:.1} s)", b.done + b.bn, n, t0.elapsed().as_secs_f64());
            }
        }
    });
    if let Some(path) = acc_path {
        let mut accmap = vec![0f32; nr * nt * k * 2];
        let mut accn = vec![0f32; nr * nt * k];
        unsafe {
            let rc = (api.acc_finish)(nr as i32, nt as i32, k as i32, accmap.as_mut_ptr(), accn.as_mut_ptr());
            assert_eq!(rc, 0, "gpu acc_finish failed");
        }
        let mut f = std::fs::File::create(path).unwrap();
        let b1: Vec<u8> = accmap.iter().flat_map(|x| x.to_le_bytes()).collect();
        f.write_all(&b1).unwrap();
        let b2: Vec<u8> = accn.iter().flat_map(|x| x.to_le_bytes()).collect();
        f.write_all(&b2).unwrap();
    }
    let el = t0.elapsed().as_secs_f64();
    let mut patterns = Vec::with_capacity(k);
    for p in 0..k {
        let nb = ncbs[p] as f64;
        let nba = ncbs_all[p] as f64;
        patterns.push(PatStats {
            name: job.palette[p].name.clone(),
            period_cb: job.palette[p].period_cb,
            frames: ncbs[p] / FRAME_CBS as u64,
            amp_coherent: if nb > 0.0 { (sum_a[p].0.powi(2) + sum_a[p].1.powi(2)).sqrt() / nb } else { 0.0 },
            amp_frame: if nb > 0.0 { sum_abs[p] / nb } else { 0.0 },
            eff_vs_binary_bound: if sum_bound[p] > 0.0 { sum_re[p] / sum_bound[p] } else { 0.0 },
            amp_coherent_all: if nba > 0.0 { (sum_a_all[p].0.powi(2) + sum_a_all[p].1.powi(2)).sqrt() / nba } else { 0.0 },
        });
    }
    if as_json {
        let stats = VerifyStats {
            clusters: n,
            chain_breaks,
            rds_min: rmin,
            rds_max: rmax,
            run_hist: hist.to_vec(),
            patterns,
            variant_clusters,
            variant_diff_bits: variant_diff,
            designed_bits_checked: designed_bits,
            seconds: el,
        };
        println!("{}", serde_json::to_string_pretty(&stats).unwrap());
    } else {
        println!("clusters {}  chain_breaks {}  rds {}..{}  seconds {:.3}", n, chain_breaks, rmin, rmax, el);
        for p in &patterns {
            println!(
                "  {:<5} frames {:>9}  amp {:.6}  amp_all {:.6}  eff {:.6}",
                p.name, p.frames, p.amp_coherent, p.amp_coherent_all, p.eff_vs_binary_bound
            );
        }
        let worst = *variant_diff.iter().max().unwrap();
        println!(
            "  variant clusters {}  designed bits/run {}  per-variant {:?}",
            variant_clusters, designed_bits, variant_diff
        );
        println!(
            "  worst variant differs in {} bits ({:.2e})",
            worst,
            worst as f64 / designed_bits.max(1) as f64
        );
        println!("  hist {:?}", hist);
    }
}
