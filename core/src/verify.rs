//! Independent check: user data -> standard BD encoding with the greedy-DC drive
//! model -> written levels -> diffraction amplitude of every frame at its target.

use crate::consts::*;
use crate::ecc;
use crate::gen::Job;
use crate::geom::MixMap;
use crate::pp17::{self, ChanState, ModOut, Seg, Strategy};
use crate::prof::{self, count};
use rayon::prelude::*;
use serde::Serialize;
use std::io::{Read, Seek, SeekFrom, Write};

#[derive(Clone, Copy, Default)]
pub struct FrameRec {
    pub pat: u8,
    pub designed: bool,
    pub cbs: u16,
    pub re: f32,
    pub im: f32,
    /// sum |cos| of the target = best any binary pattern could do
    pub bound: f32,
    pub r_mm: f32,
    pub az: f32,
}

pub struct ClusterRec {
    pub idx: u64,
    pub frames: Vec<FrameRec>,
    /// channel state at the first frame of the cluster / after its linking area
    pub start: ChanState,
    pub end: ChanState,
    /// number of differing channel bits in frames 0..=430 under the alternative drive variants
    pub variant_diff: Vec<u64>,
    pub rds_min: i32,
    pub rds_max: i32,
    pub run_hist: [u64; 12],
}

/// channel levels (+1/-1) of one cluster under `strat`, starting from `st`
pub fn encode_cluster(
    job: &Job,
    idx: u64,
    user: &[u8],
    st: &mut ChanState,
    strat: &Strategy,
    link: &[u8],
    cbs: &mut Vec<u8>,
) {
    let rows = {
        let _t = prof::timer(&prof::T_VECC);
        ecc::ecc_cluster(user, job.psn(idx), job.bis_flags)
    };
    let mut segs: Vec<Seg> = (0..FRAMES)
        .map(|f| Seg::Frame { bits: pp17::frame_bits(&rows[f * FRAME_BYTES..(f + 1) * FRAME_BYTES]), no: f })
        .collect();
    segs.push(Seg::Raw(link.to_vec()));
    let mut out = ModOut::new();
    let n = segs.len();
    pp17::modulate(&mut segs, n, st, strat, None, &mut out);
    *cbs = out.cbs;
}

pub fn verify_cluster(
    job: &Job,
    map: Option<&MixMap>,
    idx: u64,
    user: &[u8],
    start: ChanState,
    variants: bool,
    link: &[u8],
) -> ClusterRec {
    let strat = job.strategy.strategy();
    let mut st = start;
    let mut cbs = Vec::new();
    {
        let _t = prof::timer(&prof::T_VENC);
        count(&prof::N_VENC);
        encode_cluster(job, idx, user, &mut st, &strat, link, &mut cbs);
    }
    let step = job.color_step();
    let groups_per_frame = (DC_PER_FRAME + step - 1) / step;
    let mut frames = Vec::with_capacity(FRAMES * groups_per_frame);
    let _tm = prof::timer(&prof::T_VMEAS);
    let mut level = start.level as i32;
    let mut rds = start.rds;
    let (mut rmin, mut rmax) = (i32::MAX, i32::MIN);
    let mut hist = [0u64; 12];
    let mut run = 0usize;
    let two_pi = std::f64::consts::TAU;
    for f in 0..FRAMES {
        let (pats, phb, dphs) = job.frame_block_targets(map, idx, f);
        let g = &job.geometry;
        let x0 = g.frame_x(job.zone_cluster(idx), f);
        let designed = f < ecc::DESIGN_FRAMES;
        let mut j0 = 0usize;
        while j0 < DC_PER_FRAME {
            let j1 = (j0 + step).min(DC_PER_FRAME);
            let pat = pats[j0];
            let dp = dphs[j0];
            let (mut re, mut im, mut bound) = (0f64, 0f64, 0f64);
            let (sd, cd) = (two_pi * dp).sin_cos();
            for j in j0..j1 {
                // rotation recurrence for exp(-2 pi i (phase_b + dp * k)), restarted in every DC block
                let (mut s, mut c) = (two_pi * phb[j]).sin_cos();
                for n in j * BLOCK_CBS..(j + 1) * BLOCK_CBS {
                    let b = cbs[f * FRAME_CBS + n];
                    if b != 0 {
                        level = -level;
                        hist[run.min(11)] += 1;
                        run = 0;
                    }
                    run += 1;
                    rds += level;
                    rmin = rmin.min(rds);
                    rmax = rmax.max(rds);
                    let y = level as f64;
                    re += y * c;
                    im -= y * s;
                    bound += c.abs();
                    let nc = c * cd - s * sd;
                    s = s * cd + c * sd;
                    c = nc;
                }
            }
            let xc = x0 + ((j0 + j1) * BLOCK_CBS) as f64 * 0.5;
            frames.push(FrameRec {
                pat: pat as u8,
                designed,
                cbs: ((j1 - j0) * BLOCK_CBS) as u16,
                re: re as f32,
                im: im as f32,
                bound: bound as f32,
                r_mm: g.radius_mm(xc) as f32,
                az: (g.turns(xc) + g.theta0_turns).fract() as f32,
            });
            j0 = j1;
        }
    }
    let mut variant_diff = Vec::new();
    drop(_tm);
    if variants {
        let _t = prof::timer(&prof::T_VVAR);
        count(&prof::N_VVAR);
        let designed = ecc::DESIGN_FRAMES * FRAME_CBS;
        for code in 0..16u32 {
            let mut st2 = start;
            let mut cbs2 = Vec::new();
            encode_cluster(job, idx, user, &mut st2, &Strategy::from_code(code), link, &mut cbs2);
            // compare written LEVELS (not just transitions).  Fully controlled region:
            // frames 1..=430 minus the last DC word (its DC bit is decided against frame 431).
            let (mut l1, mut l2) = (1i32, 1i32);
            let mut diff = 0u64;
            for n in 0..designed {
                if cbs[n] != 0 {
                    l1 = -l1;
                }
                if cbs2[n] != 0 {
                    l2 = -l2;
                }
                if n >= FRAME_CBS && n < designed - 12 {
                    diff += (l1 != l2) as u64;
                }
            }
            variant_diff.push(diff);
        }
    }
    ClusterRec { idx, frames, start, end: st, variant_diff, rds_min: rmin, rds_max: rmax, run_hist: hist }
}

#[derive(Serialize, Default, Debug)]
pub struct PatStats {
    pub name: String,
    pub period_cb: f64,
    pub frames: u64,
    /// |sum A| / (channel bits of the designed frames with this pattern): coherent amplitude
    pub amp_coherent: f64,
    /// mean per-frame |A| / 1932 over designed frames
    pub amp_frame: f64,
    /// sum Re(A) / sum bound over designed frames (1.0 = unconstrained binary optimum)
    pub eff_vs_binary_bound: f64,
    /// coherent amplitude counting every frame of the cluster (parity + linking dilute it)
    pub amp_coherent_all: f64,
}

#[derive(Serialize, Default, Debug)]
pub struct VerifyStats {
    pub clusters: u64,
    pub chain_breaks: u64,
    pub rds_min: i32,
    pub rds_max: i32,
    pub run_hist: Vec<u64>,
    pub patterns: Vec<PatStats>,
    pub variant_clusters: u64,
    /// per drive variant (crit + 4*placeholder + 8*tie): differing channel bits in designed frames
    pub variant_diff_bits: Vec<u64>,
    pub designed_bits_checked: u64,
    pub seconds: f64,
}

/// Verify a generated image. If `acc_path` is given, a polar accumulation map is written:
/// f32 [nr][nt][K][2] (sum of complex amplitudes) followed by f32 [nr][nt][K] (channel bits per pattern).
pub fn verify(
    job: &Job,
    variants_every: u64,
    acc: Option<(&str, usize, usize, f64, f64)>,
    dump: Option<(&str, u64, u64)>,
    progress: bool,
) -> VerifyStats {
    prof::init();
    let t0 = std::time::Instant::now();
    let map = job.load_map();
    let k = job.palette.len();
    let link = pp17::linking();
    // start states from the generator's sidecar (verified below by chaining)
    let mut hints = Vec::new();
    if job.continuous() {
        if let Ok(mut f) = std::fs::File::open(job.states_path()) {
            f.read_to_end(&mut hints).unwrap();
        }
    }
    let hint = |i: u64| -> Option<ChanState> {
        let o = i as usize * 16;
        if !job.continuous() {
            return Some(pp17::initial_state());
        }
        if hints.len() >= o + 16 {
            let v: Vec<i32> =
                (0..4).map(|q| i32::from_le_bytes(hints[o + 4 * q..o + 4 * q + 4].try_into().unwrap())).collect();
            Some(ChanState { level: v[0] as i8, rds: v[1], prev: v[2] as u8, term: v[3] != 0 })
        } else {
            None
        }
    };
    let mut stats = VerifyStats {
        rds_min: i32::MAX,
        rds_max: i32::MIN,
        run_hist: vec![0; 12],
        variant_diff_bits: vec![0; 16],
        ..Default::default()
    };
    let mut sum_a = vec![(0f64, 0f64); k];
    let mut sum_a_all = vec![(0f64, 0f64); k];
    let mut sum_abs = vec![0f64; k];
    let mut sum_re = vec![0f64; k];
    let mut sum_bound = vec![0f64; k];
    let mut ncbs = vec![0u64; k];
    let mut ncbs_all = vec![0u64; k];
    let (nr, nt) = acc.map(|a| (a.1, a.2)).unwrap_or((0, 0));
    let mut accmap = vec![0f32; nr * nt * k * 2];
    let mut accn = vec![0f32; nr * nt * k];
    let (r_in, r_out) = acc.map(|a| (a.3, a.4)).unwrap_or((21.0, 59.0));
    let chunk = 64usize.max(rayon::current_num_threads() * 4) as u64;
    let mut done = 0u64;
    // The state before the very first cluster is an assumption of the generator (the drive
    // starts a recording with a run-in); take it from the sidecar when present.
    let mut carry: Option<ChanState> = Some(hint(0).unwrap_or_else(pp17::initial_state));
    let mut dump_file = dump.map(|d| (std::fs::File::create(d.0).unwrap(), d.1, d.2));
    while done < job.clusters {
        let n = chunk.min(job.clusters - done);
        let first = job.first_cluster + done;
        let mut img = std::fs::File::open(&job.out).expect("open image");
        let mut data = vec![0u8; n as usize * CLUSTER_USER];
        img.seek(SeekFrom::Start(first * CLUSTER_USER as u64)).unwrap();
        img.read_exact(&mut data).unwrap();
        // without hints fall back to sequential processing
        let have_hints = (0..n).all(|i| hint(done + i).is_some());
        let recs: Vec<ClusterRec> = if have_hints {
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let u = &data[i as usize * CLUSTER_USER..(i as usize + 1) * CLUSTER_USER];
                    let var = variants_every > 0 && (done + i) % variants_every == 0;
                    verify_cluster(job, map.as_ref(), first + i, u, hint(done + i).unwrap(), var, &link)
                })
                .collect()
        } else {
            let mut v = Vec::new();
            for i in 0..n {
                let u = &data[i as usize * CLUSTER_USER..(i as usize + 1) * CLUSTER_USER];
                let st = if job.continuous() { carry.unwrap() } else { pp17::initial_state() };
                let var = variants_every > 0 && (done + i) % variants_every == 0;
                let r = verify_cluster(job, map.as_ref(), first + i, u, st, var, &link);
                carry = Some(r.end);
                v.push(r);
            }
            v
        };
        for (i, r) in recs.iter().enumerate() {
            // chain check: the state this cluster started from must be what the previous one left
            if job.continuous() && have_hints {
                if let Some(c) = carry {
                    if hint(done + i as u64).unwrap() != c {
                        stats.chain_breaks += 1;
                    }
                }
                carry = Some(r.end);
            }
            stats.rds_min = stats.rds_min.min(r.rds_min);
            stats.rds_max = stats.rds_max.max(r.rds_max);
            for q in 0..12 {
                stats.run_hist[q] += r.run_hist[q];
            }
            if !r.variant_diff.is_empty() {
                stats.variant_clusters += 1;
                stats.designed_bits_checked += ((ecc::DESIGN_FRAMES - 1) * FRAME_CBS - 12) as u64;
                for q in 0..16 {
                    stats.variant_diff_bits[q] += r.variant_diff[q];
                }
            }
            for fr in &r.frames {
                let p = fr.pat as usize;
                let cbs_u64 = fr.cbs as u64;
                sum_a_all[p].0 += fr.re as f64;
                sum_a_all[p].1 += fr.im as f64;
                ncbs_all[p] += cbs_u64;
                if fr.designed {
                    sum_a[p].0 += fr.re as f64;
                    sum_a[p].1 += fr.im as f64;
                    sum_abs[p] += ((fr.re as f64).powi(2) + (fr.im as f64).powi(2)).sqrt();
                    sum_re[p] += fr.re as f64;
                    sum_bound[p] += fr.bound as f64;
                    ncbs[p] += cbs_u64;
                }
                if nr > 0 {
                    let ri = ((fr.r_mm as f64 - r_in) / (r_out - r_in) * nr as f64).floor();
                    if ri >= 0.0 && (ri as usize) < nr {
                        let ti = ((fr.az as f64) * nt as f64) as usize % nt;
                        let c = ri as usize * nt + ti;
                        accmap[(c * k + p) * 2] += fr.re;
                        accmap[(c * k + p) * 2 + 1] += fr.im;
                        accn[c * k + p] += fr.cbs as f32;
                    }
                }
            }
        }
        if let Some((file, d0, dn)) = dump_file.as_mut() {
            // raw written levels (i8) of selected clusters, for spectral analysis
            for i in 0..n {
                let ci = done + i;
                if ci >= *d0 && ci < *d0 + *dn {
                    let u = &data[i as usize * CLUSTER_USER..(i as usize + 1) * CLUSTER_USER];
                    let mut st = recs[i as usize].start; // the state this cluster really started from
                    let lv0 = st.level;
                    let mut cbs = Vec::new();
                    encode_cluster(job, first + i, u, &mut st, &job.strategy.strategy(), &link, &mut cbs);
                    let mut lv = lv0;
                    let bytes: Vec<u8> = cbs
                        .iter()
                        .map(|&b| {
                            if b != 0 {
                                lv = -lv;
                            }
                            lv as u8
                        })
                        .collect();
                    file.write_all(&bytes).unwrap();
                }
            }
        }
        done += n;
        stats.clusters = done;
        if progress {
            eprintln!("  verified {}/{} clusters ({:.1} s)", done, job.clusters, t0.elapsed().as_secs_f64());
        }
    }
    for p in 0..k {
        let nb = ncbs[p] as f64;
        let nb_all = ncbs_all[p] as f64;
        stats.patterns.push(PatStats {
            name: job.palette[p].name.clone(),
            period_cb: job.palette[p].period_cb,
            frames: ncbs[p] / FRAME_CBS as u64,
            amp_coherent: if nb > 0.0 { (sum_a[p].0.powi(2) + sum_a[p].1.powi(2)).sqrt() / nb } else { 0.0 },
            amp_frame: if nb > 0.0 { sum_abs[p] / nb } else { 0.0 },
            eff_vs_binary_bound: if sum_bound[p] > 0.0 { sum_re[p] / sum_bound[p] } else { 0.0 },
            amp_coherent_all: if nb_all > 0.0 {
                (sum_a_all[p].0.powi(2) + sum_a_all[p].1.powi(2)).sqrt() / nb_all
            } else {
                0.0
            },
        });
    }
    if let Some((path, _, _, _, _)) = acc {
        let mut f = std::fs::File::create(path).unwrap();
        let b1: Vec<u8> = accmap.iter().flat_map(|x| x.to_le_bytes()).collect();
        f.write_all(&b1).unwrap();
        let b2: Vec<u8> = accn.iter().flat_map(|x| x.to_le_bytes()).collect();
        f.write_all(&b2).unwrap();
    }
    stats.seconds = t0.elapsed().as_secs_f64();
    prof::dump();
    stats
}
