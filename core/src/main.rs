use rayink_core::{gen, verify};

fn usage() -> ! {
    eprintln!(
        "usage:\n  rayink-core gen <job.json> [--bis-suffix]\n  rayink-core verify <job.json> [--variants-every N] [--acc <file> <nr> <nt> <r_in_mm> <r_out_mm>] [--dump <file> <first> <count>]\n  rayink-core geom <job.json> <n> <x_max>"
    );
    std::process::exit(2)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        usage();
    }
    let text = std::fs::read_to_string(&args[2]).expect("read job file");
    let mut job: gen::Job = serde_json::from_str(&text).expect("parse job file");
    if job.threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(job.threads).build_global().unwrap();
    }
    match args[1].as_str() {
        "gen" => {
            for a in &args[3..] {
                match a.as_str() {
                    "--bis-suffix" => job.lock.bis_suffix = true,
                    _ => usage(),
                }
            }
            let st = gen::generate(&job, true);
            println!("{}", serde_json::to_string_pretty(&st).unwrap());
        }
        "verify" => {
            let mut variants_every = 0u64;
            let mut acc: Option<(String, usize, usize, f64, f64)> = None;
            let mut dump: Option<(String, u64, u64)> = None;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--variants-every" => {
                        variants_every = args[i + 1].parse().unwrap();
                        i += 2;
                    }
                    "--acc" => {
                        acc = Some((
                            args[i + 1].clone(),
                            args[i + 2].parse().unwrap(),
                            args[i + 3].parse().unwrap(),
                            args[i + 4].parse().unwrap(),
                            args[i + 5].parse().unwrap(),
                        ));
                        i += 6;
                    }
                    "--dump" => {
                        dump = Some((args[i + 1].clone(), args[i + 2].parse().unwrap(), args[i + 3].parse().unwrap()));
                        i += 4;
                    }
                    _ => usage(),
                }
            }
            let st = verify::verify(
                &job,
                variants_every,
                acc.as_ref().map(|a| (a.0.as_str(), a.1, a.2, a.3, a.4)),
                dump.as_ref().map(|d| (d.0.as_str(), d.1, d.2)),
                true,
            );
            println!("{}", serde_json::to_string_pretty(&st).unwrap());
        }
        "geom" => {
            // the spiral at n evenly spaced channel bits 0..=x_max (for tests against geometry.py)
            let n: usize = args[3].parse().unwrap();
            let x_max: f64 = args[4].parse().unwrap();
            let g = &job.geometry;
            let xs: Vec<f64> = (0..n).map(|i| x_max * i as f64 / (n - 1) as f64).collect();
            let out = serde_json::json!({
                "turns": xs.iter().map(|&x| g.turns(x)).collect::<Vec<_>>(),
                "radius_mm": xs.iter().map(|&x| g.radius_mm(x)).collect::<Vec<_>>(),
                "x_of_turns": xs.iter().map(|&x| g.x_of_turns(g.turns(x))).collect::<Vec<_>>(),
            });
            println!("{}", out);
        }
        _ => usage(),
    }
}
