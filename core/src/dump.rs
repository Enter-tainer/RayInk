//! Optional recording and replay of block-solver requests.
//!
//! `RAYINK_DUMP=<path> RAYINK_DUMPN=<n> rayink-core gen ...` appends the first n solve
//! requests (exactly the `BlockSpec` + start list the planner asked for) to a binary
//! file.  `blkbench <file> [repeat]` replays them single-threaded, which makes solver
//! changes measurable without the noise of the full pipeline.

use crate::block::{BlockSpec, BState};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::{Mutex, OnceLock};

pub struct OwnedSpec {
    pub nbits: u8,
    pub sync: Option<[u8; crate::consts::SYNC_CBS]>,
    pub c: Vec<f32>,
    pub fixed: Vec<u8>,
    pub sig: i32,
    pub gm: i32,
    pub gs: i32,
    pub rds_max: i32,
    pub cap: Option<(i32, i32)>,
    pub m2_in: Option<i32>,
    pub emargin: i32,
    pub end_req: Option<BState>,
    pub end_level: Option<i32>,
    pub beam: f32,
    pub starts: Vec<(BState, f32)>,
}

impl OwnedSpec {
    pub fn spec(&self) -> BlockSpec<'_> {
        BlockSpec {
            c: &self.c,
            sync: self.sync,
            fixed: &self.fixed,
            sig: self.sig,
            gm: self.gm,
            gs: self.gs,
            rds_max: self.rds_max,
            cap: self.cap,
            m2_in: self.m2_in,
            emargin: self.emargin,
            end_req: self.end_req,
            end_level: self.end_level,
            beam: self.beam,
        }
    }
}

struct DumpState {
    out: BufWriter<File>,
    left: u32,
    skip: u32,
}

fn dump_state() -> Option<&'static Mutex<DumpState>> {
    static S: OnceLock<Option<Mutex<DumpState>>> = OnceLock::new();
    S.get_or_init(|| {
        let path = std::env::var_os("RAYINK_DUMP")?;
        let n: u32 = std::env::var("RAYINK_DUMPN").ok().and_then(|s| s.parse().ok()).unwrap_or(1000);
        let skip: u32 = std::env::var("RAYINK_DUMPSKIP").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let f = File::create(path).ok()?;
        let mut out = BufWriter::new(f);
        out.write_all(b"CGSOLVES").ok()?;
        out.write_all(&0u32.to_le_bytes()).ok()?; // count, patched on drop is not possible; caller reads until EOF
        Some(Mutex::new(DumpState { out, left: n, skip }))
    })
    .as_ref()
}

fn put_i32(w: &mut impl Write, v: i32) {
    w.write_all(&v.to_le_bytes()).unwrap();
}
fn put_u32(w: &mut impl Write, v: u32) {
    w.write_all(&v.to_le_bytes()).unwrap();
}
fn put_i16(w: &mut impl Write, v: i16) {
    w.write_all(&v.to_le_bytes()).unwrap();
}
fn put_state(w: &mut impl Write, s: &BState) {
    w.write_all(&[s.prev, s.level as u8, s.a, s.fl]).unwrap();
    put_i16(w, s.rds);
    put_i16(w, s.m2);
}

pub fn maybe_dump(sp: &BlockSpec, starts: &[(BState, f32)]) {
    let Some(m) = dump_state() else { return };
    let mut g = m.lock().unwrap();
    if g.skip > 0 {
        g.skip -= 1;
        return;
    }
    if g.left == 0 {
        return;
    }
    g.left -= 1;
    let w = &mut g.out;
    w.write_all(&[sp.fixed.len() as u8, sp.sync.is_some() as u8]).unwrap();
    if let Some(s) = &sp.sync {
        w.write_all(s).unwrap();
    }
    put_u32(w, sp.c.len() as u32);
    for &v in sp.c {
        w.write_all(&v.to_le_bytes()).unwrap();
    }
    put_u32(w, sp.fixed.len() as u32);
    w.write_all(sp.fixed).unwrap();
    put_i32(w, sp.sig);
    put_i32(w, sp.gm);
    put_i32(w, sp.gs);
    put_i32(w, sp.rds_max);
    match sp.cap {
        Some((a, b)) => {
            w.write_all(&[1]).unwrap();
            put_i32(w, a);
            put_i32(w, b);
        }
        None => w.write_all(&[0]).unwrap(),
    }
    match sp.m2_in {
        Some(v) => {
            w.write_all(&[1]).unwrap();
            put_i32(w, v);
        }
        None => w.write_all(&[0]).unwrap(),
    }
    put_i32(w, sp.emargin);
    match &sp.end_req {
        Some(s) => {
            w.write_all(&[1]).unwrap();
            put_state(w, s);
        }
        None => w.write_all(&[0]).unwrap(),
    }
    match sp.end_level {
        Some(v) => {
            w.write_all(&[1]).unwrap();
            put_i32(w, v);
        }
        None => w.write_all(&[0]).unwrap(),
    }
    w.write_all(&sp.beam.to_le_bytes()).unwrap();
    put_u32(w, starts.len() as u32);
    for (s, sc) in starts {
        w.write_all(&sc.to_le_bytes()).unwrap();
        put_state(w, s);
    }
    // statics are not dropped at process exit, so the buffer has to reach the file
    g.out.flush().unwrap();
}

pub fn read_specs(path: &str) -> Vec<OwnedSpec> {
    let data = std::fs::read(path).expect("read dump");
    assert_eq!(&data[..8], b"CGSOLVES", "not a solve dump");
    let mut p = 12usize; // magic + (unused) count word
    let rd_u32 = |p: &mut usize| -> u32 {
        let v = u32::from_le_bytes(data[*p..*p + 4].try_into().unwrap());
        *p += 4;
        v
    };
    let rd_i32 = |p: &mut usize| -> i32 {
        let v = i32::from_le_bytes(data[*p..*p + 4].try_into().unwrap());
        *p += 4;
        v
    };
    let rd_i16 = |p: &mut usize| -> i16 {
        let v = i16::from_le_bytes(data[*p..*p + 2].try_into().unwrap());
        *p += 2;
        v
    };
    let rd_state = |p: &mut usize| -> BState {
        let s = BState {
            prev: data[*p],
            level: data[*p + 1] as i8,
            a: data[*p + 2],
            fl: data[*p + 3],
            rds: 0,
            m2: 0,
        };
        *p += 4;
        let rds = rd_i16(p);
        let m2 = rd_i16(p);
        BState { rds, m2, ..s }
    };
    let mut out = Vec::new();
    let n = data.len();
    while p < n {
        let nbits = data[p];
        let has_sync = data[p + 1] != 0;
        p += 2;
        let sync = if has_sync {
            let mut s = [0u8; crate::consts::SYNC_CBS];
            s.copy_from_slice(&data[p..p + crate::consts::SYNC_CBS]);
            p += crate::consts::SYNC_CBS;
            Some(s)
        } else {
            None
        };
        let clen = rd_u32(&mut p) as usize;
        let mut c = Vec::with_capacity(clen);
        for _ in 0..clen {
            c.push(f32::from_le_bytes(data[p..p + 4].try_into().unwrap()));
            p += 4;
        }
        let flen = rd_u32(&mut p) as usize;
        let fixed = data[p..p + flen].to_vec();
        p += flen;
        let sig = rd_i32(&mut p);
        let gm = rd_i32(&mut p);
        let gs = rd_i32(&mut p);
        let rds_max = rd_i32(&mut p);
        let cap = if data[p] != 0 {
            p += 1;
            let a = rd_i32(&mut p);
            let b = rd_i32(&mut p);
            Some((a, b))
        } else {
            p += 1;
            None
        };
        let m2_in = if data[p] != 0 {
            p += 1;
            Some(rd_i32(&mut p))
        } else {
            p += 1;
            None
        };
        let emargin = rd_i32(&mut p);
        let end_req = if data[p] != 0 {
            p += 1;
            Some(rd_state(&mut p))
        } else {
            p += 1;
            None
        };
        let end_level = if data[p] != 0 {
            p += 1;
            Some(rd_i32(&mut p))
        } else {
            p += 1;
            None
        };
        let beam = f32::from_le_bytes(data[p..p + 4].try_into().unwrap());
        p += 4;
        let ns = rd_u32(&mut p) as usize;
        let mut starts = Vec::with_capacity(ns);
        for _ in 0..ns {
            let sc = f32::from_le_bytes(data[p..p + 4].try_into().unwrap());
            p += 4;
            starts.push((rd_state(&mut p), sc));
        }
        out.push(OwnedSpec {
            nbits,
            sync,
            c,
            fixed,
            sig,
            gm,
            gs,
            rds_max,
            cap,
            m2_in,
            emargin,
            end_req,
            end_level,
            beam,
            starts,
        });
    }
    out
}
