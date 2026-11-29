//! Opt-in timing counters (RAYINK_PROF=1).  Off by default and free when off.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

pub static ON: AtomicBool = AtomicBool::new(false);

macro_rules! counters {
    ($($name:ident),* $(,)?) => {
        $(pub static $name: AtomicU64 = AtomicU64::new(0);)*
    };
}

counters!(
    T_DESIGN,
    T_TARGET,
    T_PLAN,
    T_TRANSFER,
    T_SOLVE,
    T_PATH,
    T_MEMO,
    T_MERGE,
    T_TRACE,
    T_FINISH,
    T_BRIDGE,
    T_LDC,
    T_USER,
    T_ECC,
    T_MOD,
    T_SCALL_XFER,
    T_SCALL_DIRECT,
    T_DEND,
    T_DREP,
    T_VENC,
    T_VMEAS,
    T_VVAR,
    T_VECC,
    N_VENC,
    N_VVAR,
    N_DESIGN,
    N_FINISH,
    N_SOLVE,
    N_TRANSFER,
    N_PATH,
    N_MEMO_HIT,
    N_MEMO_MISS,
    N_DIRECT,
    N_STATES,
    N_LAYERS,
    N_CAND,
    N_SCALL_XFER,
    N_SCALL_DIRECT,
    N_DEND,
    N_DEND_PASS,
    N_REPAIR,
    N_MAXNEXT,
    N_SPEC_HIT,
    N_SPEC_MISS,
);

pub fn init() {
    ON.store(std::env::var_os("RAYINK_PROF").is_some(), Ordering::Relaxed);
}

#[inline]
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

pub struct Timer {
    c: &'static AtomicU64,
    t: Option<Instant>,
}

#[inline]
pub fn timer(c: &'static AtomicU64) -> Timer {
    Timer { c, t: if on() { Some(Instant::now()) } else { None } }
}

impl Drop for Timer {
    #[inline]
    fn drop(&mut self) {
        if let Some(t) = self.t {
            self.c.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

#[inline]
pub fn count(c: &AtomicU64) {
    if on() {
        c.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn add(c: &AtomicU64, n: u64) {
    if on() {
        c.fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub fn max(c: &AtomicU64, n: u64) {
    if on() {
        c.fetch_max(n, Ordering::Relaxed);
    }
}

pub fn dump() {
    if !on() {
        return;
    }
    let ms = |c: &AtomicU64| c.load(Ordering::Relaxed) as f64 / 1e6;
    let n = |c: &AtomicU64| c.load(Ordering::Relaxed);
    eprintln!(
        "RAYINK_PROF time_ms design {:.1} target {:.1} plan {:.1} transfer {:.1} solve {:.1} path {:.1} \
         memo {:.1} merge {:.1} trace {:.1} finish {:.1} bridge {:.1} ldc {:.1} user {:.1} ecc {:.1} mod {:.1}",
        ms(&T_DESIGN),
        ms(&T_TARGET),
        ms(&T_PLAN),
        ms(&T_TRANSFER),
        ms(&T_SOLVE),
        ms(&T_PATH),
        ms(&T_MEMO),
        ms(&T_MERGE),
        ms(&T_TRACE),
        ms(&T_FINISH),
        ms(&T_BRIDGE),
        ms(&T_LDC),
        ms(&T_USER),
        ms(&T_ECC),
        ms(&T_MOD),
    );
    eprintln!(
        "RAYINK_PROF count design {} finish {} solve {} transfer {} path {} hit {} miss {} direct {} dend {}",
        n(&N_DESIGN),
        n(&N_FINISH),
        n(&N_SOLVE),
        n(&N_TRANSFER),
        n(&N_PATH),
        n(&N_MEMO_HIT),
        n(&N_MEMO_MISS),
        n(&N_DIRECT),
        n(&N_DEND),
    );
    eprintln!("RAYINK_PROF direct end-loop {:.1} ms, repairs {:.1} ms", ms(&T_DEND), ms(&T_DREP));
    eprintln!("RAYINK_PROF ends {} pass {} repairs {}", n(&N_DEND), n(&N_DEND_PASS), n(&N_REPAIR));
    eprintln!("RAYINK_PROF max boundary set before prune {}", n(&N_MAXNEXT));
    eprintln!(
        "RAYINK_PROF verify enc {:.1} ms ({}), measure {:.1} ms, variants {:.1} ms ({}), ecc-in-enc {:.1} ms",
        ms(&T_VENC),
        n(&N_VENC),
        ms(&T_VMEAS),
        ms(&T_VVAR),
        n(&N_VVAR),
        ms(&T_VECC),
    );
    eprintln!(
        "RAYINK_PROF solve-sites xfer {:.1} ms / {} calls, direct {:.1} ms / {} calls",
        ms(&T_SCALL_XFER),
        n(&N_SCALL_XFER),
        ms(&T_SCALL_DIRECT),
        n(&N_SCALL_DIRECT),
    );
    let (spec_hit, spec_miss) = (n(&N_SPEC_HIT), n(&N_SPEC_MISS));
    if spec_hit + spec_miss > 0 {
        eprintln!(
            "RAYINK_PROF parallel_finish hit {} miss {} ({:.1}% hit)",
            spec_hit,
            spec_miss,
            100.0 * spec_hit as f64 / (spec_hit + spec_miss) as f64,
        );
    }
    eprintln!(
        "RAYINK_PROF work states {} layers {} cand {}  (per solve: {:.1} states, {:.1} layers, {:.1} cand)",
        n(&N_STATES),
        n(&N_LAYERS),
        n(&N_CAND),
        n(&N_STATES) as f64 / n(&N_SOLVE).max(1) as f64,
        n(&N_LAYERS) as f64 / n(&N_SOLVE).max(1) as f64,
        n(&N_CAND) as f64 / n(&N_SOLVE).max(1) as f64,
    );
}
