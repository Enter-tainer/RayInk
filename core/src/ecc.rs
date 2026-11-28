//! EDC, scrambler, LDC/BIS interleaving and cluster assembly.
//! Mirrors `rayink/ref/bdecc.py` (the Python reference).

use crate::consts::*;
use crate::gf::{rs32, rs4};
use std::sync::OnceLock;

// ------------------------------------------------------------------ EDC ----
const EDC_POLY: u32 = 0x8000_0011; // x^32 + x^31 + x^4 + 1

fn edc_table() -> &'static [u32; 256] {
    static T: OnceLock<[u32; 256]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0u32; 256];
        for i in 0..256u32 {
            let mut c = i << 24;
            for _ in 0..8 {
                c = if c & 0x8000_0000 != 0 { (c << 1) ^ EDC_POLY } else { c << 1 };
            }
            t[i as usize] = c;
        }
        t
    })
}

pub fn edc(data: &[u8]) -> u32 {
    let t = edc_table();
    let mut c = 0u32;
    for &b in data {
        c = (c << 8) ^ t[((c >> 24) as u8 ^ b) as usize];
    }
    c
}

// ------------------------------------------------------------ scrambler ----
pub fn scramble_seq(psn: u32) -> [u8; SECTOR_BYTES] {
    let mut sr: u16 = 0x8000 | ((psn >> 5) & 0x7FFF) as u16;
    let mut out = [0u8; SECTOR_BYTES];
    for o in out.iter_mut() {
        *o = sr as u8;
        for _ in 0..8 {
            let lsb = ((sr >> 15) ^ (sr >> 14) ^ (sr >> 12) ^ (sr >> 3)) & 1;
            sr = (sr << 1) | lsb;
        }
    }
    out
}

// ------------------------------------------------------------ positions ----
/// LDC block (row n 0..247, column l 0..303) -> LDC cluster (row u, column v)
#[inline]
pub fn ldc_pos(n: usize, l: usize) -> (usize, usize) {
    (2 * n + (l & 1), (l / 2 + 3 * LDC_COLS * 2 - 3 * n) % LDC_COLS)
}

/// data-block linear index k (0..65663) -> LDC cluster (row u, column v)
#[inline]
pub fn db_pos(k: usize) -> (usize, usize) {
    ldc_pos(k % LDC_K, k / LDC_K)
}

/// BIS block (row n 0..61, column c 0..23) -> (cluster row, BIS column)
#[inline]
pub fn bis_pos(n: usize, c: usize) -> (usize, usize) {
    let r = n / 2;
    let unit = (r + 8 * 8 - c / 3) % 8 + 8 * (n % 2);
    (FRAMES_PER_AU * unit + r, (c + r) % 3)
}

/// address field m (0..15), byte x (0..8) -> BIS block (row, column)
#[inline]
pub fn af_pos(m: usize, x: usize) -> (usize, usize) {
    let g = x / 3;
    (2 * g + m / 8, 3 * ((g + 16 - m) % 8) + (x % 3 + 3 - g) % 3)
}

// ------------------------------------------------------------------ BIS ----
/// The three BIS bytes of every frame of the cluster starting at `psn`.
pub fn bis_cluster(psn: u32, flags: u8) -> Vec<[u8; 3]> {
    let mut blk = [[0u8; BIS_CW]; BIS_N];
    for m in 0..16 {
        let aun = (psn & !31) + 2 * m as u32;
        let mut af = [0u8; 9];
        af[..4].copy_from_slice(&aun.to_be_bytes());
        af[4] = flags;
        let (info, par) = af.split_at_mut(5);
        rs4().parity(info.iter().copied(), par);
        for (x, &b) in af.iter().enumerate() {
            let (n, c) = af_pos(m, x);
            blk[n][c] = b;
        }
    }
    let mut par = [0u8; 32];
    for c in 0..BIS_CW {
        rs32().parity((0..BIS_K).map(|n| blk[n][c]), &mut par);
        for j in 0..32 {
            blk[BIS_K + j][c] = par[j];
        }
    }
    let mut out = vec![[0u8; 3]; FRAMES];
    for n in 0..BIS_N {
        for c in 0..BIS_CW {
            let (row, e) = bis_pos(n, c);
            out[row][e] = blk[n][c];
        }
    }
    out
}

// -------------------------------------------------------------- cluster ----
/// user data (65536 bytes) -> scrambled data block stream (65664 bytes)
pub fn scrambled_stream(user: &[u8], psn: u32) -> Vec<u8> {
    assert_eq!(user.len(), CLUSTER_USER);
    let seq = scramble_seq(psn);
    let mut out = vec![0u8; DATA_BLOCK_BYTES];
    for s in 0..SECTORS {
        let src = &user[s * SECTOR_USER..(s + 1) * SECTOR_USER];
        let dst = &mut out[s * SECTOR_BYTES..(s + 1) * SECTOR_BYTES];
        dst[..SECTOR_USER].copy_from_slice(src);
        dst[SECTOR_USER..].copy_from_slice(&edc(src).to_be_bytes());
        for (d, q) in dst.iter_mut().zip(seq.iter()) {
            *d ^= q;
        }
    }
    out
}

/// scrambled stream -> LDC cluster, row-major [496][152]
pub fn ldc_cluster(stream: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; FRAMES * LDC_COLS];
    let mut par = [0u8; 32];
    for l in 0..LDC_CW {
        let col = &stream[l * LDC_K..(l + 1) * LDC_K];
        for (n, &b) in col.iter().enumerate() {
            let (u, v) = ldc_pos(n, l);
            out[u * LDC_COLS + v] = b;
        }
        rs32().parity(col.iter().copied(), &mut par);
        for j in 0..32 {
            let (u, v) = ldc_pos(LDC_K + j, l);
            out[u * LDC_COLS + v] = par[j];
        }
    }
    out
}

/// merge LDC cluster and BIS columns into ECC cluster rows [496][155]
pub fn merge_rows(ldc: &[u8], bis: &[[u8; 3]]) -> Vec<u8> {
    let mut out = vec![0u8; FRAMES * FRAME_BYTES];
    for u in 0..FRAMES {
        let row = &mut out[u * FRAME_BYTES..(u + 1) * FRAME_BYTES];
        for v in 0..LDC_COLS {
            row[ldc_byte_pos(v)] = ldc[u * LDC_COLS + v];
        }
        for e in 0..3 {
            row[BIS_BYTE_POS[e]] = bis[u][e];
        }
    }
    out
}

/// Standard drive-side encoding: user data -> ECC cluster rows [496][155].
pub fn ecc_cluster(user: &[u8], psn: u32, flags: u8) -> Vec<u8> {
    merge_rows(&ldc_cluster(&scrambled_stream(user, psn)), &bis_cluster(psn, flags))
}

// ------------------------------------------------- inverse (generator) -----
/// Number of leading frames whose LDC bytes are fully controllable.
pub const DESIGN_FRAMES: usize = 431;

pub struct Fixers {
    /// per sector: offsets (inside the 2048 user bytes) of the 4 sacrificed bytes
    pub offs: [[usize; 4]; SECTORS],
    /// per sector: inverse of the 32x32 GF(2) map fixer bits -> EDC (row i = bitmask)
    inv: Vec<[u32; 32]>,
}

fn edc_shift_zero_bytes(mut c: u32, n: usize) -> u32 {
    let t = edc_table();
    for _ in 0..n {
        c = (c << 8) ^ t[(c >> 24) as usize];
    }
    c
}

fn invert32(m: &[u32; 32]) -> Option<[u32; 32]> {
    // m[j] = image (EDC) of unknown bit j; find inv with: x = XOR_{i: e bit i} inv[i]
    // Build rows: for output bit i, row_i = mask of unknowns j having bit i.
    let mut a = [0u64; 32];
    for i in 0..32 {
        let mut row = 0u64;
        for j in 0..32 {
            if (m[j] >> i) & 1 == 1 {
                row |= 1 << j;
            }
        }
        a[i] = row | (1u64 << (32 + i));
    }
    for col in 0..32 {
        let piv = (col..32).find(|&r| (a[r] >> col) & 1 == 1)?;
        a.swap(col, piv);
        for r in 0..32 {
            if r != col && (a[r] >> col) & 1 == 1 {
                a[r] ^= a[col];
            }
        }
    }
    // now unknown j = XOR of e bits in (a[j] >> 32)
    let mut inv = [0u32; 32];
    for j in 0..32 {
        let mask = (a[j] >> 32) as u32;
        for i in 0..32 {
            if (mask >> i) & 1 == 1 {
                inv[i] |= 1 << j;
            }
        }
    }
    Some(inv)
}

pub fn fixers() -> &'static Fixers {
    static F: OnceLock<Fixers> = OnceLock::new();
    F.get_or_init(|| {
        let mut offs = [[0usize; 4]; SECTORS];
        let mut inv = Vec::new();
        for s in 0..SECTORS {
            // candidates: user bytes of this sector that land in frame 431 (row 215, odd column)
            let cand: Vec<usize> =
                (0..SECTOR_USER).filter(|&j| db_pos(s * SECTOR_BYTES + j).0 == DESIGN_FRAMES).collect();
            assert!(cand.len() >= 4, "sector {} has only {} late bytes", s, cand.len());
            let mut found = false;
            'outer: for start in 0..=cand.len() - 4 {
                let o = [cand[start], cand[start + 1], cand[start + 2], cand[start + 3]];
                let mut m = [0u32; 32];
                for (q, &j) in o.iter().enumerate() {
                    for b in 0..8 {
                        let c = edc(&[1u8 << (7 - b)]);
                        m[q * 8 + b] = edc_shift_zero_bytes(c, SECTOR_USER - 1 - j);
                    }
                }
                if let Some(iv) = invert32(&m) {
                    offs[s] = o;
                    inv.push(iv);
                    found = true;
                    break 'outer;
                }
            }
            assert!(found, "no invertible fixer set for sector {}", s);
        }
        Fixers { offs, inv }
    })
}

/// Given the wanted LDC cluster (row-major [496][152]; only rows 0..=431 are read,
/// and the fixer bytes inside row 431 are ignored) return the user data whose
/// encoding reproduces every wanted byte of rows 0..=430 exactly.
pub fn solve_user(ldc_wanted: &[u8], psn: u32) -> Vec<u8> {
    let fx = fixers();
    let seq = scramble_seq(psn);
    let mut user = vec![0u8; CLUSTER_USER];
    for s in 0..SECTORS {
        let mut sec = [0u8; SECTOR_BYTES];
        for j in 0..SECTOR_BYTES {
            let (u, v) = db_pos(s * SECTOR_BYTES + j);
            sec[j] = ldc_wanted[u * LDC_COLS + v] ^ seq[j];
        }
        for &o in &fx.offs[s] {
            sec[o] = 0;
        }
        let target = u32::from_be_bytes([sec[2048], sec[2049], sec[2050], sec[2051]]);
        let e = edc(&sec[..SECTOR_USER]) ^ target;
        let iv = &fx.inv[s];
        let mut x = 0u32;
        for i in 0..32 {
            if (e >> i) & 1 == 1 {
                x ^= iv[i];
            }
        }
        for (q, &o) in fx.offs[s].iter().enumerate() {
            let mut b = 0u8;
            for k in 0..8 {
                if (x >> (q * 8 + k)) & 1 == 1 {
                    b |= 1 << (7 - k);
                }
            }
            sec[o] = b;
        }
        debug_assert_eq!(edc(&sec[..SECTOR_USER]), target);
        user[s * SECTOR_USER..(s + 1) * SECTOR_USER].copy_from_slice(&sec[..SECTOR_USER]);
    }
    user
}
