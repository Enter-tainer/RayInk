//! GF(2^8) (poly 0x11D) and systematic Reed-Solomon parity for the BD codes.

use std::sync::OnceLock;

pub struct Gf {
    pub exp: [u8; 512],
    pub log: [u16; 256],
}

pub fn gf() -> &'static Gf {
    static G: OnceLock<Gf> = OnceLock::new();
    G.get_or_init(|| {
        let mut exp = [0u8; 512];
        let mut log = [0u16; 256];
        let mut x: u16 = 1;
        for i in 0..255 {
            exp[i] = x as u8;
            log[x as usize] = i as u16;
            x <<= 1;
            if x & 0x100 != 0 {
                x ^= 0x11D;
            }
        }
        for i in 255..510 {
            exp[i] = exp[i - 255];
        }
        Gf { exp, log }
    })
}

#[inline]
pub fn mul(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        0
    } else {
        let g = gf();
        g.exp[g.log[a as usize] as usize + g.log[b as usize] as usize]
    }
}

/// RS code with generator roots alpha^0..alpha^(nroots-1); parity via a
/// byte-indexed feedback table (LFSR division).
pub struct Rs {
    pub nroots: usize,
    /// table[fb] = fb * g[1..=nroots]
    table: Vec<[u8; 32]>,
    table64: Vec<[u64; 4]>,
}

impl Rs {
    pub fn new(nroots: usize) -> Rs {
        assert!(nroots <= 32);
        let g = gf();
        let mut gen = vec![1u8];
        for i in 0..nroots {
            let root = g.exp[i];
            let mut next = vec![0u8; gen.len() + 1];
            for (j, &c) in gen.iter().enumerate() {
                next[j] ^= c;
                next[j + 1] ^= mul(c, root);
            }
            gen = next;
        }
        let mut table = vec![[0u8; 32]; 256];
        for fb in 0..256usize {
            for j in 0..nroots {
                table[fb][j] = mul(fb as u8, gen[j + 1]);
            }
        }
        let table64 = table
            .iter()
            .map(|t| {
                let mut w = [0u64; 4];
                for j in 0..4 {
                    w[j] = u64::from_le_bytes(t[8 * j..8 * j + 8].try_into().unwrap());
                }
                w
            })
            .collect();
        Rs { nroots, table, table64 }
    }

    /// parity of `data` (any length), written to `out[..nroots]`
    pub fn parity(&self, data: impl Iterator<Item = u8>, out: &mut [u8]) {
        let n = self.nroots;
        if n == 32 {
            // register as 4 little-endian u64 words: byte j of the register = byte j of the words
            let mut w = [0u64; 4];
            for d in data {
                let fb = d ^ (w[0] as u8);
                let t = &self.table64[fb as usize];
                w[0] = ((w[0] >> 8) | (w[1] << 56)) ^ t[0];
                w[1] = ((w[1] >> 8) | (w[2] << 56)) ^ t[1];
                w[2] = ((w[2] >> 8) | (w[3] << 56)) ^ t[2];
                w[3] = (w[3] >> 8) ^ t[3];
            }
            for j in 0..4 {
                out[8 * j..8 * j + 8].copy_from_slice(&w[j].to_le_bytes());
            }
            return;
        }
        let mut reg = [0u8; 32];
        for d in data {
            let fb = d ^ reg[0];
            let t = &self.table[fb as usize];
            for j in 0..n - 1 {
                reg[j] = reg[j + 1] ^ t[j];
            }
            reg[n - 1] = t[n - 1];
        }
        out[..n].copy_from_slice(&reg[..n]);
    }
}

pub fn rs32() -> &'static Rs {
    static R: OnceLock<Rs> = OnceLock::new();
    R.get_or_init(|| Rs::new(32))
}

pub fn rs4() -> &'static Rs {
    static R: OnceLock<Rs> = OnceLock::new();
    R.get_or_init(|| Rs::new(4))
}
