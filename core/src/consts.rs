//! BD-R/RE (25 GB) physical-format constants. Sources are listed in
//! `rayink/ref/bdconst.py`; both files must agree (checked by tests).

pub const FRAME_BYTES: usize = 155;
pub const FRAME_DATA_BITS: usize = 1240;
pub const FRAME_IN_BITS: usize = 1268; // data bits + 28 DC control bits
pub const FRAME_CBS: usize = 1932;
pub const SYNC_CBS: usize = 30;
pub const DC_PER_FRAME: usize = 28;
pub const BLOCK_CBS: usize = 69;
pub const FRAMES: usize = 496;
pub const FRAMES_PER_AU: usize = 31;
pub const CLUSTER_CBS: usize = FRAME_CBS * FRAMES;
pub const RUN_IN_CBS: usize = 2760;
pub const RUN_OUT_CBS: usize = 1104;
pub const RUB_CBS: usize = CLUSTER_CBS + RUN_IN_CBS + RUN_OUT_CBS;

pub const SECTOR_USER: usize = 2048;
pub const SECTOR_BYTES: usize = 2052;
pub const SECTORS: usize = 32;
pub const CLUSTER_USER: usize = SECTOR_USER * SECTORS;
pub const DATA_BLOCK_BYTES: usize = SECTOR_BYTES * SECTORS; // 65664

pub const LDC_N: usize = 248;
pub const LDC_K: usize = 216;
pub const LDC_CW: usize = 304;
pub const LDC_COLS: usize = 152;
pub const BIS_N: usize = 62;
pub const BIS_K: usize = 30;
pub const BIS_CW: usize = 24;
pub const BIS_BYTE_POS: [usize; 3] = [38, 77, 116];

/// index (inside the 1268-bit modulator stream of a frame) of DC bit j
#[inline]
pub const fn dc_pos(j: usize) -> usize {
    25 + 46 * j
}

/// byte index inside the 155-byte row of LDC column v (0..151)
#[inline]
pub const fn ldc_byte_pos(v: usize) -> usize {
    v + v / 38
}

pub const SYNC_ORDER: [u8; 31] =
    [0, 1, 2, 3, 3, 1, 4, 1, 5, 5, 4, 3, 4, 6, 6, 3, 5, 3, 2, 2, 5, 6, 5, 1, 1, 6, 2, 6, 4, 4, 2];
pub const SYNC_ID: [[u8; 6]; 7] = [
    [0, 0, 0, 0, 0, 1],
    [0, 1, 0, 0, 1, 0],
    [1, 0, 1, 0, 0, 0],
    [1, 0, 0, 0, 0, 1],
    [0, 0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0, 1],
    [0, 1, 0, 0, 0, 0],
];
/// "#01 010 000 000 010 000 000 010" without the leading '#'
pub const SYNC_BODY_TAIL: [u8; 23] = [0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0];

/// 30 channel bits of the sync of frame `frame_no` (0..495)
pub fn sync_bits(frame_no: usize, terminated: bool) -> [u8; SYNC_CBS] {
    let mut s = [0u8; SYNC_CBS];
    s[0] = terminated as u8;
    s[1..24].copy_from_slice(&SYNC_BODY_TAIL);
    s[24..30].copy_from_slice(&SYNC_ID[SYNC_ORDER[frame_no % FRAMES_PER_AU] as usize]);
    s
}

/// stream index (0..1267) of frame data bit d (0..1239)
#[inline]
pub const fn stream_of_data(d: usize) -> usize {
    if d < 25 {
        d
    } else {
        d + 1 + (d - 25) / 45
    }
}
