"""User data  ->  ECC cluster (496 rows x 155 bytes), per the BD-R/RE format.

Pipeline (one cluster = 32 sectors = 64 KiB of user data):
  sector (2048 B) + EDC (4 B)  -> scramble -> data block 216 x 304 (column-major)
  -> + LDC parity (RS(248,216) per column) -> interleave to 496 x 152
  -> merge with the 3 BIS columns -> 496 x 155.

EDC and scrambler match redumper's real-disc-validated implementation
(refs/redumper); interleave formulas are the ones of ISO/IEC 30190 as
reconstructed from [P375] and from FIG. 1 of US 7,555,698 (BIS block).
"""
import numpy as np
from . import gf256
from .bdconst import *

# ---------------------------------------------------------------- EDC --------
_EDC_POLY = 0x80000011          # x^32 + x^31 + x^4 + 1, MSB first, init 0
_EDC_TAB = np.zeros(256, dtype=np.uint32)
for _i in range(256):
    _c = _i << 24
    for _ in range(8):
        _c = ((_c << 1) ^ _EDC_POLY) & 0xFFFFFFFF if _c & 0x80000000 else (_c << 1) & 0xFFFFFFFF
    _EDC_TAB[_i] = _c


def edc(data):
    c = 0
    tab = _EDC_TAB
    for b in bytes(data):
        c = ((c << 8) & 0xFFFFFFFF) ^ int(tab[(c >> 24) ^ b])
    return c


# ---------------------------------------------------------- scrambler --------
def scramble_seq(psn, n=SECTOR_BYTES):
    """Scrambling bytes for any sector of the cluster containing `psn`."""
    sr = 0x8000 | ((psn >> 5) & 0x7FFF)
    out = np.empty(n, dtype=np.uint8)
    for k in range(n):
        out[k] = sr & 0xFF
        for _ in range(8):
            lsb = ((sr >> 15) ^ (sr >> 14) ^ (sr >> 12) ^ (sr >> 3)) & 1
            sr = ((sr << 1) | lsb) & 0xFFFF
    return out


# ------------------------------------------------------ index maps -----------
# data-block linear index k (0..65663) -> (LDC-block row N, column L)
_k = np.arange(SECTOR_BYTES * SECTORS_PER_CLUSTER)
DB_ROW = _k % LDC_K
DB_COL = _k // LDC_K


def ldc_pos(N, L):
    """LDC block (row N 0..247, column L 0..303) -> LDC cluster (row u, column v)."""
    u = 2 * N + (L % 2)
    v = (L // 2 - 3 * N) % LDC_COLS
    return u, v


# position of every data-block byte inside the LDC cluster
DB_U, DB_V = ldc_pos(DB_ROW, DB_COL)
# LDC column v (0..151) -> byte index inside the 155-byte row
LDC_BYTE_POS = np.array([v + v // 38 for v in range(LDC_COLS)])
assert not set(LDC_BYTE_POS) & set(BIS_BYTE_POS)


def bis_pos(N, C):
    """BIS block (row N 0..61, column C 0..23) -> (cluster row, BIS column e)."""
    r = N // 2
    unit = (r - C // 3) % 8 + 8 * (N % 2)
    e = (C + r) % 3
    return FRAMES_PER_AU * unit + r, e


def af_pos(m, x):
    """Address field m (0..15), byte x (0..8) -> BIS block (row N, column C)."""
    g = x // 3
    return 2 * g + m // 8, 3 * ((g - m) % 8) + (x % 3 - g) % 3


# --------------------------------------------------------------- BIS ---------
def bis_cluster(psn, flags=0, user_control=None):
    """The three BIS columns of a cluster: array (496, 3)."""
    blk = np.zeros((BIS_N, BIS_CODEWORDS), dtype=np.uint8)
    for m in range(AU_PER_CLUSTER):
        aun = (psn & ~31) + 2 * m
        af = np.array([(aun >> 24) & 255, (aun >> 16) & 255, (aun >> 8) & 255, aun & 255,
                       flags & 255], dtype=np.uint8)
        af = np.concatenate([af, gf256.AF.parity(af)])
        for x in range(9):
            N, C = af_pos(m, x)
            blk[N, C] = af[x]
    if user_control is not None:           # 32 units x 18 bytes, column-major in rows 6..29
        uc = np.asarray(user_control, dtype=np.uint8).reshape(-1)
        blk[6:30, :] = uc.reshape(BIS_CODEWORDS, 24).T
    blk[BIS_K:, :] = gf256.BIS.parity(blk[:BIS_K, :].T).T
    out = np.zeros((FRAMES_PER_CLUSTER, BIS_COLS), dtype=np.uint8)
    N, C = np.meshgrid(np.arange(BIS_N), np.arange(BIS_CODEWORDS), indexing="ij")
    row, e = bis_pos(N, C)
    out[row, e] = blk
    return out


# ------------------------------------------------------------ cluster --------
def ldc_cluster_from_datablock(stream):
    """65664 scrambled bytes (32 x 2052) -> LDC cluster (496, 152)."""
    blk = np.zeros((LDC_N, LDC_CODEWORDS), dtype=np.uint8)
    blk[:LDC_K, :] = np.asarray(stream, dtype=np.uint8).reshape(LDC_CODEWORDS, LDC_K).T
    blk[LDC_K:, :] = gf256.LDC.parity(blk[:LDC_K, :].T).T
    out = np.zeros((FRAMES_PER_CLUSTER, LDC_COLS), dtype=np.uint8)
    N, L = np.meshgrid(np.arange(LDC_N), np.arange(LDC_CODEWORDS), indexing="ij")
    u, v = ldc_pos(N, L)
    out[u, v] = blk
    return out


def scrambled_stream(user, psn):
    """user: 65536 bytes -> 65664 bytes of scrambled data frames (with EDC)."""
    user = np.frombuffer(bytes(user), dtype=np.uint8).reshape(SECTORS_PER_CLUSTER, SECTOR_USER_BYTES)
    seq = scramble_seq(psn)
    out = np.empty((SECTORS_PER_CLUSTER, SECTOR_BYTES), dtype=np.uint8)
    for s in range(SECTORS_PER_CLUSTER):
        out[s, :SECTOR_USER_BYTES] = user[s]
        out[s, SECTOR_USER_BYTES:] = np.frombuffer(edc(user[s]).to_bytes(4, "big"), dtype=np.uint8)
        out[s] ^= seq
    return out.reshape(-1)


def ecc_cluster(user, psn, flags=0):
    """65536 user bytes at first-sector PSN `psn` -> ECC cluster (496, 155) uint8."""
    ldc = ldc_cluster_from_datablock(scrambled_stream(user, psn))
    out = np.zeros((FRAMES_PER_CLUSTER, FRAME_BYTES), dtype=np.uint8)
    out[:, LDC_BYTE_POS] = ldc
    out[:, list(BIS_BYTE_POS)] = bis_cluster(psn, flags)
    return out
