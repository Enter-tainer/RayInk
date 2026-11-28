"""ctypes binding to the Rust core (core/target/release/librayink_core.so)."""
import ctypes
import os
import subprocess
import sys
import numpy as np
from .ref.bdconst import *

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.name == "nt":
    _LIB_NAME = "rayink_core.dll"
elif sys.platform == "darwin":
    _LIB_NAME = "librayink_core.dylib"
else:
    _LIB_NAME = "librayink_core.so"
_LIB_PATH = os.environ.get("RAYINK_CORE_LIB") or os.path.join(_ROOT, "core", "target", "release", _LIB_NAME)
_lib = None

CRITERIA = {"end": 0, "pre": 1, "peak": 2, "sumsq": 3}


def strategy_code(criterion="end", placeholder=0, tie=0):
    return CRITERIA[criterion] + 4 * placeholder + 8 * tie


ALL_STRATEGIES = [(c, p) for c in ("end", "pre", "peak", "sumsq") for p in (0, 1)]


def build():
    subprocess.check_call(["cargo", "build", "--release"], cwd=os.path.join(_ROOT, "core"))


def lib():
    global _lib
    if _lib is None:
        if not os.path.exists(_LIB_PATH):
            build()
        _lib = ctypes.CDLL(_LIB_PATH)
    return _lib


def _p(a, t=ctypes.c_uint8):
    return a.ctypes.data_as(ctypes.POINTER(t))


def ecc_cluster(user, psn, flags=0):
    user = np.frombuffer(bytes(user), dtype=np.uint8)
    assert user.size == CLUSTER_USER_BYTES
    rows = np.zeros((FRAMES_PER_CLUSTER, FRAME_BYTES), dtype=np.uint8)
    lib().ri_ecc_cluster(_p(user), ctypes.c_uint32(psn), ctypes.c_uint8(flags), _p(rows))
    return rows


def modulate(rows, frame0=0, state=(1, 0, 0, 0), strategy=0, forced_dc=None, want_margin=True):
    """rows (n,155) -> (cbs, dc (n,28), end state tuple, margins (n,28))."""
    rows = np.ascontiguousarray(rows, dtype=np.uint8)
    n = rows.shape[0]
    st = np.array(state, dtype=np.int32)
    cbs = np.zeros(n * FRAME_CBS, dtype=np.uint8)
    dc = np.zeros((n, DC_BLOCKS_PER_FRAME), dtype=np.uint8)
    mg = np.zeros((n, DC_BLOCKS_PER_FRAME), dtype=np.int64)
    f = None
    if forced_dc is not None:
        forced_dc = np.ascontiguousarray(forced_dc, dtype=np.uint8)
        f = _p(forced_dc)
    L = lib()
    L.ri_modulate.restype = ctypes.c_size_t
    k = L.ri_modulate(_p(rows), ctypes.c_size_t(n), ctypes.c_size_t(frame0), _p(st, ctypes.c_int32),
                      ctypes.c_uint32(strategy), f, _p(cbs), _p(dc), _p(mg, ctypes.c_int64))
    assert k == n * FRAME_CBS
    return cbs, dc, tuple(int(x) for x in st), mg


def design_frame(c, frame_no, start, fixed=None, g_m=2, g_s=0, rds_max=12, sigma0=1, end_state=None,
                 beam=0.0, gm_block=None, cap_block=None, canon=None):
    """Rust trellis for one frame.  c: 1932 weights; start=(prev, level, rds) before the sync.
    fixed: 1268 array (0/1 fixed, 2 free) or None.
    Returns dict(bits, row, dc, score, end, rds, m2) or None if infeasible."""
    c = np.ascontiguousarray(c, dtype=np.float32)
    assert c.size == FRAME_CBS
    st = np.array(start, dtype=np.int32)
    if fixed is None:
        fixed = np.full(FRAME_MOD_BITS - SYNC_DATA_BITS, 2, dtype=np.uint8)
    fixed = np.ascontiguousarray(fixed, dtype=np.uint8)
    ip = np.array([g_m, g_s, rds_max, sigma0, 0 if end_state is None else 1,
                   0 if end_state is None else end_state[0], 0 if end_state is None else end_state[1]],
                  dtype=np.int32)
    bits = np.zeros(FRAME_MOD_BITS - SYNC_DATA_BITS, dtype=np.uint8)
    score = ctypes.c_float(0)
    end = np.zeros(3, dtype=np.int32)
    rds = np.zeros(FRAME_CBS, dtype=np.int32)
    m2 = np.zeros(DC_BLOCKS_PER_FRAME, dtype=np.int32)
    gmb = None if gm_block is None else np.ascontiguousarray(gm_block, dtype=np.int32)
    cpb = None if cap_block is None else np.ascontiguousarray(cap_block, dtype=np.int32)
    L = lib()
    L.ri_design_frame.restype = ctypes.c_int32
    ok = L.ri_design_frame(_p(c, ctypes.c_float), ctypes.c_size_t(frame_no), _p(st, ctypes.c_int32), _p(fixed),
                           _p(ip, ctypes.c_int32), ctypes.c_float(beam),
                           None if gmb is None else _p(gmb, ctypes.c_int32),
                           None if cpb is None else _p(cpb, ctypes.c_int32),
                           None if canon is None else _p(np.ascontiguousarray(canon, dtype=np.int32), ctypes.c_int32),
                           _p(bits), ctypes.byref(score), _p(end, ctypes.c_int32), _p(rds, ctypes.c_int32),
                           _p(m2, ctypes.c_int32))
    if not ok:
        return None
    from .ref.framedesign import STREAM_OF_DATA
    from .ref.pp17 import DC_POS
    row = np.packbits(bits[STREAM_OF_DATA])
    return dict(bits=bits, row=row, dc=bits[list(DC_POS)].copy(), score=float(score.value),
                end=tuple(int(x) for x in end), rds=rds, m2=m2)


def bis_fixed(bis):
    """fixed-bit array for a frame whose three BIS bytes are `bis`."""
    from .ref.framedesign import STREAM_OF_DATA
    fixed = np.full(FRAME_MOD_BITS - SYNC_DATA_BITS, 2, dtype=np.uint8)
    for byte_pos, val in zip(BIS_BYTE_POS, bis):
        for k in range(8):
            fixed[STREAM_OF_DATA[byte_pos * 8 + k]] = (int(val) >> (7 - k)) & 1
    return fixed


NO_M2 = -2 ** 31
DEFAULT_LOCK = dict(g_m=3, g_s=0, rds_max=12, emargin=2, keep=24, repair=1, sigma0=1, phi_bins=128,
                    tkeep=12, beam=6.0, penalty=4.0, beam_in=0.0)


def plan_frames(frame_no, bis, phase0, dphase, start, end_req=None, lock=None, direct_all=False,
                reset_memo=False):
    """Block planner.  frame_no (n,), bis (n,3), phase0/dphase (n,) per frame.
    start/end_req: (prev, level, a, fl, rds, m2).  Returns dict or None."""
    lk = dict(DEFAULT_LOCK)
    lk.update(lock or {})
    frame_no = np.ascontiguousarray(frame_no, dtype=np.uint32)
    n = frame_no.size
    bis = np.ascontiguousarray(bis, dtype=np.uint8).reshape(n, 3)
    phase0 = np.ascontiguousarray(phase0, dtype=np.float64)
    dphase = np.ascontiguousarray(dphase, dtype=np.float64)
    st = np.array(start, dtype=np.int32)
    er = None if end_req is None else np.array(end_req, dtype=np.int32)
    li = np.array([lk["g_m"], lk["g_s"], lk["rds_max"], lk["emargin"], lk["keep"], lk["repair"], lk["sigma0"],
                   lk["phi_bins"], lk["tkeep"]], dtype=np.int32)
    lf = np.array([lk["beam"], lk["penalty"], lk["beam_in"]], dtype=np.float32)
    bits = np.zeros((n, FRAME_MOD_BITS - SYNC_DATA_BITS), dtype=np.uint8)
    stats = np.zeros(13, dtype=np.int64)
    L = lib()
    L.ri_plan_frames.restype = ctypes.c_int32
    ok = L.ri_plan_frames(ctypes.c_size_t(n), _p(frame_no, ctypes.c_uint32), _p(bis), _p(phase0, ctypes.c_double),
                          _p(dphase, ctypes.c_double), _p(st, ctypes.c_int32),
                          None if er is None else _p(er, ctypes.c_int32), _p(li, ctypes.c_int32),
                          _p(lf, ctypes.c_float), ctypes.c_int32(int(direct_all)), ctypes.c_int32(int(reset_memo)),
                          _p(bits), _p(stats, ctypes.c_int64))
    if not ok:
        return None
    from .ref.framedesign import STREAM_OF_DATA
    from .ref.pp17 import DC_POS
    rows = np.packbits(bits[:, STREAM_OF_DATA], axis=1)
    return dict(bits=bits, rows=rows, dc=bits[:, list(DC_POS)].copy(), score=stats[0] / 1000.0,
                nonrobust=int(stats[1]), fail_or=int(stats[2]), memo_hits=int(stats[3]), memo_miss=int(stats[4]),
                direct=int(stats[5]), memo_len=int(stats[6]), end=tuple(int(x) for x in stats[7:13]))
