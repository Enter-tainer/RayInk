"""Rust core must agree bit-for-bit with the Python reference."""
import numpy as np, time
from rayink import core
from rayink.ref import bdecc, pp17
from rayink.ref.bdconst import *

def test_ecc():
    rng = np.random.default_rng(5)
    for psn in (0x100000, 0x100020, 0x2ABCDE0 & ~31, 0xC00000):
        user = rng.integers(0, 256, 65536, dtype=np.uint8).tobytes()
        a = bdecc.ecc_cluster(user, psn); b = core.ecc_cluster(user, psn)
        assert np.array_equal(a, b), psn

def test_modulate():
    rng = np.random.default_rng(6)
    user = rng.integers(0, 256, 65536, dtype=np.uint8).tobytes()
    rows = core.ecc_cluster(user, 0x100000)[:24]
    for crit in ("end", "pre", "peak", "sumsq"):
        for ph in (0, 1):
            for tie in (0, 1):
                a_cbs, a_dc, a_st, a_mg = pp17.modulate_cluster(rows, strategy=pp17.DCStrategy(crit, ph, tie))
                b_cbs, b_dc, b_st, b_mg = core.modulate(rows, strategy=core.strategy_code(crit, ph, tie))
                assert np.array_equal(a_cbs, b_cbs), (crit, ph, tie)
                assert np.array_equal(a_dc, b_dc) and np.array_equal(a_mg, b_mg)
                assert (a_st.level, a_st.rds, a_st.prev, int(a_st.term)) == b_st

if __name__ == "__main__":
    test_ecc(); print("ecc OK")
    t = time.time(); test_modulate(); print("modulate OK (%.1fs)" % (time.time() - t))
    rng = np.random.default_rng(7); user = rng.integers(0, 256, 65536, dtype=np.uint8).tobytes()
    rows = core.ecc_cluster(user, 0x100000)
    t = time.time(); cbs, dc, st, mg = core.modulate(rows); dt = time.time() - t
    print("rust: full cluster modulate %.1f ms (%.1f Mcb/s), end state %s, ties %d/%d" % (dt*1e3, len(cbs)/dt/1e6, st, (mg==0).sum(), mg.size))
