"""The readable reference trellis (rayink/ref/trellis.py) and the Rust frame trellis
(core/src/trellis.rs) implement the same rules: they must find the same optimum, and the
greedy drive model must pick the DC bits either of them planned."""
import numpy as np

from rayink import core
from rayink.ref import framedesign as fd, pp17

BIS = (0x5A, 0x00, 0xC3)


def test_reference_trellis_matches_rust():
    fixed = core.bis_fixed(BIS)
    for period, gm in ((12.081, 3), (6.0037, 1)):
        st_py = st_rs = (0, 1, 0)
        rows_py, rows_rs, dc_py, dc_rs = [], [], [], []
        for f in range(2):
            c = fd.grating_weights(f * 1932, 1932, period, 0.0137)
            row, dcv, score_py, st_py = fd.design_frame(c, f, st_py, bis=BIS, g_s=0, g_m=gm, rds_max=12)
            d = core.design_frame(c, f, st_rs, fixed, g_m=gm, g_s=0, rds_max=12)
            st_rs = d["end"]
            assert abs(score_py - d["score"]) < 2e-2, (period, f, score_py, d["score"])
            assert st_py == st_rs
            rows_py.append(row), dc_py.append(dcv), rows_rs.append(d["row"]), dc_rs.append(d["dc"])
        for rows, dc in ((np.array(rows_py), np.array(dc_py)), (np.array(rows_rs), np.array(dc_rs))):
            assert np.array_equal(rows[:, [38, 77, 116]], np.tile(BIS, (2, 1)))        # BIS bytes untouched
            _cbs, got, _st, _mg = pp17.modulate_cluster(rows)                          # greedy drive, block-end criterion
            diff = got != dc
            diff[-1, -1] = False                                                       # looks beyond the last frame
            assert not diff.any(), (period, np.argwhere(diff).tolist())


if __name__ == "__main__":
    test_reference_trellis_matches_rust()
    print("test_reference_trellis_matches_rust OK")
