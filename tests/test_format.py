"""Properties of the format model that refs/SOURCES.md and the README cite as cross-checks."""
import numpy as np

from rayink import art, core, runner
from rayink.ref import bdecc
from rayink.ref.bdconst import (FRAME_CBS, FRAMES_PER_AU, PP17_SUBST_CODE, PP17_SUBST_DATA, PP17_TABLE, PP17_TERM,
                                 SYNC_BODY_TAIL, SYNC_ID, SYNC_ORDER, USER_CLUSTERS_25GB)


def test_17pp_words_preserve_parity():
    words = dict(PP17_TABLE)
    words.update(PP17_TERM)
    words[PP17_SUBST_DATA] = PP17_SUBST_CODE
    words["11"] = "101"
    for data, code in list(words.items()) + [("11", "000")]:
        assert len(code) * 2 == len(data) * 3
        assert data.count("1") % 2 == code.count("1") % 2, (data, code)
        assert "11" not in code                                   # d = 1: no adjacent transitions inside a word


def test_sync_order_identifies_frames():
    """US 7,065,030: a frame number follows from its sync and the sync of ANY of the 4 preceding frames."""
    assert len(SYNC_ORDER) == FRAMES_PER_AU and SYNC_ORDER[0] == 0 and SYNC_ORDER.count(0) == 1
    for k in range(1, 5):
        pairs = {(SYNC_ORDER[(n - k) % 31], SYNC_ORDER[n]) for n in range(31)}
        assert len(pairs) == 31, k
    assert len(set(SYNC_ID.values())) == 7


def test_edc_and_scrambler_vectors():
    assert bdecc.edc(b"123456789") == 0xB27CE117                  # CRC-32/DVD-ROM-EDC check value
    # seed of PSN 0x100000 is 0x8000: first scrambling byte 0, the rest follow from the LFSR
    assert bdecc.scramble_seq(0x100000, 8).tolist() == [0, 136, 141, 13, 45, 164, 94, 44]
    # every sector of a cluster uses the same seed, the next cluster a different one
    assert np.array_equal(bdecc.scramble_seq(0x100000, 64), bdecc.scramble_seq(0x10001F, 64))
    assert not np.array_equal(bdecc.scramble_seq(0x100000, 64), bdecc.scramble_seq(0x100020, 64))


def test_interleavers_are_bijections():
    n, l = np.meshgrid(np.arange(248), np.arange(304), indexing="ij")
    u, v = bdecc.ldc_pos(n, l)
    assert len(set(zip(u.ravel().tolist(), v.ravel().tolist()))) == 496 * 152
    assert u.max() == 495 and v.max() == 151
    n, c = np.meshgrid(np.arange(62), np.arange(24), indexing="ij")
    r, e = bdecc.bis_pos(n, c)
    assert len(set(zip(r.ravel().tolist(), e.ravel().tolist()))) == 496 * 3


def test_address_fields_follow_the_patent_figure():
    # positions read off FIG. 1 of US 7,555,698 (address field m, byte x) -> (BIS block row, column)
    fig = {(0, 0): (0, 0), (0, 3): (2, 5), (0, 4): (2, 3), (0, 5): (2, 4), (0, 6): (4, 7), (0, 7): (4, 8), (0, 8): (4, 6),
           (1, 0): (0, 21), (1, 3): (2, 2), (1, 4): (2, 0), (1, 5): (2, 1), (1, 6): (4, 4), (1, 7): (4, 5), (1, 8): (4, 3),
           (8, 0): (1, 0), (9, 0): (1, 21), (9, 4): (3, 0), (9, 8): (5, 3)}
    for (m, x), pos in fig.items():
        assert bdecc.af_pos(m, x) == pos, (m, x)
    # physical meaning: the 9 bytes of address field m sit in the first 3 frames of address unit m
    for m in range(16):
        for x in range(9):
            assert bdecc.bis_pos(*bdecc.af_pos(m, x)) == (31 * m + x // 3, x % 3)
    # the address unit number is the first PSN of the cluster + 2 * unit (US 2010/0214898 FIG. 1)
    bis = bdecc.bis_cluster(0x123460)
    for m in range(16):
        aun = int.from_bytes(bytes([bis[31 * m, 0], bis[31 * m, 1], bis[31 * m, 2], bis[31 * m + 1, 0]]), "big")
        assert aun == 0x123460 + 2 * m
    # user-control bytes: column-major in rows 6..29 (UC_12,30 top right, UC_17,31 bottom right in the figure)
    uc = np.zeros((32, 18), np.uint8)
    uc[30, 12], uc[31, 17] = 0xA5, 0x5A
    marked = bdecc.bis_cluster(0x100000, user_control=uc) ^ bdecc.bis_cluster(0x100000)
    for (row, col), val in (((6, 23), 0xA5), ((29, 23), 0x5A)):
        assert marked[bdecc.bis_pos(row, col)] == val


def test_modulator_run_lengths():
    rng = np.random.default_rng(0)
    rows = core.ecc_cluster(rng.integers(0, 256, 65536, dtype=np.uint8).tobytes(), 0x100000)
    cbs, dc, _state, _margin = core.modulate(rows)
    assert len(cbs) == 496 * FRAME_CBS
    for f in range(0, 496, 37):                                    # sync body and ID at every frame start
        s = "".join(map(str, cbs[f * FRAME_CBS:f * FRAME_CBS + 30]))
        assert s[1:24] == SYNC_BODY_TAIL and s[24:] == SYNC_ID[SYNC_ORDER[f % 31]]
    pos = np.flatnonzero(cbs)
    runs = np.diff(pos)
    assert runs.min() == 2 and runs.max() == 9
    nine = pos[:-1][runs == 9] % FRAME_CBS                         # 9T only as the two sync runs
    assert len(nine) == 2 * 496 and set(nine.tolist()) == {4, 13}
    longest, cur = 0, 0
    for r in runs:
        cur = cur + 1 if r == 2 else 0
        longest = max(longest, cur)
    assert longest <= 6                                            # RMTR limit of 17PP
    rds = np.cumsum(1 - 2 * (np.cumsum(cbs.astype(np.int64)) & 1))
    free, _dc0, _s0, _m0 = core.modulate(rows, forced_dc=np.zeros_like(dc))
    rds_free = np.cumsum(1 - 2 * (np.cumsum(free.astype(np.int64)) & 1))
    assert np.abs(rds).max() < 40 < np.abs(rds_free).max()         # greedy DC control keeps the RDS bounded


def test_nominal_geometry_matches_capacity():
    r = art.radius_of_cluster(runner.NOMINAL_GEOMETRY, USER_CLUSTERS_25GB)
    assert abs(r - 58.0) < 0.002, r


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print(k, "OK")
