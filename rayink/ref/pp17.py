"""Reference 17PP modulator with drive-side (greedy) DC control.

Bit-exact but slow; the Rust core (core/src/pp17.rs) is the production version
and is tested against this file (tests/test_core_vs_ref.py).

Stream model for one physical cluster (496 recording frames):
  frame = SYNC(30 cbs) + 1268 modulator input bits (1240 data bits with a DC
  control bit after the first 25 bits and then after every 45 bits) -> 1902 cbs.
NRZ channel bits ("1" = transition) are returned; `nrzi()` converts to levels.
"""
import numpy as np
from .bdconst import *

FRAME_IN_BITS = FRAME_MOD_BITS - SYNC_DATA_BITS        # 1268
DC_POS = tuple(25 + 46 * j for j in range(DC_BLOCKS_PER_FRAME))   # inside a frame
_DC_SET = frozenset(DC_POS)

_T8 = {tuple(map(int, k)): tuple(map(int, v)) for k, v in PP17_TABLE.items() if len(k) == 8}
_T6 = {tuple(map(int, k)): tuple(map(int, v)) for k, v in PP17_TABLE.items() if len(k) == 6}
_T4 = {tuple(map(int, k)): tuple(map(int, v)) for k, v in PP17_TABLE.items() if len(k) == 4}
_SUB = tuple(map(int, PP17_SUBST_CODE))


def frame_bits(row_bytes, dc=None):
    """155 bytes -> list of 1268 modulator input bits; DC bits from `dc` (28) or 0."""
    data = np.unpackbits(np.asarray(row_bytes, dtype=np.uint8)).tolist()
    out = []
    di = 0
    for j in range(DC_BLOCKS_PER_FRAME):
        n = 25 if j == 0 else 45
        out.extend(data[di:di + n])
        di += n
        out.append(0 if dc is None else int(dc[j]))
    return out


def _next_starts_010(b, i, n):
    """Would the word starting at bit i (frame of n bits) begin with channel bits 010?"""
    if i >= n:
        return False                       # followed by a sync: "#01"
    if b[i] == 0 and b[i + 1] == 1:
        return True
    if b[i] == 1:
        return False
    # "00..."
    if i + 4 > n:
        return False                       # termination 00 -> 000
    if b[i + 2] == 1:
        return True                        # 0010 / 0011 -> 010 ...
    if b[i + 3] == 1:
        return False                       # 0001 -> 000 100
    # "0000..."
    if i + 6 > n:
        return True                        # termination 0000 -> 010 100
    return b[i + 4] == 0                   # 000000 / 000001 -> 010..., 00001x -> 000...


def encode_word(b, i, n, prev):
    """Encode one word of frame bits `b` (length n) starting at even offset i.

    Returns (code bits tuple, bits consumed, terminated flag)."""
    r = n - i
    if b[i] == 0 and b[i + 1] == 1:
        return (0, 1, 0), 2, False
    if b[i] == 1 and b[i + 1] == 0:
        return (0, 0, 1), 2, False
    if b[i] == 1:                           # "11"
        if r >= 6 and b[i + 2] == 0 and b[i + 3] == 1 and b[i + 4] == 1 and b[i + 5] == 1 \
                and _next_starts_010(b, i + 6, n):
            return _SUB, 6, False
        return ((0, 0, 0) if prev else (1, 0, 1)), 2, False
    # "00"
    if r >= 8:
        c = _T8.get(tuple(b[i:i + 8]))
        if c:
            return c, 8, False
    if r >= 6:
        c = _T6.get(tuple(b[i:i + 6]))
        if c:
            return c, 6, False
    if r >= 4:
        c = _T4.get(tuple(b[i:i + 4]))
        if c:
            return c, 4, False
        return (0, 1, 0, 1, 0, 0), 4, True  # termination 0000
    return (0, 0, 0), 2, True               # termination 00


def sync_bits(frame_no, terminated):
    """30 channel bits of the frame sync for frame `frame_no` (0..495 in a cluster)."""
    sid = SYNC_ID[SYNC_ORDER[frame_no % FRAMES_PER_AU]]
    s = ("1" if terminated else "0") + SYNC_BODY_TAIL + sid
    return [int(c) for c in s]


class State:
    """Channel state carried along the track."""
    __slots__ = ("level", "rds", "prev", "term")

    def __init__(self, level=1, rds=0, prev=0, term=False):
        self.level, self.rds, self.prev, self.term = level, rds, prev, term

    def copy(self):
        return State(self.level, self.rds, self.prev, self.term)

    def push(self, code, out=None, track=None):
        lv, rds = self.level, self.rds
        for c in code:
            if c:
                lv = -lv
            rds += lv
            if track is not None:
                track.append(rds)
        self.level, self.rds = lv, rds
        self.prev = code[-1]
        if out is not None:
            out.extend(code)


class DCStrategy:
    """Greedy drive model: pick the DC bit that gives the better criterion over
    the following DC block.

    criterion: 'end'   |RDS| at the end of the next DC block (default)
               'pre'   |RDS| three channel bits earlier (before the next DC pair)
               'peak'  max |RDS| inside the next DC block
               'sumsq' sum of RDS^2 inside the next DC block
    placeholder: value assumed for the not-yet-decided following DC bit
    tie: value chosen when both candidates score equal
    """

    def __init__(self, criterion="end", placeholder=0, tie=0):
        self.criterion, self.placeholder, self.tie = criterion, placeholder, tie

    def score(self, track):
        c = self.criterion
        if c == "end":
            return abs(track[-1])
        if c == "pre":
            return abs(track[-4])
        if c == "peak":
            return max(abs(x) for x in track)
        if c == "sumsq":
            return sum(x * x for x in track)
        raise ValueError(c)


def _simulate(frames, f, i, st, limit_cbs, placeholder):
    """Encode from frame f / bit i with state copy `st` for `limit_cbs` channel bits.
    Returns the RDS track (list, truncated to limit_cbs)."""
    st = st.copy()
    track = []
    nfr = len(frames)
    while len(track) < limit_cbs:
        if f >= nfr:
            break
        b = frames[f]
        n = len(b)
        if i >= n:
            f += 1
            if f >= nfr:
                break
            code = sync_bits(f, st.term)
            st.term = False
            st.push(code, None, track)
            i = 0
            continue
        code, used, term = encode_word(b, i, n, st.prev)
        st.push(code, None, track)
        st.term = term
        i += used
    return track[:limit_cbs]


def modulate_cluster(rows, state=None, strategy=None, first_sync=True, forced_dc=None):
    """rows: (496,155) uint8 ECC cluster (or any number of frames).

    Returns (cbs uint8 array, dc bits array (nframes, 28), end State, margins).
    `forced_dc` (same shape as dc) bypasses the drive model (for tests).
    margins[f][j] = score(other) - score(chosen) for each decision.
    """
    st = state.copy() if state is not None else State()
    strategy = strategy or DCStrategy()
    nfr = len(rows)
    frames = [frame_bits(r) for r in rows]
    dc = np.zeros((nfr, DC_BLOCKS_PER_FRAME), dtype=np.uint8)
    margins = np.zeros((nfr, DC_BLOCKS_PER_FRAME), dtype=np.int64)
    decided = [0] * nfr                       # number of DC bits decided per frame
    out = []
    LOOK = 16                                 # bits of look-ahead a word decision may need
    for f in range(nfr):
        b = frames[f]
        n = len(b)
        if f > 0 or first_sync:
            code = sync_bits(f, st.term)
            st.term = False
            st.push(code, out)
        i = 0
        while i < n:
            # decide every DC bit that the next word could look at
            while decided[f] < DC_BLOCKS_PER_FRAME and DC_POS[decided[f]] < i + LOOK:
                j = decided[f]
                q = DC_POS[j]
                if forced_dc is not None:
                    b[q] = int(forced_dc[f][j])
                else:
                    # evaluation window: up to the end of the following DC block
                    nq = (q + 46) if j + 1 < DC_BLOCKS_PER_FRAME else None
                    if nq is not None:
                        end_cb = (nq + 1) * 3 // 2 + SYNC_CBS          # cb index inside frame f
                        limit = end_cb - (i * 3 // 2 + SYNC_CBS)
                        b[nq] = strategy.placeholder
                    else:
                        limit = (n - i) * 3 // 2 + WOBBLE_CBS          # rest of frame + next block 0
                        if f + 1 < nfr:
                            frames[f + 1][DC_POS[0]] = strategy.placeholder
                    sc = []
                    for v in (0, 1):
                        b[q] = v
                        tr = _simulate(frames, f, i, st, limit, strategy.placeholder)
                        sc.append(strategy.score(tr[-WOBBLE_CBS:]) if len(tr) >= 4 else 0)
                    if sc[0] == sc[1]:
                        v = strategy.tie
                    else:
                        v = 0 if sc[0] < sc[1] else 1
                    b[q] = v
                    margins[f][j] = sc[1 - v] - sc[v]
                dc[f][j] = b[q]
                decided[f] += 1
            code, used, term = encode_word(b, i, n, st.prev)
            st.push(code, out)
            st.term = term
            i += used
    return np.array(out, dtype=np.uint8), dc, st, margins


def nrzi(cbs, level=1):
    """NRZ transition bits -> +-1 levels (level = value before the first bit)."""
    t = np.cumsum(np.asarray(cbs, dtype=np.int64)) & 1
    return np.where(t == 1, -level, level).astype(np.int8)
