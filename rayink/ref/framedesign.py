"""Frame-level wrapper around the reference trellis: real BD frame layout (sync,
DC bit positions, BIS bytes) -> 155 designed bytes per frame.  Slow (seconds per
frame); used by tests and experiments, not by the generator."""
import numpy as np
from .bdconst import *
from . import pp17
from .trellis import Designer


def data_to_stream_index(d):
    """Index of frame data bit d (0..1239) inside the 1268-bit modulator stream."""
    return d if d < 25 else d + 1 + (d - 25) // 45


STREAM_OF_DATA = np.array([data_to_stream_index(d) for d in range(FRAME_DATA_BITS)])


def design_frame(c, frame_no, start, bis=None, g_s=1, g_m=1, rds_max=12, sigma0=1):
    """c: 1932 target weights for this frame.  start: (prev, level, rds).
    bis: 3 known BIS byte values or None (then BIS bits are free - testing only).
    Returns (row bytes (155,), planned dc bits (28,), score, end state)."""
    fixed = {}
    if bis is not None:
        for byte_pos, val in zip(BIS_BYTE_POS, bis):
            for k in range(8):
                fixed[int(STREAM_OF_DATA[byte_pos * 8 + k])] = (int(val) >> (7 - k)) & 1
    raw = {0: tuple(pp17.sync_bits(frame_no, False))}
    d = Designer(pp17.FRAME_IN_BITS, list(pp17.DC_POS), fixed=fixed, raw=raw,
                 g_s=g_s, g_m=g_m, rds_max=rds_max, sigma0=sigma0)
    bits, score, end, dcv = d.run(c, start)
    data = np.array(bits, dtype=np.uint8)[STREAM_OF_DATA]
    row = np.packbits(data)
    return row, np.array(dcv, dtype=np.uint8), score, end[:3]


def grating_weights(n0, n, period, phase0=0.0):
    """cos of the target phase at the centre of channel bits n0 .. n0+n-1."""
    k = np.arange(n0, n0 + n) + 0.5
    return np.cos(2 * np.pi * (k / period + phase0))
