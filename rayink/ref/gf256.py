"""GF(2^8) arithmetic and the Reed-Solomon encoders used by Blu-ray.

Field: primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D), alpha = 2.
All BD codes (LDC RS(248,216,33), BIS RS(62,30,33), address field RS(9,5,5))
use generator polynomials with roots alpha^0 .. alpha^(n-k-1).
"""
import numpy as np

PRIM = 0x11D
EXP = np.zeros(512, dtype=np.uint8)
LOG = np.zeros(256, dtype=np.int32)
_x = 1
for _i in range(255):
    EXP[_i] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= PRIM
EXP[255:510] = EXP[0:255]

# full multiplication table (64 KiB) - convenient for vectorised numpy code
MUL = np.zeros((256, 256), dtype=np.uint8)
for _a in range(1, 256):
    MUL[_a, 1:] = EXP[(LOG[_a] + LOG[1:256]) % 255]


def gmul(a, b):
    return int(MUL[a, b])


def ginv(a):
    assert a != 0
    return int(EXP[255 - LOG[a]])


def poly_mul(p, q):
    """Polynomials as lists, highest degree first."""
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] ^= gmul(a, b)
    return out


def rs_generator(nroots, first_root=0):
    g = [1]
    for i in range(nroots):
        g = poly_mul(g, [1, int(EXP[(first_root + i) % 255])])
    return g


class RSEncoder:
    """Systematic RS encoder: codeword = data || parity, c(x) divisible by g(x)."""

    def __init__(self, n, k):
        self.n, self.k = n, k
        self.nroots = n - k
        self.gen = np.array(rs_generator(self.nroots), dtype=np.uint8)  # monic, deg nroots
        # parity generator matrix P (k x nroots): parity = XOR_i  MUL[data_i, P[i]]
        P = np.zeros((k, self.nroots), dtype=np.uint8)
        for i in range(k):
            msg = np.zeros(k, dtype=np.uint8)
            msg[i] = 1
            P[i] = self._lfsr(msg)
        self.P = P

    def _lfsr(self, data):
        reg = [0] * self.nroots
        g = [int(x) for x in self.gen[1:]]
        for d in data:
            fb = int(d) ^ reg[0]
            reg = reg[1:] + [0]
            if fb:
                for j in range(self.nroots):
                    reg[j] ^= gmul(fb, g[j])
        return np.array(reg, dtype=np.uint8)

    def parity(self, data):
        """data: (..., k) uint8 array -> (..., nroots) parity."""
        data = np.asarray(data, dtype=np.uint8)
        out = np.zeros(data.shape[:-1] + (self.nroots,), dtype=np.uint8)
        for i in range(self.k):
            out ^= MUL[data[..., i][..., None], self.P[i]]
        return out

    def syndromes_zero(self, cw):
        """Check a full codeword (n symbols) against all generator roots."""
        cw = [int(x) for x in cw]
        for r in range(self.nroots):
            a = int(EXP[r])
            acc = 0
            for c in cw:
                acc = gmul(acc, a) ^ c
            if acc:
                return False
        return True


LDC = RSEncoder(248, 216)
BIS = RSEncoder(62, 30)
AF = RSEncoder(9, 5)
