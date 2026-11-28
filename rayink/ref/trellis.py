"""Reference trellis (Viterbi) for 17PP data whose NRZI waveform follows a
target grating while *forcing* the drive's greedy DC-control decisions.

This file is the readable statement of the rules; the production solver is the
Rust port (core/src/trellis.rs for a whole frame, core/src/block.rs + plan.rs
for the per-block version used by the generator).  tests/test_trellis_ref.py
checks that this file and the Rust frame trellis find the same optimum.

Objective
---------
maximise  sum_n y[n] * c[n]   (y = +-1 written level, c[n] = cos of the target
grating phase at channel bit n).  That sum is the Fourier coefficient of the
written pattern at the target spatial frequency *and* target phase, so the
optimum is the brightest grating that is still in phase with the rest of the disc.

Constraints
-----------
1. The bit stream is parsed by the drive's modulator exactly as planned.
2. Fixed bits (frame sync, BIS bytes) are respected.
3. At every DC control point the planned DC bit is the one a greedy drive picks.

DC lock
-------
The DC bit is always the LAST bit of a word, and flipping it gives a word (or
word pair) of the same length - see DC_WORDS.  After such a word both candidates
of the drive continue with identical NRZ bits but opposite polarity, hence the
running digital sum of the rejected candidate is the mirror image

        RDS_alt(t) = 2*m - RDS(t),      m = (R0 + R0') / 2

where R0 / R0' are the RDS values right after the planned / alternative word.
A greedy drive keeps the planned branch iff RDS at its evaluation point lies
on the zero side of the mirror point m.  We impose an alternating discipline:
at DC point k (sigma_k = (-1)^k * sigma_0)

        sigma_k * m_k >= g_m                        (mirror point far from zero)
        sigma_k * RDS >= g_s  at the evaluation points of decision k-1
                              (end of the block and 3 channel bits earlier, for
                               the planned AND the alternative last word, i.e.
                               whatever placeholder the drive assumes for bit k)

so RDS crosses zero inside every DC block and the planned branch wins by
2|m| >= 2*g_m.  (The Rust block solver additionally verifies the peak-|RDS| and
sum-of-squares criteria in closed form and repairs failures.)

Parse consistency (state flags of the trellis)
----------------------------------------------
The modulator matches the longest table entry first and has two context rules;
the trellis must never emit a word sequence the modulator would parse otherwise:
* no00 = 1 : after the 6-bit words 000000 / 000010 the next word must not start
             with 00 (the modulator would have taken 00000000 / 00001000).
* a        : progress of the pattern "11","01","11".  a = 3 (pattern complete as
             three separate words) forbids a next word starting with channel
             bits 010, because the modulator would have substituted 110111 ->
             001 000 000.  a = 2 forbids the substitution word itself (the
             modulator would already have substituted one word earlier).
* need010  : after the substitution word the next word must start with 010.
* no00 = 2 : after a 2-bit DC word that followed a channel "1" the next word
             must not be "11" (its code 000/101 depends on the previous channel
             bit, which differs between the two DC candidates).
After a 2-bit DC word `a` is set conservatively (1, or 3 if it was 2) because
the alternative candidate has "11" there.
"""
from .bdconst import PP17_TABLE

# word list: (data bits, code bits or None for the context dependent "11",
#             starts_with_010, starts_with_00)
WORDS = []
for _d, _c in PP17_TABLE.items():
    WORDS.append((tuple(map(int, _d)), tuple(map(int, _c)), _c.startswith("010"), _d.startswith("00")))
WORDS.append(((1, 1), None, False, False))
SUB = ((1, 1, 0, 1, 1, 1), (0, 0, 1, 0, 0, 0, 0, 0, 0), False, False)
W11_0 = (1, 0, 1)   # "11" after a 0
W11_1 = (0, 0, 0)   # "11" after a 1


def _t(x):
    return tuple(int(ch) for ch in x.replace(" ", ""))


# Words allowed to END exactly at a DC control bit:  (bits, planned code, alternative code)
# The alternative is what the modulator emits when the drive flips the DC bit; it always
# ends at the same bit, so afterwards both branches are parsed identically.
# code None = context dependent "11" (101 after a 0, 000 after a 1).
DC_WORDS = [
    (_t("10"), _t("001"), None),
    (_t("11"), None, _t("001")),
    (_t("0010"), _t("010 000"), _t("010 100")),
    (_t("0011"), _t("010 100"), _t("010 000")),
    (_t("000010"), _t("000 100 000"), _t("000 100 100")),
    (_t("000011"), _t("000 100 100"), _t("000 100 000")),
    (_t("000000"), _t("010 100 000"), _t("010 100 100")),
    (_t("000001"), _t("010 100 100"), _t("010 100 000")),
    (_t("00000000"), _t("010 100 100 100"), _t("010 100 000 010")),
    (_t("00000001"), _t("010 100 000 010"), _t("010 100 100 100")),   # = 000000 + 01
    (_t("00001000"), _t("000 100 100 100"), _t("000 100 000 010")),
    (_t("00001001"), _t("000 100 000 010"), _t("000 100 100 100")),   # = 000010 + 01
]


def _track(code, level, rds):
    out = []
    for bit in code:
        if bit:
            level = -level
        rds += level
        out.append(rds)
    return out, level


def _apply(code, level, rds, c, p):
    """Run code bits from cb position p; return (gain, level, rds)."""
    g = 0.0
    for k, bit in enumerate(code):
        if bit:
            level = -level
        rds += level
        g += level * c[p + k]
    return g, level, rds


class Designer:
    """Viterbi over one stream of modulator input bits.

    fixed    : dict {bit index: 0/1} of bits that cannot be chosen (BIS)
    dc_pos   : sorted list of bit indices of DC control bits ([] = all bits free)
    raw      : dict {bit index: code tuple} of raw channel bits (frame sync)
               emitted before that bit
    g_m, g_s : lock margins (see module docstring); rds_max bounds |RDS| at word ends
    end_state: optional (level, rds) required after the last DC word
    """

    def __init__(self, nbits, dc_pos, fixed=None, raw=None, g_s=1, g_m=1, rds_max=12, sigma0=1,
                 dc_index0=0, end_state=None):
        self.nbits = nbits
        self.dc = {q: k for k, q in enumerate(dc_pos)}
        self.fixed = fixed or {}
        self.raw = raw or {}
        self.g_s, self.g_m, self.rds_max, self.sigma0 = g_s, g_m, rds_max, sigma0
        self.dc_index0 = dc_index0
        self.last_dc = max(dc_pos) if dc_pos else None
        self.end_level, self.end_rds = (end_state if end_state else (None, None))

    def _fits(self, i, bits):
        fx = self.fixed
        for k, b in enumerate(bits):
            v = fx.get(i + k)
            if v is not None and v != b:
                return False
        return True

    def run(self, c, start):
        """c: target weights per channel bit (covering the whole stream).
        start: (prev, level, rds).  Returns (bits, score, end_state, dc_values)."""
        nb = self.nbits
        # cb position of bit i : 1.5*i + raw channel bits emitted before i
        acc = 0
        cbpos = [0] * (nb + 2)
        for i in range(0, nb + 2, 2):
            if i in self.raw:
                acc += len(self.raw[i])
            cbpos[i] = i * 3 // 2 + acc
        # states: key (prev, level, rds, a, need010, no00) -> (score, backpointer)
        # a: 0 none, 1 "11", 2 "11 01", 3 "11 01 11" (next must not start with 010)
        layers = [None] * (nb + 2)
        layers[0] = {(start[0], start[1], start[2], 0, 0, 0): (0.0, None)}
        dcs = self.dc
        for i in range(0, nb, 2):
            cur = layers[i]
            if not cur:
                continue
            p0 = cbpos[i]
            rawcode = self.raw.get(i)
            is_dc_pair = (i + 1) in dcs
            # distance (in bits) to the next DC pair start: words may not cross it
            nxt = i + 1
            while nxt not in dcs and nxt < nb:
                nxt += 2
            room = (nxt - 1 - i) if nxt < nb else nb - i
            for key, (score, _) in cur.items():
                prev, level, rds, a, need010, no00 = key
                p = p0
                if rawcode is not None:
                    # raw channel bits (sync): position p0 already includes them -> emitted before
                    g, level, rds = _apply(rawcode, level, rds, c, p0 - len(rawcode))
                    score += g
                    prev = rawcode[-1]
                # ---- words ending at the next DC bit (planned + mirrored alternative) ----
                if room + 2 <= 8 and nxt < nb:
                    k = dcs[nxt] + self.dc_index0
                    sig = self.sigma0 if k % 2 == 0 else -self.sigma0
                    for bits, codeA, codeB in DC_WORDS:
                        n = len(bits)
                        if n != room + 2:
                            continue
                        two = n == 2
                        cA = codeA if codeA is not None else (W11_1 if prev else W11_0)
                        cB = codeB if codeB is not None else (W11_1 if prev else W11_0)
                        a010 = cA[0] == 0 and cA[1] == 1
                        b010 = cB[0] == 0 and cB[1] == 1
                        if need010 and not (a010 and b010):
                            continue
                        if a == 3 and (a010 or b010):
                            continue
                        if no00 == 1 and not two:
                            continue
                        if not self._fits(i, bits[:-1]):
                            continue
                        trA, lvA = _track(cA, level, rds)
                        trB, lvB = _track(cB, level, rds)
                        m2 = trA[-1] + trB[-1]              # 2 * mirror point
                        if sig * m2 < 2 * self.g_m:
                            continue
                        if min(sig * trA[-1], sig * trB[-1], sig * trA[-4] if len(trA) > 3 else sig * rds,
                               sig * trB[-4] if len(trB) > 3 else sig * rds) < self.g_s:
                            continue
                        r = trA[-1]
                        if abs(r) > self.rds_max:
                            continue
                        g = 0.0
                        lv = level
                        for kk, bit in enumerate(cA):
                            if bit:
                                lv = -lv
                            g += lv * c[p + kk]
                        if two:
                            na = 3 if a == 2 else 1
                            fl = 2 if prev else 0            # forbid "11" next (context differs)
                        else:
                            na = 0
                            fl = 1 if n == 6 else 0          # 6-bit: next must not start with 00
                        if self.end_level is not None and nxt == self.last_dc:
                            if lvA != self.end_level or r != self.end_rds:
                                continue
                        self._relax(layers, i + n, (cA[-1], lvA, r, na, 0, fl), score + g, (i, key, bits))
                if is_dc_pair:
                    continue
                for bits, code, s010, s00 in WORDS + [SUB]:
                    n = len(bits)
                    if n > room:
                        continue
                    if need010 and not s010:
                        continue
                    if a == 3 and s010:
                        continue
                    if no00 == 1 and s00:
                        continue
                    if a == 2 and bits is SUB[0]:
                        continue      # modulator would substitute one word earlier
                    if code is None:
                        if no00 == 2:
                            continue
                        code = W11_1 if prev else W11_0
                    if not self._fits(i, bits):
                        continue
                    g, lv, r = _apply(code, level, rds, c, p)
                    if abs(r) > self.rds_max:
                        continue
                    if bits == (1, 1):
                        na = 1
                    elif bits == (0, 1):
                        na = 2 if a in (1, 3) else 0
                    else:
                        na = 0
                    if bits == (1, 1) and a == 2:
                        na = 3
                    nneed = 1 if bits is SUB[0] else 0
                    nno00 = 1 if bits in ((0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 1, 0)) else 0
                    self._relax(layers, i + n, (code[-1], lv, r, na, nneed, nno00), score + g,
                                (i, key, bits))
        # best end state (must not be waiting for a 010 word)
        end = layers[nb] or {}
        best = None
        for key, (score, _bp) in end.items():
            if key[4]:
                continue
            if best is None or score > best[1]:
                best = (key, score)
        if best is None:
            raise RuntimeError("no valid path")
        bits = [0] * nb
        key, score = best
        i = nb
        while i > 0:
            _, bp = layers[i][key]
            pi, pkey, wbits = bp
            bits[pi:pi + len(wbits)] = wbits
            i, key = pi, pkey
        dcv = [bits[q] for q in sorted(dcs)]
        return bits, best[1], best[0], dcv

    @staticmethod
    def _relax(layers, j, key, score, bp):
        lay = layers[j]
        if lay is None:
            lay = layers[j] = {}
        old = lay.get(key)
        if old is None or score > old[0]:
            lay[key] = (score, bp)
