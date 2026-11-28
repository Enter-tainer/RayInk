// CUDA prototype of the verifier's hot part: 17PP encoding with the drive's greedy
// DC control, one thread per cluster.  The same functions are compiled for the host
// (`__host__ __device__`) so their output can be checked against the Rust reference
// before timing the GPU.
//
// build: nvcc -O2 -arch=sm_86 vpp.cu -o vpp
// run:   vpp <dump.bin> [hostcheck] [gpu]
//
// dump produced by `vrows <job.json> <dump.bin> <n>`:
//   "CGROWS01", u64 n, then per cluster: level i8, prev u8, term u8, pad u8, rds i32,
//   rows 496*155, cbs 496*1932 + 1104 + 2760 (reference).

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#pragma once

#define FRAME_BYTES 155
#define FRAME_DATA_BITS 1240
#define FRAME_IN_BITS 1268
#define FRAME_CBS 1932
#define SYNC_CBS 30
#define DC_PER_FRAME 28
#define FRAMES 496
#define FRAMES_PER_AU 31
#define RUN_IN_CBS 2760
#define RUN_OUT_CBS 1104
#define CLUSTER_CBS (FRAME_CBS * FRAMES)
#define TOTAL_CBS (CLUSTER_CBS + RUN_OUT_CBS + RUN_IN_CBS)
#define BLOCK_CBS 69

#if defined(__CUDA_ARCH__)
#define CT __device__ const
#else
#define CT static const
#endif
CT uint8_t c_sync_order[31] = {0, 1, 2, 3, 3, 1, 4, 1, 5, 5, 4, 3, 4, 6, 6, 3, 5, 3, 2, 2, 5, 6, 5, 1, 1, 6, 2, 6, 4, 4, 2};
CT uint8_t c_sync_id[7][6] = {
    {0, 0, 0, 0, 0, 1}, {0, 1, 0, 0, 1, 0}, {1, 0, 1, 0, 0, 0}, {1, 0, 0, 0, 0, 1},
    {0, 0, 0, 1, 0, 0}, {0, 0, 1, 0, 0, 1}, {0, 1, 0, 0, 0, 0}};
CT uint8_t c_sync_tail[23] = {0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0};
CT uint8_t c_guard20[20] = {1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0};
#undef CT

struct Chan {
    int level;
    int rds;
    int prev;
    int term;
};

__host__ __device__ inline int stream_of_data(int d) {
    return d < 25 ? d : d + 1 + (d - 25) / 45;
}

__host__ __device__ inline void sync_bits(int fno, int terminated, uint8_t s[SYNC_CBS]) {
    for (int k = 0; k < SYNC_CBS; k++) s[k] = 0;
    s[0] = (uint8_t)terminated;
    for (int k = 0; k < 23; k++) s[1 + k] = c_sync_tail[k];
    int id = c_sync_order[fno % FRAMES_PER_AU];
    for (int k = 0; k < 6; k++) s[24 + k] = c_sync_id[id][k];
}

// 20-channel-bit guard 3T/3T/2T/2T/5T/5T
__host__ __device__ inline void link_at(int pos, uint8_t &v) {
    // run-out: sync_3 (30) + 6*9T (54) + (24+27) guards, run-in: (55+77) guards +
    // sync_1 (30) + 2 guards + sync_2 (30) + guard
    // stateless accessor by absolute link position
    int p = pos;
    v = 0;
    if (p < 30) {
        // sync_3: fs id 0, not terminated
        uint8_t s[SYNC_CBS];
        sync_bits(0, 0, s);
        v = s[p];
        return;
    }
    p -= 30;
    if (p < 54) {  // six 9T
        v = (p % 9 == 0) ? 1 : 0;
        return;
    }
    p -= 54;
    if (p < (24 + 27) * 20) {
        v = c_guard20[p % 20];
        return;
    }
    p -= (24 + 27) * 20;
    if (p < 132 * 20) {
        v = c_guard20[p % 20];
        return;
    }
    p -= 132 * 20;
    if (p < 30) {  // sync_1: fs id 4
        uint8_t s[SYNC_CBS];
        // sync with id 4 is not what sync_bits(4) gives (that is the frame order id);
        // build directly
        for (int k = 0; k < SYNC_CBS; k++) s[k] = 0;
        for (int k = 0; k < 23; k++) s[1 + k] = c_sync_tail[k];
        for (int k = 0; k < 6; k++) s[24 + k] = c_sync_id[4][k];
        v = s[p];
        return;
    }
    p -= 30;
    if (p < 2 * 20) {
        v = c_guard20[p % 20];
        return;
    }
    p -= 2 * 20;
    if (p < 30) {  // sync_2: fs id 6
        uint8_t s[SYNC_CBS];
        for (int k = 0; k < SYNC_CBS; k++) s[k] = 0;
        for (int k = 0; k < 23; k++) s[1 + k] = c_sync_tail[k];
        for (int k = 0; k < 6; k++) s[24 + k] = c_sync_id[6][k];
        v = s[p];
        return;
    }
    p -= 30;
    v = c_guard20[p % 20];
}

__host__ __device__ inline int next_starts_010(const uint8_t *b, int i, int n) {
    if (i >= n) return 0;
    if (b[i] == 0 && b[i + 1] == 1) return 1;
    if (b[i] == 1) return 0;
    if (i + 4 > n) return 0;
    if (b[i + 2] == 1) return 1;
    if (b[i + 3] == 1) return 0;
    if (i + 6 > n) return 1;
    return b[i + 4] == 0;
}

// returns code length in channel bits, data bits used, termination flag
__host__ __device__ inline void encode_word(const uint8_t *b, int i, int n, int prev, uint8_t code[12], int &clen,
                                            int &used, int &term) {
    for (int k = 0; k < 12; k++) code[k] = 0;
    int r = n - i;
    int b0 = b[i], b1 = b[i + 1];
    if (b0 == 0 && b1 == 1) {
        code[1] = 1;
        clen = 3;
        used = 2;
        term = 0;
        return;
    }
    if (b0 == 1 && b1 == 0) {
        code[2] = 1;
        clen = 3;
        used = 2;
        term = 0;
        return;
    }
    if (b0 == 1) {
        if (r >= 6 && b[i + 2] == 0 && b[i + 3] == 1 && b[i + 4] == 1 && b[i + 5] == 1 &&
            next_starts_010(b, i + 6, n)) {
            code[2] = 1;
            clen = 9;
            used = 6;
            term = 0;
            return;
        }
        if (prev == 0) {
            code[0] = 1;
            code[2] = 1;
        }
        clen = 3;
        used = 2;
        term = 0;
        return;
    }
    // "00"
    if (r >= 4) {
        int b2 = b[i + 2], b3 = b[i + 3];
        if (b2 == 1 || b3 == 1) {
            if (b2 == 1) code[1] = 1;
            if (b3 == 1) code[3] = 1;
            clen = 6;
            used = 4;
            term = 0;
            return;
        }
        if (r >= 6) {
            int b4 = b[i + 4], b5 = b[i + 5];
            if (r >= 8 && b5 == 0 && b[i + 6] == 0 && b[i + 7] == 0) {
                if (b4 == 0) code[1] = 1;
                code[3] = 1;
                code[6] = 1;
                code[9] = 1;
                clen = 12;
                used = 8;
                term = 0;
                return;
            }
            if (b4 == 0) code[1] = 1;
            code[3] = 1;
            if (b5 == 1) code[6] = 1;
            clen = 9;
            used = 6;
            term = 0;
            return;
        }
        code[1] = 1;
        code[3] = 1;
        clen = 6;
        used = 4;
        term = 1;
        return;
    }
    clen = 3;
    used = 2;
    term = 1;
}

__host__ __device__ inline void push(Chan &st, const uint8_t *code, int clen, uint8_t *out, int &op) {
    for (int k = 0; k < clen; k++) {
        uint8_t c = code[k];
        if (c != 0) st.level = -st.level;
        st.rds += st.level;
        if (out) out[op++] = c;
    }
    st.prev = code[clen - 1];
}

// score of a look-ahead track for the drive criterion (0=end, 1=pre, 2=peak, 3=sumsq)
__host__ __device__ inline long long score(const int *track, int n, int crit) {
    if (n < 4) return 0;
    int w0 = n > BLOCK_CBS ? n - BLOCK_CBS : 0;
    if (crit == 0) return track[n - 1] < 0 ? -track[n - 1] : track[n - 1];
    if (crit == 1) return track[n - 4] < 0 ? -track[n - 4] : track[n - 4];
    if (crit == 2) {
        long long m = 0;
        for (int k = w0; k < n; k++) {
            long long a = track[k] < 0 ? -track[k] : track[k];
            if (a > m) m = a;
        }
        return m;
    }
    long long s = 0;
    for (int k = w0; k < n; k++) s += (long long)track[k] * track[k];
    return s;
}

// one cluster: rows -> channel bits (frames + link).  cur/next are the scratch bit
// buffers (FRAME_IN_BITS each), track the look-ahead buffer.
__host__ __device__ void encode_cluster(const uint8_t *rows, Chan st, uint8_t *cbs, uint8_t *bits0, uint8_t *bits1,
                                        int *track, int crit, int placeholder, int tie) {
    int op = 0;
    int prev_frame_no = -1;
    for (int f = 0; f < FRAMES; f++) {
        // build this frame's modulator stream
        for (int k = 0; k < FRAME_IN_BITS; k++) bits0[k] = 0;
        const uint8_t *row = rows + (size_t)f * FRAME_BYTES;
        for (int d = 0; d < FRAME_DATA_BITS; d++) {
            int s = stream_of_data(d);
            bits0[s] = (row[d >> 3] >> (7 - (d & 7))) & 1;
        }
        // next frame (or link) for the look-ahead
        uint8_t *next = bits1;
        if (f + 1 < FRAMES) {
            for (int k = 0; k < FRAME_IN_BITS; k++) next[k] = 0;
            const uint8_t *row2 = rows + (size_t)(f + 1) * FRAME_BYTES;
            for (int d = 0; d < FRAME_DATA_BITS; d++) {
                int s = stream_of_data(d);
                next[s] = (row2[d >> 3] >> (7 - (d & 7))) & 1;
            }
        }
        uint8_t s30[SYNC_CBS];
        sync_bits(f, st.term, s30);
        st.term = 0;
        push(st, s30, SYNC_CBS, cbs, op);
        int dc = 0;
        int i = 0;
        while (i < FRAME_IN_BITS) {
            while (dc < DC_PER_FRAME && 25 + 46 * dc < i + 16) {
                int q = 25 + 46 * dc;
                int limit;
                if (dc + 1 < DC_PER_FRAME) {
                    int nq = q + 46;
                    limit = (nq + 1) * 3 / 2 - i * 3 / 2;
                    bits0[nq] = placeholder;
                } else {
                    limit = (FRAME_IN_BITS - i) * 3 / 2 + BLOCK_CBS;
                }
                long long sc[2];
                for (int v = 0; v < 2; v++) {
                    bits0[q] = v;
                    // simulate from (f, i) for `limit` channel bits
                    Chan s2 = st;
                    int tlen = 0;
                    int si = f, bi = i;
                    int at_start = 0;
                    uint8_t sync2[SYNC_CBS];
                    while (tlen < limit && si < FRAMES + 1) {
                        if (bi < 0) {  // start of a frame: push its sync
                            int fn = si;
                            int term2 = s2.term;
                            s2.term = 0;
                            if (fn < FRAMES) {
                                sync_bits(fn, term2, sync2);
                                for (int k = 0; k < SYNC_CBS && tlen < limit; k++) {
                                    uint8_t c = sync2[k];
                                    if (c) s2.level = -s2.level;
                                    s2.rds += s2.level;
                                    track[tlen++] = s2.rds;
                                }
                                s2.prev = sync2[SYNC_CBS - 1];
                                bi = 0;
                            } else {
                                // link
                                for (int k = 0; k < TOTAL_CBS - CLUSTER_CBS && tlen < limit; k++) {
                                    uint8_t c;
                                    link_at(k, c);
                                    if (c) s2.level = -s2.level;
                                    s2.rds += s2.level;
                                    track[tlen++] = s2.rds;
                                }
                                si = FRAMES + 1;
                                break;
                            }
                            continue;
                        }
                        const uint8_t *b = (si == f) ? bits0 : next;
                        uint8_t code[12];
                        int clen, used, term;
                        encode_word(b, bi, FRAME_IN_BITS, s2.prev, code, clen, used, term);
                        for (int k = 0; k < clen && tlen < limit; k++) {
                            uint8_t c = code[k];
                            if (c) s2.level = -s2.level;
                            s2.rds += s2.level;
                            track[tlen++] = s2.rds;
                        }
                        s2.prev = code[clen - 1];
                        s2.term = term;
                        bi += used;
                        if (bi >= FRAME_IN_BITS) {
                            si += 1;
                            bi = -1;  // push sync of si next
                        }
                    }
                    sc[v] = score(track, tlen, crit);
                }
                int v = (sc[0] == sc[1]) ? tie : (sc[0] < sc[1] ? 0 : 1);
                bits0[q] = v;
                dc++;
            }
            uint8_t code[12];
            int clen, used, term;
            encode_word(bits0, i, FRAME_IN_BITS, st.prev, code, clen, used, term);
            push(st, code, clen, cbs, op);
            st.term = term;
            i += used;
        }
    }
    // link
    for (int k = 0; k < TOTAL_CBS - CLUSTER_CBS; k++) {
        uint8_t c;
        link_at(k, c);
        cbs[op++] = c;
    }
    (void)prev_frame_no;
}

