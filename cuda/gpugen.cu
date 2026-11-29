// CUDA PoC for full GPU plan_range (Plan C):
//   - Shared-memory 234-state Pull-DP for direct BIS / boundary / miss blocks
//   - Open-addressed read-only VRAM memo hash table + warp-level Top-K merge
//   - Parallel traceback + LDC cluster packing
//
// Build (vcvars64):
//   nvcc -O3 -arch=sm_86 -shared -Xcompiler "/MD" cuda\gpugen.cu -o out\rayink_gpugen.dll

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define RI_EXPORT extern "C" __declspec(dllexport)
#else
#define RI_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// ---- BD physical constants ----
static constexpr int FRAME_IN_BITS = 1268;
static constexpr int SYNC_CBS = 30;
static constexpr int DC_PER_FRAME = 28;
static constexpr int BLOCK_CBS = 69;
static constexpr int DESIGN_FRAMES = 431;
static constexpr int FRAMES_PER_AU = 31;
static constexpr int LDC_COLS = 152;
static constexpr int BRIDGE_BLOCKS = 4;
static constexpr int B_FIRST = BRIDGE_BLOCKS;
static constexpr int B_END = DESIGN_FRAMES * DC_PER_FRAME; // 12068
static constexpr int N_BLOCKS = B_END - B_FIRST;           // 12064

// ---- Pull-DP compact state space (rds_max <= 12) ----
static constexpr int N_CLS_DP = 18;    // layers 1..nl-1
static constexpr int N_CLS_START = 26; // layer 0 (includes fl=2 from 2-bit DC words)
static constexpr int N_RDS = 13;       // -12..+12 with fixed layer parity -> max 13 values
static constexpr int N_STATES_DP = N_CLS_DP * N_RDS;       // 234
static constexpr int N_STATES_START = N_CLS_START * N_RDS; // 338
static constexpr int MAX_KEEP = 24;
static constexpr int MEMO_WARP_SLOTS = 512;
static constexpr int MEMO_MAX_TRANS = 24 * 12; // 288
static constexpr int END_HASH_SLOTS = 512;
static constexpr int MAX_DIRECT_CANDS = 192;
static constexpr int N_GROUPS = 9;
static constexpr int MAX_GROUP_EDGES = 64;
static constexpr int K_SUF = 8;
static constexpr int MAX_SUF_DBINS = 16;
static constexpr int MAX_MID_PREF = 24;
static constexpr uint32_t EMPTY_KEY = 0xFFFFFFFFu;
static constexpr uint32_t MEMO_EMPTY_OFF = 0xFFFFFFFFu;

static __constant__ int d_bis_split_l[3] = {9, 7, 6};

struct CodeDef {
    uint8_t len;
    uint8_t c[12];
    int8_t end;
    int8_t pre;
    int8_t lo;
    int8_t hi;
    uint8_t flip;
    uint8_t last;
    uint8_t s010;
};

struct WordDef {
    uint8_t bits;
    uint8_t n;
    uint8_t code;
    uint8_t s00;
};

struct DcwDef {
    uint8_t bits;
    uint8_t n;
    uint8_t a;
    uint8_t b;
};

struct GroupEdge {
    uint8_t grp;
    uint8_t src_lv;
    uint8_t wi;
    uint8_t dlayer;
    uint8_t ci;
    int8_t drds;
    int8_t lo;
    int8_t hi;
};

struct MemoSlot {
    uint32_t start;
    int32_t dbin;
    uint32_t meta;    // phi | (kind << 16) | ((uint8_t)sig << 24)
    uint32_t off_cnt; // (offset << 4) | count, or MEMO_EMPTY_OFF
};

struct MemoTrans {
    uint32_t end;
    float score;
    uint64_t bits_fail; // low 46 bits = bits, bits 48..55 = fail
};

struct SolverParams {
    int g_m;
    int g_s;
    int rds_max;
    int emargin;
    int keep;
    float beam;
    float penalty;
    int phi_bins;
    int repair;
};

struct DirectItem {
    uint16_t c;
    uint16_t b;
};

struct DirectCand {
    uint32_t st;
    float score;
    uint64_t bits_from_fail; // bits 0..45: bits, bits 46..53: from, bits 54..61: fail
};

struct alignas(8) SuffixKey {
    uint32_t end_st;
    float score;
};

struct SuffixPayload {
    uint64_t bits_suf;
    int8_t mn[2];
    int8_t mx[2];
    int8_t e_end[2];
    int8_t e_pre[2];
    int16_t s1[2];
    uint16_t sq[2];
};

struct MidPrefix {
    uint32_t mid_st;
    float score;
    uint32_t bits_pre;
    int8_t mn;
    int8_t mx;
    int16_t s1;
    uint16_t sq;
    uint8_t sidx;
    uint8_t pad;
};

// ---- Device constant tables ----
__constant__ CodeDef d_codes[16];
__constant__ WordDef d_words[13];
__constant__ DcwDef d_dcw[12];
__constant__ uint8_t d_w_code[2][13];
__constant__ uint8_t d_sync_order[31];
__constant__ uint8_t d_sync_id[7][6];
__constant__ uint8_t d_sync_tail[23];
__constant__ int8_t d_raw_to_compact[128];
__constant__ uint8_t d_compact_to_raw[26];
__constant__ uint32_t d_grp_mask[N_GROUPS][2];
__constant__ uint16_t d_gedge_off[N_CLS_DP + 1];
__constant__ GroupEdge d_gedges[MAX_GROUP_EDGES];
__constant__ uint16_t d_wfit_free23[23];
__constant__ uint16_t d_dmask_free23[23];
__constant__ uint16_t d_wfit_free13[13];
__constant__ uint16_t d_dmask_free13[13];
__constant__ uint16_t d_stream_of_data[1240];
__constant__ SolverParams d_params;
__constant__ int32_t d_suf_dbins[MAX_SUF_DBINS];
__constant__ float d_suf_dqs[MAX_SUF_DBINS];
__constant__ int d_suf_n_dbins;

// ---- Host-side constants matching trellis.rs & consts.rs ----
static const uint8_t H_CODE_BITS[16][12] = {
    {0, 1, 0},
    {0, 0, 1},
    {1, 0, 1},
    {0, 0, 0},
    {0, 0, 0, 1, 0, 0},
    {0, 1, 0, 0, 0, 0},
    {0, 1, 0, 1, 0, 0},
    {0, 1, 0, 1, 0, 0, 0, 0, 0},
    {0, 1, 0, 1, 0, 0, 1, 0, 0},
    {0, 0, 0, 1, 0, 0, 0, 0, 0},
    {0, 0, 0, 1, 0, 0, 1, 0, 0},
    {0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0},
    {0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0},
    {0, 0, 1, 0, 0, 0, 0, 0, 0},
    {0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0},
    {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0},
};
static const uint8_t H_CODE_LEN[16] = {3, 3, 3, 3, 6, 6, 6, 9, 9, 9, 9, 12, 12, 9, 12, 12};
static const WordDef H_WORDS[13] = {
    {0b01, 2, 0, 0},       {0b10, 2, 1, 0},       {0b11, 2, 2, 0},       {0b0001, 4, 4, 1},
    {0b0010, 4, 5, 1},     {0b0011, 4, 6, 1},     {0b000000, 6, 7, 1},   {0b000001, 6, 8, 1},
    {0b000010, 6, 9, 1},   {0b000011, 6, 10, 1},  {0b00000000, 8, 11, 1},{0b00001000, 8, 12, 1},
    {0b110111, 6, 13, 0},
};
static const DcwDef H_DCW[12] = {
    {0b10, 2, 1, 2},        {0b11, 2, 2, 1},        {0b0010, 4, 5, 6},     {0b0011, 4, 6, 5},
    {0b000010, 6, 9, 10},   {0b000011, 6, 10, 9},   {0b000000, 6, 7, 8},   {0b000001, 6, 8, 7},
    {0b00000000, 8, 11, 14},{0b00000001, 8, 14, 11},{0b00001000, 8, 12, 15},{0b00001001, 8, 15, 12},
};
static const uint8_t H_SYNC_ORDER[31] = {0, 1, 2, 3, 3, 1, 4, 1, 5, 5, 4, 3, 4, 6, 6, 3,
                                         5, 3, 2, 2, 5, 6, 5, 1, 1, 6, 2, 6, 4, 4, 2};
static const uint8_t H_SYNC_ID[7][6] = {
    {0, 0, 0, 0, 0, 1}, {0, 1, 0, 0, 1, 0}, {1, 0, 1, 0, 0, 0}, {1, 0, 0, 0, 0, 1},
    {0, 0, 0, 1, 0, 0}, {0, 0, 1, 0, 0, 1}, {0, 1, 0, 0, 0, 0},
};
static const uint8_t H_SYNC_TAIL[23] = {0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0};

// ---- Device helpers ----
__device__ __forceinline__ uint32_t order_f32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float unorder_f32(uint32_t o) {
    uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint32_t pack_bstate(int prev, int lv, int a, int fl, int rds, int m2) {
    return (uint32_t)(prev & 1) | ((uint32_t)(lv & 1) << 1) | ((uint32_t)(a & 3) << 2) |
           ((uint32_t)(fl & 3) << 4) | ((uint32_t)(rds + 512) << 6) |
           (((uint32_t)(m2 + 32768) & 0xFFFFu) << 16);
}

__device__ __forceinline__ void unpack_bstate(uint32_t p, int &prev, int &lv, int &a, int &fl, int &rds, int &m2) {
    prev = (int)(p & 1u);
    lv = (int)((p >> 1) & 1u);
    a = (int)((p >> 2) & 3u);
    fl = (int)((p >> 4) & 3u);
    rds = (int)((p >> 6) & 1023u) - 512;
    m2 = (int)(int16_t)(((p >> 16) & 0xFFFFu) - 32768);
}

__device__ __forceinline__ uint32_t hash_memo(uint32_t start, int32_t dbin, uint32_t meta) {
    uint64_t x = 0;
    auto mix = [&](uint64_t v) {
        x = (x ^ v) * 0x9E3779B97F4A7C15ULL;
        x = (x << 29) | (x >> 35);
    };
    mix((uint64_t)start);
    mix((uint64_t)(uint32_t)dbin);
    mix((uint64_t)meta);
    x ^= x >> 33;
    x *= 0xFF51AFD7ED558CCDULL;
    x ^= x >> 33;
    return (uint32_t)x;
}

__device__ __forceinline__ uint32_t hash_st(uint32_t st) {
    uint32_t x = st * 0x9E3779B1u;
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    return x;
}

__device__ __forceinline__ void block_info(int b, int &f, int &j, int &b0, int &nbits, int &kind) {
    f = b / DC_PER_FRAME;
    j = b - f * DC_PER_FRAME;
    if (j == 0) {
        b0 = 0;
        nbits = 26;
        kind = 1 + (int)d_sync_order[f % FRAMES_PER_AU];
    } else {
        b0 = 26 + 46 * (j - 1);
        nbits = 46;
        if (j == 7 || j == 14 || j == 21) {
            kind = 8 + (j / 7);
        } else if (j == DC_PER_FRAME - 1) {
            kind = 12;
        } else {
            kind = 0;
        }
    }
}

__device__ __forceinline__ int r_min_layer(int li, int p0, int rmax) {
    return -rmax + ((li ^ p0 ^ (rmax & 1)) & 1);
}

// ---- Memo span kernel: 1 warp (32 lanes) per cluster, 4 warps per 128-thread block ----
__global__ void __launch_bounds__(128, 3) memo_span_kernel(
    int n_clusters, int b_start, int b_end, const uint8_t *__restrict__ bis_all,
    const int32_t *__restrict__ dbin_all, const uint16_t *__restrict__ phi_all,
    const MemoSlot *__restrict__ memo_slots, uint32_t memo_mask, const MemoTrans *__restrict__ memo_trans,
    uint32_t *__restrict__ cur_st, float *__restrict__ cur_sc, uint32_t *__restrict__ cur_len,
    double *__restrict__ score_off, uint64_t *__restrict__ arena, uint32_t *__restrict__ st429_cands,
    DirectItem *__restrict__ direct_queue, uint32_t *__restrict__ direct_cnt, uint32_t *__restrict__ miss_cnt) {
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c = (int)blockIdx.x * 4 + warp_in_blk;
    if (c >= n_clusters) return;

    __shared__ uint32_t s_keys[4][MEMO_WARP_SLOTS];
    __shared__ uint64_t s_vals[4][MEMO_WARP_SLOTS];
    __shared__ uint32_t s_lane_off[4][MAX_KEEP];
    __shared__ uint16_t s_cand_slot[4][MEMO_MAX_TRANS];
    __shared__ float s_cand_sc[4][MEMO_MAX_TRANS];
    __shared__ uint32_t s_npass[4];
    __shared__ uint32_t s_best_ord[4];

    uint32_t *wk = s_keys[warp_in_blk];
    uint64_t *wv = s_vals[warp_in_blk];

    uint32_t clen = cur_len[c];
    if (clen == 0) return;

    const int last_b = B_END - 1;
    const float beam = d_params.beam;
    const int keep = d_params.keep;

    for (int b = b_start; b < b_end; b++) {
        int f, j, b0, nbits, kind;
        block_info(b, f, j, b0, nbits, kind);
        bool bis_nz = false;
        if (j == 7 || j == 14 || j == 21) {
            bis_nz = bis_all[(size_t)(c * DESIGN_FRAMES + f) * 3 + (j / 7 - 1)] != 0;
        }
        if (b == last_b || bis_nz) {
            if (lane == 0) {
                uint32_t pos = atomicAdd(direct_cnt, 1u);
                direct_queue[pos] = {(uint16_t)c, (uint16_t)b};
            }
            return;
        }

        // Normalize input scores across lanes
        float my_sc = (lane < (int)clen) ? cur_sc[c * MAX_KEEP + lane] : -1e30f;
        float max_in = my_sc;
        for (int off = 16; off > 0; off >>= 1) {
            max_in = fmaxf(max_in, __shfl_xor_sync(0xFFFFFFFFu, max_in, off));
        }
        my_sc -= max_in;
        uint32_t my_st = (lane < (int)clen) ? cur_st[c * MAX_KEEP + lane] : 0u;

        // Memo lookup in parallel for lanes 0..clen-1
        int sig = (j & 1) ? -1 : 1;
        int32_t dbin = dbin_all[(size_t)c * B_END + b];
        uint16_t phi = phi_all[(size_t)c * B_END + b];
        uint32_t meta = (uint32_t)phi | ((uint32_t)kind << 16) | (((uint32_t)(uint8_t)(int8_t)sig) << 24);

        bool missed = false;
        uint32_t t_off = 0;
        uint8_t t_cnt = 0;
        if (lane < (int)clen) {
            uint32_t slot = hash_memo(my_st, dbin, meta) & memo_mask;
            while (true) {
                MemoSlot ms = memo_slots[slot];
                if (ms.off_cnt == MEMO_EMPTY_OFF) {
                    missed = true;
                    break;
                }
                if (ms.start == my_st && ms.dbin == dbin && ms.meta == meta) {
                    t_off = ms.off_cnt >> 4;
                    t_cnt = (uint8_t)(ms.off_cnt & 0xFu);
                    break;
                }
                slot = (slot + 1u) & memo_mask;
            }
        }
        if (__any_sync(0xFFFFFFFFu, missed)) {
            if (lane == 0) {
                uint32_t pos = atomicAdd(direct_cnt, 1u);
                direct_queue[pos] = {(uint16_t)c, (uint16_t)b};
                atomicAdd(miss_cnt, 1u);
            }
            return;
        }
        if (lane < (int)clen) {
            s_lane_off[warp_in_blk][lane] = t_off;
        }

        // Clear warp hash table
        for (int s = lane; s < MEMO_WARP_SLOTS; s += 32) {
            wk[s] = EMPTY_KEY;
            wv[s] = 0ULL;
        }
        if (lane == 0) {
            score_off[c] += (double)max_in;
            s_best_ord[warp_in_blk] = 0u;
            s_npass[warp_in_blk] = 0u;
        }
        __syncwarp();

        // Expand transitions into shared hash table (lane -> t_cnt <= 12)
        if (lane < (int)clen) {
            for (int ti = 0; ti < (int)t_cnt; ti++) {
                MemoTrans tr = memo_trans[t_off + ti];
                float nsc = my_sc + tr.score;
                uint32_t ord = order_f32(nsc);
                uint32_t tid = (uint32_t)((lane << 4) | ti);
                uint32_t slot = hash_st(tr.end) & (MEMO_WARP_SLOTS - 1);
                while (true) {
                    uint32_t prev = atomicCAS(&wk[slot], EMPTY_KEY, tr.end);
                    if (prev == EMPTY_KEY || prev == tr.end) break;
                    slot = (slot + 1u) & (MEMO_WARP_SLOTS - 1);
                }
                atomicMax((unsigned long long *)&wv[slot], ((uint64_t)ord << 32) | (uint64_t)tid);
                atomicMax(&s_best_ord[warp_in_blk], ord);
            }
        }
        __syncwarp();

        uint32_t best_ord = s_best_ord[warp_in_blk];
        if (best_ord == 0u) {
            if (lane == 0) cur_len[c] = 0u;
            return;
        }
        float thresh = unorder_f32(best_ord) - beam;

        // Compact passing slots. The order written here is racy (atomicCAS insertion order),
        // so nothing downstream may depend on it.
        for (int s = lane; s < MEMO_WARP_SLOTS; s += 32) {
            uint64_t val = wv[s];
            if (wk[s] != EMPTY_KEY && val != 0ULL) {
                float sc = unorder_f32((uint32_t)(val >> 32));
                if (sc >= thresh) {
                    uint32_t idx = atomicAdd(&s_npass[warp_in_blk], 1u);
                    if (idx < MEMO_MAX_TRANS) {
                        s_cand_slot[warp_in_blk][idx] = (uint16_t)s;
                        s_cand_sc[warp_in_blk][idx] = sc;
                    }
                }
            }
        }
        __syncwarp();

        uint32_t npass = s_npass[warp_in_blk];
        if (npass > (uint32_t)MEMO_MAX_TRANS) npass = (uint32_t)MEMO_MAX_TRANS;
        uint32_t out_n = (npass <= (uint32_t)keep) ? npass : (uint32_t)keep;

        size_t bi = (size_t)(b - B_FIRST);
        size_t a_base = (bi * (size_t)n_clusters + (size_t)c) * MAX_KEEP;

        // Deterministic emission: order by (score desc, end state asc) so the outgoing beam is a
        // pure function of the candidate set. Emitting in slot order made two identical runs
        // produce different codewords (ties resolved by race order).
        if (npass <= 32u) {
            // Fast path: one candidate per lane, rank = how many candidates beat it.
            float my_v = (lane < (int)npass) ? s_cand_sc[warp_in_blk][lane] : -1e30f;
            uint32_t my_e = (lane < (int)npass) ? wk[s_cand_slot[warp_in_blk][lane]] : 0xFFFFFFFFu;
            uint32_t rank = 0u;
            for (int j = 0; j < 32; j++) {
                float o_v = __shfl_sync(0xFFFFFFFFu, my_v, j);
                uint32_t o_e = __shfl_sync(0xFFFFFFFFu, my_e, j);
                if (o_v > my_v || (o_v == my_v && o_e < my_e)) rank++;
            }
            if (lane < (int)npass && rank < (uint32_t)keep) {
                uint16_t sl = s_cand_slot[warp_in_blk][lane];
                uint64_t val = wv[sl];
                uint32_t tid = (uint32_t)val;
                uint32_t from_i = tid >> 4;
                uint32_t ti = tid & 0xFu;
                MemoTrans tr = memo_trans[s_lane_off[warp_in_blk][from_i] + ti];
                uint64_t bits46 = tr.bits_fail & ((1ULL << 46) - 1ULL);
                uint64_t fail8 = (tr.bits_fail >> 48) & 0xFFULL;
                cur_st[c * MAX_KEEP + rank] = my_e;
                cur_sc[c * MAX_KEEP + rank] = my_v;
                arena[a_base + rank] = bits46 | ((uint64_t)from_i << 46) | (fail8 << 54);
                if (b == 429 * DC_PER_FRAME + (DC_PER_FRAME - 1)) {
                    st429_cands[c * MAX_KEEP + rank] = my_e;
                }
            }
            __syncwarp();
            if (lane == 0) cur_len[c] = out_n;
            clen = out_n;
            __syncwarp();
            continue;
        }
        for (uint32_t r = 0; r < out_n; r++) {
            float b_r = -1e30f;
            uint32_t b_e = 0xFFFFFFFFu;
            int b_k = -1;
            for (uint32_t k = lane; k < npass; k += 32) {
                float v = s_cand_sc[warp_in_blk][k];
                uint32_t e = wk[s_cand_slot[warp_in_blk][k]];
                if (v > b_r || (v == b_r && e < b_e)) {
                    b_r = v;
                    b_e = e;
                    b_k = (int)k;
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                float o_sc = __shfl_xor_sync(0xFFFFFFFFu, b_r, off);
                uint32_t o_e = __shfl_xor_sync(0xFFFFFFFFu, b_e, off);
                int o_k = __shfl_xor_sync(0xFFFFFFFFu, b_k, off);
                if (o_sc > b_r || (o_sc == b_r && o_e < b_e)) {
                    b_r = o_sc;
                    b_e = o_e;
                    b_k = o_k;
                }
            }
            if (lane == 0 && b_k >= 0) {
                s_cand_sc[warp_in_blk][b_k] = -1e31f;
                uint16_t sl = s_cand_slot[warp_in_blk][b_k];
                uint64_t val = wv[sl];
                uint32_t tid = (uint32_t)val;
                uint32_t from_i = tid >> 4;
                uint32_t ti = tid & 0xFu;
                MemoTrans tr = memo_trans[s_lane_off[warp_in_blk][from_i] + ti];
                uint64_t bits46 = tr.bits_fail & ((1ULL << 46) - 1ULL);
                uint64_t fail8 = (tr.bits_fail >> 48) & 0xFFULL;
                cur_st[c * MAX_KEEP + r] = b_e;
                cur_sc[c * MAX_KEEP + r] = b_r;
                arena[a_base + r] = bits46 | ((uint64_t)from_i << 46) | (fail8 << 54);
                if (b == 429 * DC_PER_FRAME + (DC_PER_FRAME - 1)) {
                    st429_cands[c * MAX_KEEP + r] = b_e;
                }
            }
            __syncwarp();
        }
        if (lane == 0) cur_len[c] = out_n;
        clen = out_n;
        __syncwarp();
    }
}

// ---- Pull-DP shared memory workspace (~30.5 KB, 3 blocks/SM on SM 8.6) ----
struct DirectSmem {
    float score0[N_STATES_START];
    uint8_t start0[N_STATES_START];
    float ring[4][N_STATES_DP];
    float g_sc[4][N_GROUPS][2 * N_RDS];
    uint8_t g_cls[4][N_GROUPS][2 * N_RDS];
    union alignas(8) {
        uint16_t bp[22][N_STATES_DP];
        struct {
            uint16_t bp_prefix_pad[12][N_STATES_DP];
            MidPrefix mids[MAX_MID_PREF];
        };
    };
    float c[BLOCK_CBS];
    float dot[4][16];
    uint16_t wfit[23];
    uint16_t dmask[23];
    uint8_t fixed[46];
    uint8_t sync[SYNC_CBS];
    uint32_t end_key[END_HASH_SLOTS];
    uint64_t end_val[END_HASH_SLOTS];
    DirectCand cands[MAX_DIRECT_CANDS];
    CodeDef codes[16];
    DcwDef dcw[12];
    GroupEdge gedges[MAX_GROUP_EDGES];
    uint32_t grp_mask[N_GROUPS][2];
    uint16_t gedge_off[N_CLS_DP + 1];
    uint8_t w_code[2][13];
    uint8_t compact_to_raw[26];
    uint32_t n_cands;
    uint32_t best_ord;
    uint32_t n_pass;
    uint16_t pass_idx[MAX_DIRECT_CANDS];
    uint32_t n_repairs;
    uint16_t repair_idx[MAX_DIRECT_CANDS];
    int p0;
    uint32_t cur_st[MAX_KEEP];
    float cur_sc[MAX_KEEP];
    uint32_t rep_best_ord;
    uint64_t rep_best_val;
};

__device__ __forceinline__ void eval_fail_mask(int m2_in, uint64_t bits, const int8_t *track, const int8_t *alt,
                                               int alt_len, uint8_t &fail_out) {
    if (m2_in == -32768) {
        fail_out = 0;
        return;
    }
    int dc_bit = (int)(bits & 1ULL);
    int m2 = m2_in;
    uint8_t mask = 0;
    for (int ph = 0; ph < 2; ph++) {
        int mn = 1000000, mx = -1000000;
        int s1 = 0, sq_a = 0;
        int sw = (ph != dc_bit) ? (BLOCK_CBS - alt_len) : BLOCK_CBS;
        int e_end = 0, e_pre = 0;
        for (int k = 0; k < BLOCK_CBS; k++) {
            int x = (k < sw) ? (int)track[k] : (int)alt[k - sw];
            if (x < mn) mn = x;
            if (x > mx) mx = x;
            s1 += x;
            sq_a += x * x;
            if (k == BLOCK_CBS - 1) e_end = x;
            if (k == BLOCK_CBS - 4) e_pre = x;
        }
        int pk_a = max(abs(mn), abs(mx));
        int pk_b = max(abs(m2 - mn), abs(m2 - mx));
        long long sq_b = (long long)sq_a - 2LL * m2 * s1 + (long long)BLOCK_CBS * m2 * m2;
        if (abs(e_end) >= abs(m2 - e_end)) mask |= (uint8_t)(1u << (4 * ph));
        if (abs(e_pre) >= abs(m2 - e_pre)) mask |= (uint8_t)(1u << (1 + 4 * ph));
        if (pk_a >= pk_b) mask |= (uint8_t)(1u << (2 + 4 * ph));
        if ((long long)sq_a >= sq_b) mask |= (uint8_t)(1u << (3 + 4 * ph));
    }
    fail_out = mask;
}

__device__ void run_pull_dp_pass(DirectSmem &sm, int n_starts, const uint32_t *starts_st, const float *starts_sc,
                                   int f, int j, int nbits, int nl, int sync_len, int sig, int rmax, bool has_cap,
                                   int cap_side, int cap_bound, bool has_m2_in, int m2_in, bool has_end_req,
                                   uint32_t end_req, int start_li = 0, int dp_end_li = -1, int fixed_mid_st = -1,
                                   int fixed_p0 = -1, bool extract_dcw = true) {
    const int t = threadIdx.x;
    const int end_li = (dp_end_li < 0) ? nl : dp_end_li;
    if (start_li == 0) {
        for (int i = t; i < N_STATES_START; i += blockDim.x) {
            sm.score0[i] = -1e30f;
            sm.start0[i] = 0;
        }
        if (t == 0) sm.p0 = -1;
        __syncthreads();

        // Insert start states into layer 0 (serial over <= 24 starts is tiny; keeps atomic-free)
        if (t == 0) {
            for (int k = 0; k < n_starts; k++) {
                int prev, lv, a, fl, rds, m2;
                unpack_bstate(starts_st[k], prev, lv, a, fl, rds, m2);
                float sc = starts_sc[k];
                int level = (lv == 0) ? 1 : -1;
                if (sync_len > 0) {
                    for (int q = 0; q < SYNC_CBS; q++) {
                        if (sm.sync[q]) level = -level;
                        rds += level;
                        sc += (float)level * sm.c[q];
                    }
                    prev = (int)sm.sync[SYNC_CBS - 1];
                    a = 0;
                    fl = 0;
                }
                if (abs(rds) > rmax) continue;
                if (sm.p0 < 0) sm.p0 = rds & 1;
                int raw_cls = (prev & 1) | ((level < 0 ? 1 : 0) << 1) | ((a & 3) << 2) | ((fl & 3) << 5);
                int cls0 = d_raw_to_compact[raw_cls];
                int rmin0 = r_min_layer(0, sm.p0, rmax);
                int ridx0 = (rds - rmin0) >> 1;
                int st0 = cls0 * N_RDS + ridx0;
                if (sc > sm.score0[st0]) {
                    sm.score0[st0] = sc;
                    sm.start0[st0] = (uint8_t)k;
                }
            }
        }
    } else {
        int s4 = start_li & 3;
        for (int st = t; st < N_STATES_DP; st += blockDim.x) {
            sm.ring[s4][st] = (st == fixed_mid_st) ? 0.0f : -1e30f;
        }
        if (t == 0) sm.p0 = fixed_p0;
    }
    __syncthreads();
    if (sm.p0 < 0) return;

    const int p0 = sm.p0;
    auto compute_dot = [&](int src_li) {
        if (t < 16) {
            int pcb = sync_len + src_li * 3;
            int clen = sm.codes[t].len;
            float acc = 0.0f;
            if (pcb + clen <= BLOCK_CBS) {
                float lv = 1.0f;
                for (int q = 0; q < clen; q++) {
                    if (sm.codes[t].c[q]) lv = -lv;
                    acc += lv * sm.c[pcb + q];
                }
            }
            sm.dot[src_li & 3][t] = acc;
        }
    };

    auto compute_groups = [&](int src_li) {
        int s4 = src_li & 3;
        uint32_t cls_cap = (src_li == 0) ? 0xFFFFFFFFu : ((1u << N_CLS_DP) - 1u);
        for (int gi = t; gi < N_GROUPS * 2 * N_RDS; gi += blockDim.x) {
            int grp = gi / (2 * N_RDS);
            int rem = gi - grp * (2 * N_RDS);
            int lv = rem / N_RDS;
            int r_idx = rem - lv * N_RDS;
            uint32_t mask = sm.grp_mask[grp][lv] & cls_cap;
            float bsc = -1e30f;
            uint8_t bcls = 0;
            while (mask != 0u) {
                int cls = __ffs((int)mask) - 1;
                mask &= (mask - 1u);
                int st = cls * N_RDS + r_idx;
                float sc = (src_li == 0) ? sm.score0[st] : sm.ring[s4][st];
                if (sc > bsc) {
                    bsc = sc;
                    bcls = (uint8_t)cls;
                }
            }
            sm.g_sc[s4][grp][rem] = bsc;
            sm.g_cls[s4][grp][rem] = bcls;
        }
    };

    compute_dot(start_li);
    compute_groups(start_li);
    __syncthreads();

    for (int li = start_li + 1; li < end_li; li++) {
        int slot = li & 3;
        int rmin_dst = r_min_layer(li, p0, rmax);
        int src_rmin[4] = {
            r_min_layer(li - 1, p0, rmax),
            r_min_layer(li - 2, p0, rmax),
            r_min_layer(li - 3, p0, rmax),
            r_min_layer(li - 4, p0, rmax),
        };
        for (int st = t; st < N_STATES_DP; st += blockDim.x) {
            int dst_cls = st / N_RDS;
            int r_idx = st - dst_cls * N_RDS;
            int rds_dst = rmin_dst + 2 * r_idx;
            float best_sc = -1e30f;
            uint16_t best_bp = 0;
            if (abs(rds_dst) <= rmax) {
                int e0 = sm.gedge_off[dst_cls];
                int e1 = sm.gedge_off[dst_cls + 1];
                for (int e = e0; e < e1; e++) {
                    GroupEdge ed = sm.gedges[e];
                    int dl = (int)ed.dlayer;
                    int src_li = li - dl;
                    if (src_li < start_li) continue;
                    if (((sm.wfit[src_li] >> ed.wi) & 1u) == 0u) continue;
                    int rds_src = rds_dst - (int)ed.drds;
                    if (rds_src + (int)ed.lo < -rmax || rds_src + (int)ed.hi > rmax) continue;
                    if (has_cap) {
                        int v = (cap_side > 0) ? (rds_src + (int)ed.hi) : -(rds_src + (int)ed.lo);
                        if (v > cap_bound) continue;
                    }
                    int dm1 = dl - 1;
                    int sr_idx = (rds_src - src_rmin[dm1]) >> 1;
                    int s4 = src_li & 3;
                    int rem = (int)ed.src_lv * N_RDS + sr_idx;
                    float src_sc = sm.g_sc[s4][ed.grp][rem];
                    if (src_sc <= -1e29f) continue;
                    float delta = (ed.src_lv ? -1.0f : 1.0f) * sm.dot[s4][ed.ci];
                    float nsc = src_sc + delta;
                    if (nsc > best_sc) {
                        best_sc = nsc;
                        int src_st = (int)sm.g_cls[s4][ed.grp][rem] * N_RDS + sr_idx;
                        best_bp = (uint16_t)((src_st << 6) | ((int)ed.wi << 2) | dm1);
                    }
                }
            }
            sm.ring[slot][st] = best_sc;
            sm.bp[li - 1][st] = best_bp;
        }
        __syncthreads();
        if (li + 1 < end_li || (extract_dcw && li >= nl - 4)) compute_dot(li);
        if (li + 1 < end_li) compute_groups(li);
        __syncthreads();
    }

    if (!extract_dcw) return;

    // Extract DC-word endpoints from src_li in [nl-4, nl-1]
    if (!has_end_req) {
        for (int i = t; i < END_HASH_SLOTS; i += blockDim.x) {
            sm.end_key[i] = EMPTY_KEY;
            sm.end_val[i] = 0ULL;
        }
        if (t == 0) {
            sm.n_cands = 0;
            sm.best_ord = 0;
        }
    } else {
        if (t == 0) {
            sm.rep_best_ord = 0;
            sm.rep_best_val = 0ULL;
        }
    }
    __syncthreads();

    const int gm = d_params.g_m;
    const int gs = d_params.g_s;
    const int emargin = d_params.emargin;
    const bool last_dc = (j == DC_PER_FRAME - 1);
    const int end_level = -sig;

    // 4 src layers * 234 states = 936 items
    for (int idx = t; idx < 4 * N_STATES_DP; idx += blockDim.x) {
        int off_li = idx / N_STATES_DP; // 0..3
        int src_st = idx - off_li * N_STATES_DP;
        int src_li = (nl - 4) + off_li;
        if (src_li < 0) continue;
        uint16_t dm = sm.dmask[src_li];
        if (dm == 0) continue;

        float src_sc = (src_li == 0) ? sm.score0[src_st] : sm.ring[src_li & 3][src_st];
        if (src_sc <= -1e29f) continue;

        int src_cls = src_st / N_RDS;
        int r_idx = src_st - src_cls * N_RDS;
        int rds = r_min_layer(src_li, p0, rmax) + 2 * r_idx;
        if (abs(rds) > rmax) continue;

        uint8_t rc = sm.compact_to_raw[src_cls];
        int prev = rc & 1;
        int lv = (rc >> 1) & 1;
        int level = (lv == 0) ? 1 : -1;
        int a = (rc >> 2) & 3;
        int need = (rc >> 4) & 1;
        int fl = (rc >> 5) & 3;
        float lf = (float)level;

        while (dm != 0) {
            int di = __ffs((int)dm) - 1;
            dm &= (uint16_t)(dm - 1);
            DcwDef d = sm.dcw[di];
            bool two = (d.n == 2);
            int ca = (d.a == 2) ? (2 + prev) : (int)d.a;
            int cb = (d.b == 2) ? (2 + prev) : (int)d.b;
            CodeDef ka = sm.codes[ca];
            CodeDef kb = sm.codes[cb];
            if (need == 1 && !(ka.s010 && kb.s010)) continue;
            if (a == 3 && (ka.s010 || kb.s010)) continue;
            if (fl == 1 && !two) continue;

            int ea = rds + level * (int)ka.end;
            int eb = rds + level * (int)kb.end;
            if (sig * (ea + eb) < 2 * gm) continue;
            int pa = rds + level * (int)ka.pre;
            int pb = rds + level * (int)kb.pre;
            int es[4] = {ea, eb, pa, pb};
            bool ok = true;
            if (has_m2_in) {
                for (int q = 0; q < 4; q++) {
                    if (abs(m2_in - es[q]) - abs(es[q]) < emargin) {
                        ok = false;
                        break;
                    }
                }
            } else {
                for (int q = 0; q < 4; q++) {
                    if (sig * es[q] < gs) {
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) continue;

            int lo = (level > 0) ? (rds + (int)ka.lo) : (rds - (int)ka.hi);
            int hi = (level > 0) ? (rds + (int)ka.hi) : (rds - (int)ka.lo);
            if (lo < -rmax || hi > rmax) continue;
            if (has_cap) {
                int v = (cap_side > 0) ? hi : -lo;
                if (v > cap_bound) continue;
            }
            int nlevel = ka.flip ? -level : level;
            if (last_dc && nlevel != end_level) continue;

            int na = two ? ((a == 2) ? 3 : 1) : 0;
            int nfl = two ? ((prev == 1) ? 2 : 0) : ((d.n == 6) ? 1 : 0);
            uint32_t est = pack_bstate(ka.last, (nlevel < 0) ? 1 : 0, na, nfl, ea, ea + eb);
            if (has_end_req && est != end_req) continue;

            float nsc = src_sc + lf * sm.dot[src_li & 3][ca];
            uint32_t ord = order_f32(nsc);
            uint32_t packed_src = (uint32_t)((src_li << 16) | (src_st << 4) | di);
            uint64_t val = ((uint64_t)ord << 32) | (uint64_t)packed_src;

            if (!has_end_req) {
                uint32_t slot = hash_st(est) & (END_HASH_SLOTS - 1);
                for (int pr = 0; pr < END_HASH_SLOTS; pr++) {
                    uint32_t p = atomicCAS(&sm.end_key[slot], EMPTY_KEY, est);
                    if (p == EMPTY_KEY || p == est) break;
                    slot = (slot + 1u) & (END_HASH_SLOTS - 1);
                }
                atomicMax((unsigned long long *)&sm.end_val[slot], (unsigned long long)val);
                atomicMax(&sm.best_ord, ord);
            } else {
                atomicMax(&sm.rep_best_ord, ord);
                atomicMax((unsigned long long *)&sm.rep_best_val, (unsigned long long)val);
            }
        }
    }
    __syncthreads();
}

__device__ void trace_path_and_fail(const DirectSmem &sm, uint32_t packed_src, int p0, int rmax, int sync_len,
                                    const uint32_t *starts_st, bool check_fail, uint8_t &start_idx_out,
                                    uint64_t &bits_out, uint8_t &fail_out) {
    int src_li = (int)(packed_src >> 16);
    int src_st = (int)((packed_src >> 4) & 0xFFFu);
    int di = (int)(packed_src & 0xFu);

    uint8_t w_seq[24];
    uint16_t st_seq[24];
    int nw = 0;
    w_seq[nw] = (uint8_t)(16 + di);
    st_seq[nw] = (uint16_t)src_st;
    nw++;
    int li = src_li;
    int st = src_st;
    while (li > 0) {
        uint16_t bp = sm.bp[li - 1][st];
        int from_st = (int)(bp >> 6);
        int wi = (int)((bp >> 2) & 0xFu);
        int dlayer = (int)(bp & 3u) + 1;
        li -= dlayer;
        st = from_st;
        w_seq[nw] = (uint8_t)wi;
        st_seq[nw] = (uint16_t)st;
        nw++;
    }
    uint8_t sidx = sm.start0[st];
    start_idx_out = sidx;

    int prev0, lv0, a0, fl0, rds0, m2_in;
    unpack_bstate(starts_st[sidx], prev0, lv0, a0, fl0, rds0, m2_in);
    int level = (lv0 == 0) ? 1 : -1;
    int rds = rds0;

    int8_t track[BLOCK_CBS];
    int tp = 0;
    if (check_fail) {
        for (int q = 0; q < sync_len; q++) {
            if (sm.sync[q]) level = -level;
            rds += level;
            track[tp++] = (int8_t)rds;
        }
    }

    uint64_t bits = 0ULL;
    int8_t alt[12];
    int alt_len = 0;
    for (int k = nw - 1; k >= 0; k--) {
        int cur_st = (int)st_seq[k];
        uint8_t rc = sm.compact_to_raw[cur_st / N_RDS];
        int prev = rc & 1;
        uint8_t w = w_seq[k];
        uint8_t wb;
        int wn, ca, cb = -1;
        if (w >= 16) {
            DcwDef d = sm.dcw[w - 16];
            wb = d.bits;
            wn = d.n;
            ca = (d.a == 2) ? (2 + prev) : (int)d.a;
            cb = (d.b == 2) ? (2 + prev) : (int)d.b;
        } else {
            WordDef wd = d_words[w];
            wb = wd.bits;
            wn = wd.n;
            ca = (int)sm.w_code[prev][w];
        }
        bits = (bits << wn) | (uint64_t)wb;
        if (check_fail) {
            if (cb >= 0) {
                CodeDef kb = sm.codes[cb];
                int lv2 = level;
                int r2 = rds;
                for (int q = 0; q < (int)kb.len; q++) {
                    if (kb.c[q]) lv2 = -lv2;
                    r2 += lv2;
                    alt[q] = (int8_t)r2;
                }
                alt_len = kb.len;
            }
            CodeDef ka = sm.codes[ca];
            for (int q = 0; q < (int)ka.len; q++) {
                if (ka.c[q]) level = -level;
                rds += level;
                track[tp++] = (int8_t)rds;
            }
        }
    }
    bits_out = bits;
    if (check_fail) {
        eval_fail_mask(m2_in, bits, track, alt, alt_len, fail_out);
    } else {
        fail_out = 0;
    }
}

__global__ void __launch_bounds__(128, 3) precompute_suffix_kernel(int total_states, int phi_bins,
                                                                 uint8_t *__restrict__ suf_cnt,
                                                                 SuffixKey *__restrict__ suf_key,
                                                                 SuffixPayload *__restrict__ suf_pay) {
    int idx = (int)blockIdx.x;
    if (idx >= total_states) return;

    int mid_st = idx % N_STATES_DP;
    int tmp = idx / N_STATES_DP;
    int phi = tmp % phi_bins;
    tmp /= phi_bins;
    int sk = tmp % 3;
    int di = tmp / 3;

    int j = (sk + 1) * 7;
    int L_split = d_bis_split_l[sk];
    int p0 = j & 1;
    int sig = (j & 1) ? -1 : 1;
    int rmax = d_params.rds_max;
    int mid_cls = mid_st / N_RDS;
    int r_idx = mid_st - mid_cls * N_RDS;
    int rds0 = r_min_layer(L_split, p0, rmax) + 2 * r_idx;
    const int t = threadIdx.x;
    if (abs(rds0) > rmax) {
        if (t == 0) suf_cnt[idx] = 0;
        return;
    }

    __shared__ DirectSmem sm;
    if (t < 16) sm.codes[t] = d_codes[t];
    if (t < 12) sm.dcw[t] = d_dcw[t];
    if (t < N_CLS_DP + 1) sm.gedge_off[t] = d_gedge_off[t];
    if (t < N_GROUPS * 2) sm.grp_mask[t >> 1][t & 1] = d_grp_mask[t >> 1][t & 1];
    if (t < 26) sm.compact_to_raw[t] = d_compact_to_raw[t];
    if (t < 26) sm.w_code[t / 13][t % 13] = d_w_code[t / 13][t % 13];
    if (t < MAX_GROUP_EDGES) sm.gedges[t] = d_gedges[t];
    if (t < 23) {
        sm.wfit[t] = d_wfit_free23[t];
        sm.dmask[t] = d_dmask_free23[t];
    }
    const float two_pi = 6.283185307179586476925286766559f;
    float dq = d_suf_dqs[di];
    float pb = (float)phi / (float)phi_bins;
    if (t < BLOCK_CBS) {
        sm.c[t] = cosf(two_pi * (pb + dq * (float)t));
    }
    __syncthreads();

    run_pull_dp_pass(sm, 0, nullptr, nullptr, 0, j, 46, 23, 0, sig, rmax, false, 0, 0, false, 0, false, 0,
                     L_split, 23, mid_st, p0, true);
    if (sm.best_ord == 0u) {
        if (t == 0) suf_cnt[idx] = 0;
        return;
    }

    float best_sc = unorder_f32(sm.best_ord);
    float thr = best_sc - (d_params.beam + d_params.penalty + 4.0f);
    for (int s = t; s < END_HASH_SLOTS; s += blockDim.x) {
        uint32_t k = sm.end_key[s];
        uint64_t v = sm.end_val[s];
        if (k != EMPTY_KEY && v != 0ULL) {
            float sc = unorder_f32((uint32_t)(v >> 32));
            if (sc >= thr) {
                uint32_t ci = atomicAdd(&sm.n_cands, 1u);
                if (ci < MAX_DIRECT_CANDS) {
                    sm.cands[ci].st = k;
                    sm.cands[ci].score = sc;
                    sm.cands[ci].bits_from_fail = (uint64_t)(uint32_t)v;
                }
            }
        }
    }
    __syncthreads();

    if (t == 0) {
        uint32_t nc = sm.n_cands;
        if (nc > MAX_DIRECT_CANDS) nc = MAX_DIRECT_CANDS;
        uint32_t nk = (nc < (uint32_t)K_SUF) ? nc : (uint32_t)K_SUF;
        // Order by (score desc, end state asc): sm.cands is filled with atomicAdd, so its index
        // order is racy, and the suffix slot index `ki` is later packed into the tie-breaker of
        // the mid-prefix merge -- a tie here would make the output depend on the race.
        for (uint32_t r = 0; r < nk; r++) {
            uint32_t bp = r;
            float bv = sm.cands[r].score;
            uint32_t bs = sm.cands[r].st;
            for (uint32_t p = r + 1; p < nc; p++) {
                float vv = sm.cands[p].score;
                uint32_t sv = sm.cands[p].st;
                if (vv > bv || (vv == bv && sv < bs)) {
                    bv = vv;
                    bs = sv;
                    bp = p;
                }
            }
            if (bp != r) {
                DirectCand tmp_c = sm.cands[r];
                sm.cands[r] = sm.cands[bp];
                sm.cands[bp] = tmp_c;
            }
        }
        sm.n_pass = nk;
    }
    __syncthreads();

    uint32_t nk = sm.n_pass;
    if (t < (int)nk) {
        uint32_t packed_src = (uint32_t)sm.cands[t].bits_from_fail;
        int src_li = (int)(packed_src >> 16);
        int src_st = (int)((packed_src >> 4) & 0xFFFu);
        int di_dcw = (int)(packed_src & 0xFu);

        uint8_t w_seq[20];
        uint16_t st_seq[20];
        int nw = 0;
        w_seq[nw] = (uint8_t)(16 + di_dcw);
        st_seq[nw] = (uint16_t)src_st;
        nw++;
        int li = src_li;
        int st = src_st;
        while (li > L_split) {
            uint16_t bp = sm.bp[li - 1][st];
            int from_st = (int)(bp >> 6);
            int wi = (int)((bp >> 2) & 0xFu);
            int dlayer = (int)(bp & 3u) + 1;
            li -= dlayer;
            st = from_st;
            w_seq[nw] = (uint8_t)wi;
            st_seq[nw] = (uint16_t)st;
            nw++;
        }

        uint8_t rc0 = sm.compact_to_raw[mid_cls];
        int level = (((rc0 >> 1) & 1) == 0) ? 1 : -1;
        int rds = rds0;
        int8_t track_suf[52];
        int tp = 0;
        int8_t alt[12];
        int alt_len = 0;
        uint64_t bits_suf = 0ULL;
        for (int k = nw - 1; k >= 0; k--) {
            int cur_s = (int)st_seq[k];
            int prev = sm.compact_to_raw[cur_s / N_RDS] & 1;
            uint8_t w = w_seq[k];
            uint8_t wb;
            int wn, ca, cb = -1;
            if (w >= 16) {
                DcwDef dd = sm.dcw[w - 16];
                wb = dd.bits;
                wn = dd.n;
                ca = (dd.a == 2) ? (2 + prev) : (int)dd.a;
                cb = (dd.b == 2) ? (2 + prev) : (int)dd.b;
            } else {
                WordDef wd = d_words[w];
                wb = wd.bits;
                wn = wd.n;
                ca = (int)sm.w_code[prev][w];
            }
            bits_suf = (bits_suf << wn) | (uint64_t)wb;
            if (cb >= 0) {
                CodeDef kb = sm.codes[cb];
                int lv2 = level;
                int r2 = rds;
                for (int q = 0; q < (int)kb.len; q++) {
                    if (kb.c[q]) lv2 = -lv2;
                    r2 += lv2;
                    alt[q] = (int8_t)r2;
                }
                alt_len = kb.len;
            }
            CodeDef ka = sm.codes[ca];
            for (int q = 0; q < (int)ka.len; q++) {
                if (ka.c[q]) level = -level;
                rds += level;
                track_suf[tp++] = (int8_t)rds;
            }
        }

        int dc_bit = (int)(bits_suf & 1ULL);
        SuffixKey key_out = {sm.cands[t].st, sm.cands[t].score};
        SuffixPayload pay_out = {};
        pay_out.bits_suf = bits_suf;
        for (int ph = 0; ph < 2; ph++) {
            int mn = 1000000, mx = -1000000;
            int s1 = 0, sq = 0;
            int sw = (ph != dc_bit) ? (tp - alt_len) : tp;
            int e_end = 0, e_pre = 0;
            for (int q = 0; q < tp; q++) {
                int x = (q < sw) ? (int)track_suf[q] : (int)alt[q - sw];
                if (x < mn) mn = x;
                if (x > mx) mx = x;
                s1 += x;
                sq += x * x;
                if (q == tp - 1) e_end = x;
                if (q == tp - 4) e_pre = x;
            }
            pay_out.mn[ph] = (int8_t)mn;
            pay_out.mx[ph] = (int8_t)mx;
            pay_out.e_end[ph] = (int8_t)e_end;
            pay_out.e_pre[ph] = (int8_t)e_pre;
            pay_out.s1[ph] = (int16_t)s1;
            pay_out.sq[ph] = (uint16_t)sq;
        }
        suf_key[(size_t)idx * K_SUF + t] = key_out;
        suf_pay[(size_t)idx * K_SUF + t] = pay_out;
    }
    if (t == 0) suf_cnt[idx] = (uint8_t)nk;
}

__global__ void __launch_bounds__(128, 3) direct_bis_kernel(
    int n_clusters, int b_end, const DirectItem *__restrict__ direct_queue, const uint32_t *__restrict__ direct_cnt,
    const uint8_t *__restrict__ bis_all, const float *__restrict__ phase_b_all,
    const float *__restrict__ dphase_all, const int32_t *__restrict__ dbin_all,
    const uint16_t *__restrict__ phi_all, int use_bis_suffix, const uint8_t *__restrict__ suf_cnt,
    const SuffixKey *__restrict__ suf_key, const SuffixPayload *__restrict__ suf_pay, uint32_t *__restrict__ cur_st,
    float *__restrict__ cur_sc, uint32_t *__restrict__ cur_len, double *__restrict__ score_off,
    uint64_t *__restrict__ arena, uint32_t *__restrict__ st429_cands, unsigned long long *__restrict__ prof_clk) {
    uint32_t qidx = blockIdx.x;
    if (qidx >= *direct_cnt) return;

    DirectItem item = direct_queue[qidx];
    int c = (int)item.c;
    int b_start = (int)item.b;
    const int t = threadIdx.x;

    __shared__ DirectSmem sm;
    const int keep = d_params.keep;
    const float beam = d_params.beam;
    const float penalty = d_params.penalty;
    const int rmax = d_params.rds_max;
    const float two_pi = 6.283185307179586476925286766559f;

    uint32_t clen = cur_len[c];
    if (t < (int)clen) {
        sm.cur_st[t] = cur_st[c * MAX_KEEP + t];
        sm.cur_sc[t] = cur_sc[c * MAX_KEEP + t];
    }
    if (t < 16) sm.codes[t] = d_codes[t];
    if (t < 12) sm.dcw[t] = d_dcw[t];
    if (t < N_CLS_DP + 1) sm.gedge_off[t] = d_gedge_off[t];
    if (t < N_GROUPS * 2) sm.grp_mask[t >> 1][t & 1] = d_grp_mask[t >> 1][t & 1];
    if (t < 26) sm.compact_to_raw[t] = d_compact_to_raw[t];
    if (t < 26) sm.w_code[t / 13][t % 13] = d_w_code[t / 13][t % 13];
    if (t < MAX_GROUP_EDGES) sm.gedges[t] = d_gedges[t];
    __syncthreads();

    for (int b = b_start; b < b_end; b++) {
        if (clen == 0) break;
        // Normalize input scores
        if (t == 0) {
            float m = -1e30f;
            for (int i = 0; i < (int)clen; i++) m = fmaxf(m, sm.cur_sc[i]);
            for (int i = 0; i < (int)clen; i++) sm.cur_sc[i] -= m;
            score_off[c] += (double)m;
        }

        int f, j, b0, nbits, kind;
        block_info(b, f, j, b0, nbits, kind);
        int nl = nbits >> 1;
        int sync_len = (j == 0) ? SYNC_CBS : 0;
        int sig = (j & 1) ? -1 : 1;

        // Build c[0..69], sync (if j==0), fixed[0..nbits]
        float pb = phase_b_all[(size_t)c * B_END + b];
        float dp = dphase_all[(size_t)c * B_END + b];
        if (t < BLOCK_CBS) {
            sm.c[t] = cosf(two_pi * (pb + dp * (float)t));
        }
        if (j == 0 && t < SYNC_CBS) {
            if (t == 0) sm.sync[0] = 0;
            else if (t < 24) sm.sync[t] = d_sync_tail[t - 1];
            else sm.sync[t] = d_sync_id[d_sync_order[f % FRAMES_PER_AU]][t - 24];
        }
        if (t < nbits) {
            uint8_t fv = 2;
            if (j == 7 || j == 14 || j == 21) {
                uint8_t bis_byte = bis_all[(size_t)(c * DESIGN_FRAMES + f) * 3 + (j / 7 - 1)];
                int off = (j == 7) ? 9 : ((j == 14) ? 6 : 3);
                if (t >= off && t < off + 8) {
                    fv = (uint8_t)((bis_byte >> (7 - (t - off))) & 1u);
                }
            }
            sm.fixed[t] = fv;
        }
        __syncthreads();

        // Build wfit & dmask
        if (t < nl) {
            if (j != 7 && j != 14 && j != 21) {
                sm.wfit[t] = (j == 0) ? d_wfit_free13[t] : d_wfit_free23[t];
                sm.dmask[t] = (j == 0) ? d_dmask_free13[t] : d_dmask_free23[t];
            } else {
                int i0 = t * 2;
                int room = nbits - 2 - i0;
                uint16_t wf = 0, dm = 0;
                for (int wi = 0; wi < 13; wi++) {
                    WordDef wd = d_words[wi];
                    if (wd.n <= room) {
                        bool ok = true;
                        for (int q = 0; q < (int)wd.n; q++) {
                            uint8_t fv = sm.fixed[i0 + q];
                            if (fv != 2 && fv != ((wd.bits >> (wd.n - 1 - q)) & 1u)) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) wf |= (uint16_t)(1u << wi);
                    }
                }
                for (int di = 0; di < 12; di++) {
                    DcwDef dd = d_dcw[di];
                    if (dd.n == room + 2) {
                        bool ok = true;
                        for (int q = 0; q < (int)dd.n - 1; q++) {
                            uint8_t fv = sm.fixed[i0 + q];
                            if (fv != 2 && fv != ((dd.bits >> (dd.n - 1 - q)) & 1u)) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) dm |= (uint16_t)(1u << di);
                    }
                }
                sm.wfit[t] = wf;
                sm.dmask[t] = dm;
            }
        }
        __syncthreads();

        long long clk0 = prof_clk ? clock64() : 0;
        bool used_suf = false;
        int suf_sk = -1, suf_di = -1, suf_L = 0, suf_base = 0;
        uint16_t suf_phi = 0;
        if (use_bis_suffix != 0 && (j == 7 || j == 14 || j == 21) && d_suf_n_dbins > 0) {
            int32_t db = dbin_all[(size_t)c * B_END + b];
            for (int i = 0; i < d_suf_n_dbins; i++) {
                if (d_suf_dbins[i] == db) {
                    suf_di = i;
                    break;
                }
            }
            if (suf_di >= 0) {
                suf_sk = j / 7 - 1;
                suf_L = d_bis_split_l[suf_sk];
                suf_phi = phi_all[(size_t)c * B_END + b];
                suf_base = ((suf_di * 3 + suf_sk) * d_params.phi_bins + (int)suf_phi) * N_STATES_DP;
                run_pull_dp_pass(sm, (int)clen, sm.cur_st, sm.cur_sc, f, j, nbits, nl, sync_len, sig, rmax, false, 0,
                                 0, false, 0, false, 0, 0, suf_L + 1, -1, -1, false);
                if (sm.p0 < 0) {
                    clen = 0;
                    break;
                }
                if (sm.p0 == (j & 1)) {
                    if (t == 0) {
                        sm.best_ord = 0;
                        sm.n_cands = 0;
                    }
                    __syncthreads();
                    for (int st = t; st < N_STATES_DP; st += blockDim.x) {
                        float sc = sm.ring[suf_L & 3][st];
                        if (sc > -1e29f) atomicMax(&sm.best_ord, order_f32(sc));
                    }
                    __syncthreads();
                    if (sm.best_ord != 0u) {
                        float mid_thr = unorder_f32(sm.best_ord) - fmaxf(beam + 6.0f, 12.0f);
                        for (int st = t; st < N_STATES_DP; st += blockDim.x) {
                            float sc = sm.ring[suf_L & 3][st];
                            if (sc >= mid_thr) {
                                uint32_t ci = atomicAdd(&sm.n_cands, 1u);
                                if (ci < MAX_DIRECT_CANDS) sm.pass_idx[ci] = (uint16_t)st;
                            }
                        }
                        __syncthreads();
                        if (t == 0) {
                            uint32_t nm = sm.n_cands;
                            if (nm > MAX_DIRECT_CANDS) nm = MAX_DIRECT_CANDS;
                            // Order by (score desc, mid state asc) before truncating to
                            // MAX_MID_PREF: pass_idx was filled with atomicAdd, so its index
                            // order is racy and must not pick between equal-scoring mids.
                            int slot_l = suf_L & 3;
                            for (uint32_t r = 0; r < nm; r++) {
                                uint32_t bp_i = r;
                                float bv = sm.ring[slot_l][sm.pass_idx[r]];
                                uint16_t bs = sm.pass_idx[r];
                                for (uint32_t p = r + 1; p < nm; p++) {
                                    float v = sm.ring[slot_l][sm.pass_idx[p]];
                                    uint16_t sv = sm.pass_idx[p];
                                    if (v > bv || (v == bv && sv < bs)) {
                                        bv = v;
                                        bs = sv;
                                        bp_i = p;
                                    }
                                }
                                uint16_t tmp_i = sm.pass_idx[r];
                                sm.pass_idx[r] = sm.pass_idx[bp_i];
                                sm.pass_idx[bp_i] = tmp_i;
                            }
                            if (nm > (uint32_t)MAX_MID_PREF) nm = (uint32_t)MAX_MID_PREF;
                            sm.n_pass = nm;
                        }
                        __syncthreads();
                        uint32_t n_mid = sm.n_pass;
                        for (int mi = t; mi < (int)n_mid; mi += blockDim.x) {
                            uint32_t mid_st = (uint32_t)sm.pass_idx[mi];
                            uint8_t w_seq[12];
                            uint16_t st_seq[12];
                            int nw = 0;
                            int li = suf_L;
                            int st = (int)mid_st;
                            while (li > 0) {
                                uint16_t bp = sm.bp[li - 1][st];
                                int from_st = (int)(bp >> 6);
                                int wi = (int)((bp >> 2) & 0xFu);
                                int dlayer = (int)(bp & 3u) + 1;
                                li -= dlayer;
                                st = from_st;
                                w_seq[nw] = (uint8_t)wi;
                                st_seq[nw] = (uint16_t)st;
                                nw++;
                            }
                            uint8_t sidx = sm.start0[st];
                            int prev0, lv0, a0, fl0, rds0, dummy_m2;
                            unpack_bstate(sm.cur_st[sidx], prev0, lv0, a0, fl0, rds0, dummy_m2);
                            int level = (lv0 == 0) ? 1 : -1;
                            int rds = rds0;
                            int mn = 1000000, mx = -1000000, s1 = 0, sq = 0;
                            uint32_t bits_pre = 0u;
                            for (int k = nw - 1; k >= 0; k--) {
                                int cur_s = (int)st_seq[k];
                                int prev = sm.compact_to_raw[cur_s / N_RDS] & 1;
                                WordDef wd = d_words[w_seq[k]];
                                bits_pre = (bits_pre << wd.n) | (uint32_t)wd.bits;
                                CodeDef ka = sm.codes[sm.w_code[prev][w_seq[k]]];
                                for (int q = 0; q < (int)ka.len; q++) {
                                    if (ka.c[q]) level = -level;
                                    rds += level;
                                    if (rds < mn) mn = rds;
                                    if (rds > mx) mx = rds;
                                    s1 += rds;
                                    sq += rds * rds;
                                }
                            }
                            MidPrefix mp = {};
                            mp.mid_st = mid_st;
                            mp.score = sm.ring[suf_L & 3][mid_st];
                            mp.bits_pre = bits_pre;
                            mp.mn = (int8_t)mn;
                            mp.mx = (int8_t)mx;
                            mp.s1 = (int16_t)s1;
                            mp.sq = (uint16_t)sq;
                            mp.sidx = sidx;
                            sm.mids[mi] = mp;
                        }
                        for (int i = t; i < END_HASH_SLOTS; i += blockDim.x) {
                            sm.end_key[i] = EMPTY_KEY;
                            sm.end_val[i] = 0ULL;
                        }
                        if (t == 0) {
                            sm.n_cands = 0;
                            sm.best_ord = 0;
                        }
                        __syncthreads();

                        int total_pairs = (int)n_mid * K_SUF;
                        for (int p = t; p < total_pairs; p += blockDim.x) {
                            int mi = p / K_SUF;
                            int ki = p - mi * K_SUF;
                            int sidx_e = suf_base + (int)sm.mids[mi].mid_st;
                            if (ki >= (int)suf_cnt[sidx_e]) continue;
                            SuffixKey sk_s = suf_key[(size_t)sidx_e * K_SUF + ki];
                            float tot_sc = sm.mids[mi].score + sk_s.score;
                            uint32_t ord = order_f32(tot_sc);
                            uint32_t packed = ((uint32_t)mi << 8) | (uint32_t)ki;
                            uint64_t val = ((uint64_t)ord << 32) | (uint64_t)packed;
                            uint32_t slot = hash_st(sk_s.end_st) & (END_HASH_SLOTS - 1);
                            for (int pr = 0; pr < END_HASH_SLOTS; pr++) {
                                uint32_t prev_k = atomicCAS(&sm.end_key[slot], EMPTY_KEY, sk_s.end_st);
                                if (prev_k == EMPTY_KEY || prev_k == sk_s.end_st) break;
                                slot = (slot + 1u) & (END_HASH_SLOTS - 1);
                            }
                            atomicMax((unsigned long long *)&sm.end_val[slot], (unsigned long long)val);
                            atomicMax(&sm.best_ord, ord);
                        }
                        __syncthreads();
                        if (sm.best_ord != 0u) used_suf = true;
                    }
                }
            }
        }
        if (!used_suf) {
            run_pull_dp_pass(sm, (int)clen, sm.cur_st, sm.cur_sc, f, j, nbits, nl, sync_len, sig, rmax, false, 0,
                             0, false, 0, false, 0);
        }
        long long clk1 = prof_clk ? clock64() : 0;

        if (sm.p0 < 0 || sm.best_ord == 0u) {
            clen = 0;
            break;
        }

        // Compact end_key hash table into sm.cands
        float best_sc = unorder_f32(sm.best_ord);
        float dend_thresh = best_sc - beam - penalty;
        for (int s = t; s < END_HASH_SLOTS; s += blockDim.x) {
            uint32_t k = sm.end_key[s];
            uint64_t v = sm.end_val[s];
            if (k != EMPTY_KEY && v != 0ULL) {
                float sc = unorder_f32((uint32_t)(v >> 32));
                if (sc >= dend_thresh) {
                    uint32_t ci = atomicAdd(&sm.n_cands, 1u);
                    if (ci < MAX_DIRECT_CANDS) {
                        sm.cands[ci].st = k;
                        sm.cands[ci].score = sc;
                        sm.cands[ci].bits_from_fail = (uint64_t)(uint32_t)v; // temp store packed_src or (mi, ki)
                    }
                }
            }
        }
        if (t == 0) {
            sm.n_repairs = 0;
            sm.rep_best_ord = 0;
        }
        __syncthreads();
        long long clk2 = prof_clk ? clock64() : 0;

        uint32_t nc = sm.n_cands;
        if (nc > MAX_DIRECT_CANDS) nc = MAX_DIRECT_CANDS;

        // Parallel traceback + fail_mask
        for (int ci = t; ci < (int)nc; ci += blockDim.x) {
            uint8_t sidx = 0, fail = 0;
            uint64_t bits = 0;
            if (used_suf) {
                uint32_t packed = (uint32_t)sm.cands[ci].bits_from_fail;
                int mi = (int)(packed >> 8);
                int ki = (int)(packed & 0xFFu);
                MidPrefix mp = sm.mids[mi];
                SuffixPayload suf = suf_pay[(size_t)(suf_base + (int)mp.mid_st) * K_SUF + ki];
                int suf_nbits = 46 - 2 * suf_L;
                bits = ((uint64_t)mp.bits_pre << suf_nbits) | suf.bits_suf;
                sidx = mp.sidx;
                int d0, d1, d2, d3, d4, m2_in;
                unpack_bstate(sm.cur_st[sidx], d0, d1, d2, d3, d4, m2_in);
                if (m2_in != -32768) {
                    for (int ph = 0; ph < 2; ph++) {
                        int mn = min((int)mp.mn, (int)suf.mn[ph]);
                        int mx = max((int)mp.mx, (int)suf.mx[ph]);
                        int s1 = (int)mp.s1 + (int)suf.s1[ph];
                        int sq_a = (int)mp.sq + (int)suf.sq[ph];
                        int pk_a = max(abs(mn), abs(mx));
                        int pk_b = max(abs(m2_in - mn), abs(m2_in - mx));
                        long long sq_b = (long long)sq_a - 2LL * m2_in * s1 + (long long)BLOCK_CBS * m2_in * m2_in;
                        if (abs((int)suf.e_end[ph]) >= abs(m2_in - (int)suf.e_end[ph])) fail |= (uint8_t)(1u << (4 * ph));
                        if (abs((int)suf.e_pre[ph]) >= abs(m2_in - (int)suf.e_pre[ph])) fail |= (uint8_t)(1u << (1 + 4 * ph));
                        if (pk_a >= pk_b) fail |= (uint8_t)(1u << (2 + 4 * ph));
                        if ((long long)sq_a >= sq_b) fail |= (uint8_t)(1u << (3 + 4 * ph));
                    }
                }
            } else {
                uint32_t packed_src = (uint32_t)sm.cands[ci].bits_from_fail;
                trace_path_and_fail(sm, packed_src, sm.p0, rmax, sync_len, sm.cur_st, true, sidx, bits, fail);
            }
            sm.cands[ci].bits_from_fail =
                (bits & ((1ULL << 46) - 1ULL)) | ((uint64_t)sidx << 46) | ((uint64_t)fail << 54);
            if (fail == 0) {
                atomicMax(&sm.rep_best_ord, order_f32(sm.cands[ci].score));
            }
        }
        __syncthreads();

        float clean_thr = (sm.rep_best_ord != 0u) ? (unorder_f32(sm.rep_best_ord) - beam) : -1e30f;
        for (int ci = t; ci < (int)nc; ci += blockDim.x) {
            uint8_t fail = (uint8_t)((sm.cands[ci].bits_from_fail >> 54) & 0xFFULL);
            if (fail != 0) {
                if (d_params.repair != 0 && sm.cands[ci].score >= clean_thr) {
                    uint32_t ri = atomicAdd(&sm.n_repairs, 1u);
                    if (ri < MAX_DIRECT_CANDS) sm.repair_idx[ri] = (uint16_t)ci;
                } else {
                    sm.cands[ci].score -= penalty;
                }
            }
        }
        __syncthreads();
        long long clk3 = prof_clk ? clock64() : 0;

        // Inline repair (only runs for the ~7.6% of blocks with >= 1 non-robust candidate)
        uint32_t nrep = sm.n_repairs;
        if (nrep > MAX_DIRECT_CANDS) nrep = MAX_DIRECT_CANDS;
        for (uint32_t ri = 0; ri < nrep; ri++) {
            uint16_t ci = sm.repair_idx[ri];
            uint8_t sidx = (uint8_t)((sm.cands[ci].bits_from_fail >> 46) & 0xFFULL);
            uint32_t st0 = sm.cur_st[sidx];
            float sc0 = sm.cur_sc[sidx];
            uint32_t est = sm.cands[ci].st;
            int prev0, lv0, a0, fl0, rds0, m2;
            unpack_bstate(st0, prev0, lv0, a0, fl0, rds0, m2);
            if (m2 == -32768) continue;
            int side = (m2 > 0) ? 1 : -1;
            int base_bound = abs(m2) / 2;
            bool fixed_ok = false;
            for (int extra = 1; extra >= 0; extra--) {
                run_pull_dp_pass(sm, 1, &st0, &sc0, f, j, nbits, nl, sync_len, sig, rmax, true, side,
                                 base_bound + extra, true, m2, true, est);
                if (sm.p0 >= 0 && sm.rep_best_ord != 0u) {
                    if (t == 0) {
                        uint8_t dummy_sidx = 0, rfail = 0;
                        uint64_t rbits = 0;
                        trace_path_and_fail(sm, (uint32_t)sm.rep_best_val, sm.p0, rmax, sync_len, &st0, true,
                                            dummy_sidx, rbits, rfail);
                        if (rfail == 0) {
                            sm.cands[ci].score = unorder_f32(sm.rep_best_ord);
                            sm.cands[ci].bits_from_fail = (rbits & ((1ULL << 46) - 1ULL)) | ((uint64_t)sidx << 46);
                            sm.n_pass = 1; // flag fixed_ok in shared mem
                        } else {
                            sm.n_pass = 0;
                        }
                    }
                    __syncthreads();
                    if (sm.n_pass == 1) {
                        fixed_ok = true;
                        break;
                    }
                }
            }
            if (!fixed_ok && t == 0) {
                sm.cands[ci].score -= penalty;
            }
            __syncthreads();
        }

        // Prune & keep top `keep`, emitted in a canonical (score desc, end state asc) order:
        // sm.cands is filled with atomicAdd, so its index order is racy and must not decide
        // which of two equal-scoring candidates survives or where it lands.
        if (t == 0) {
            float b_post = -1e30f;
            for (int ci = 0; ci < (int)nc; ci++) b_post = fmaxf(b_post, sm.cands[ci].score);
            float thr = b_post - beam;
            uint32_t np = 0;
            for (int ci = 0; ci < (int)nc; ci++) {
                if (sm.cands[ci].score >= thr) {
                    sm.pass_idx[np++] = (uint16_t)ci;
                }
            }
            uint32_t n_out = (np <= (uint32_t)keep) ? np : (uint32_t)keep;
            for (uint32_t r = 0; r < n_out; r++) {
                uint32_t best_p = r;
                float best_v = sm.cands[sm.pass_idx[r]].score;
                uint32_t best_st = sm.cands[sm.pass_idx[r]].st;
                for (uint32_t p = r + 1; p < np; p++) {
                    float v = sm.cands[sm.pass_idx[p]].score;
                    uint32_t stv = sm.cands[sm.pass_idx[p]].st;
                    if (v > best_v || (v == best_v && stv < best_st)) {
                        best_v = v;
                        best_st = stv;
                        best_p = p;
                    }
                }
                uint16_t tmp = sm.pass_idx[r];
                sm.pass_idx[r] = sm.pass_idx[best_p];
                sm.pass_idx[best_p] = tmp;
            }
            sm.n_pass = n_out;
            size_t bi = (size_t)(b - B_FIRST);
            size_t a_base = (bi * (size_t)n_clusters + (size_t)c) * MAX_KEEP;
            for (uint32_t r = 0; r < n_out; r++) {
                DirectCand dc = sm.cands[sm.pass_idx[r]];
                sm.cur_st[r] = dc.st;
                sm.cur_sc[r] = dc.score;
                arena[a_base + r] = dc.bits_from_fail;
                if (b == 429 * DC_PER_FRAME + (DC_PER_FRAME - 1)) {
                    st429_cands[c * MAX_KEEP + r] = dc.st;
                }
            }
        }
        if (t == 0 && prof_clk) {
            long long clk4 = clock64();
            atomicAdd(&prof_clk[0], (unsigned long long)(clk1 - clk0));
            atomicAdd(&prof_clk[1], (unsigned long long)(clk2 - clk1));
            atomicAdd(&prof_clk[2], (unsigned long long)(clk3 - clk2));
            atomicAdd(&prof_clk[3], (unsigned long long)(clk4 - clk3));
            atomicAdd(&prof_clk[4], 1ULL);
            atomicAdd(&prof_clk[5], (unsigned long long)nrep);
        }
        __syncthreads();
        clen = sm.n_pass;
    }

    if (t < (int)clen) {
        cur_st[c * MAX_KEEP + t] = sm.cur_st[t];
        cur_sc[c * MAX_KEEP + t] = sm.cur_sc[t];
    }
    if (t == 0) cur_len[c] = clen;
}

// ---- Traceback & LDC packing kernel: 1 thread per cluster ----
__global__ void traceback_pack_kernel(int n_clusters, const uint32_t *__restrict__ cur_len,
                                      const float *__restrict__ cur_sc, const double *__restrict__ score_off,
                                      const uint64_t *__restrict__ arena, const uint32_t *__restrict__ st429_cands,
                                      uint8_t *__restrict__ ldc_out, uint32_t *__restrict__ st429_out,
                                      uint32_t *__restrict__ dc430_out, uint32_t *__restrict__ nonrobust_out,
                                      double *__restrict__ score_out, uint32_t *__restrict__ infeasible_cnt) {
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= n_clusters) return;

    uint32_t clen = cur_len[c];
    if (clen == 0) {
        atomicAdd(infeasible_cnt, 1u);
        return;
    }
    int best_i = 0;
    float best_sc = cur_sc[c * MAX_KEEP];
    for (int i = 1; i < (int)clen; i++) {
        float sc = cur_sc[c * MAX_KEEP + i];
        if (sc > best_sc) {
            best_sc = sc;
            best_i = i;
        }
    }
    score_out[c] = score_off[c] + (double)best_sc;

    uint32_t idx = (uint32_t)best_i;
    uint32_t nonrobust = 0;
    uint32_t dc430 = 0;
    uint8_t *ldc = ldc_out + (size_t)c * DESIGN_FRAMES * LDC_COLS;

    uint8_t frame_bits[FRAME_IN_BITS];
    for (int f = DESIGN_FRAMES - 1; f >= 0; f--) {
        int j_min = (f == 0) ? BRIDGE_BLOCKS : 0;
        if (f == 0) {
            for (int k = 0; k < 26 + 46 * (BRIDGE_BLOCKS - 1); k++) frame_bits[k] = 0;
        }
        for (int j = DC_PER_FRAME - 1; j >= j_min; j--) {
            int b = f * DC_PER_FRAME + j;
            if (b == 429 * DC_PER_FRAME + (DC_PER_FRAME - 1)) {
                st429_out[c] = st429_cands[c * MAX_KEEP + idx];
            }
            size_t bi = (size_t)(b - B_FIRST);
            uint64_t node = arena[(bi * (size_t)n_clusters + (size_t)c) * MAX_KEEP + idx];
            uint64_t bits = node & ((1ULL << 46) - 1ULL);
            uint32_t from = (uint32_t)((node >> 46) & 0xFFULL);
            uint8_t fail = (uint8_t)((node >> 54) & 0xFFULL);
            if (fail != 0) nonrobust++;

            int b0 = (j == 0) ? 0 : (26 + 46 * (j - 1));
            int nb = (j == 0) ? 26 : 46;
            for (int k = 0; k < nb; k++) {
                frame_bits[b0 + k] = (uint8_t)((bits >> (nb - 1 - k)) & 1ULL);
            }
            if (f == DESIGN_FRAMES - 1 && j < DC_PER_FRAME - 1) {
                dc430 |= ((uint32_t)(bits & 1ULL) << j);
            }
            idx = from;
        }
        // Pack 1240 data bits -> 155 frame bytes -> 152 LDC columns
        uint8_t *row_ldc = ldc + (size_t)f * LDC_COLS;
        for (int v = 0; v < LDC_COLS; v++) {
            int bp = v + v / 38;
            int d0 = bp * 8;
            uint8_t byte_val = 0;
            for (int k = 0; k < 8; k++) {
                byte_val |= (uint8_t)(frame_bits[d_stream_of_data[d0 + k]] << (7 - k));
            }
            row_ldc[v] = byte_val;
        }
    }
    dc430_out[c] = dc430;
    nonrobust_out[c] = nonrobust;
}

// ---- Host state & buffers ----
static MemoSlot *d_memo_slots = nullptr;
static MemoTrans *d_memo_trans = nullptr;
static uint32_t g_memo_mask = 0;

static uint8_t *d_bis = nullptr;
static float *d_phb = nullptr, *d_dp = nullptr;
static int32_t *d_dbin = nullptr;
static uint16_t *d_phi = nullptr;
static uint32_t *d_cur_st = nullptr, *d_cur_len = nullptr;
static float *d_cur_sc = nullptr;
static double *d_score_off = nullptr, *d_score_out = nullptr;
static uint64_t *d_arena = nullptr;
static uint32_t *d_st429_cands = nullptr, *d_st429_out = nullptr, *d_dc430_out = nullptr, *d_nonrobust_out = nullptr;
static uint8_t *d_ldc_out = nullptr;
static DirectItem *d_direct_queue = nullptr;
static uint32_t *d_direct_cnt = nullptr, *d_miss_cnt = nullptr, *d_infeasible_cnt = nullptr;
static uint8_t *d_suf_cnt = nullptr;
static SuffixKey *d_suf_key = nullptr;
static SuffixPayload *d_suf_pay = nullptr;
static int g_cap = 0;
static int g_phi_bins = 128;
static cudaStream_t g_stream = nullptr;

static void build_tables_and_upload(const SolverParams &sp) {
    CodeDef h_codes[16];
    for (int ci = 0; ci < 16; ci++) {
        CodeDef cd = {};
        cd.len = H_CODE_LEN[ci];
        int end = 0, pre = 0, lo = 0, hi = 0, lv = 1;
        for (int k = 0; k < cd.len; k++) {
            uint8_t b = H_CODE_BITS[ci][k];
            cd.c[k] = b;
            if (b) lv = -lv;
            end += lv;
            if (end < lo) lo = end;
            if (end > hi) hi = end;
            if (k + 4 == cd.len) pre = end;
        }
        cd.end = (int8_t)end;
        cd.pre = (int8_t)pre;
        cd.lo = (int8_t)lo;
        cd.hi = (int8_t)hi;
        cd.flip = (lv < 0) ? 1 : 0;
        cd.last = cd.c[cd.len - 1];
        cd.s010 = (cd.c[0] == 0 && cd.c[1] == 1) ? 1 : 0;
        h_codes[ci] = cd;
    }

    uint8_t h_w_code[2][13];
    for (int prev = 0; prev < 2; prev++) {
        for (int wi = 0; wi < 13; wi++) {
            h_w_code[prev][wi] = (H_WORDS[wi].code == 2) ? (uint8_t)(2 + prev) : H_WORDS[wi].code;
        }
    }

    // Build compact class mapping (0..17 DP, 18..25 layer-0 fl=2)
    int8_t raw_to_c[128];
    uint8_t c_to_raw[26];
    memset(raw_to_c, -1, sizeof(raw_to_c));
    int idx = 0;
    auto add_cls = [&](int prev, int lv, int a, int need, int fl) {
        int raw = prev | (lv << 1) | (a << 2) | (need << 4) | (fl << 5);
        raw_to_c[raw] = (int8_t)idx;
        c_to_raw[idx] = (uint8_t)raw;
        idx++;
    };
    for (int a = 0; a < 4; a++) {
        for (int prev = 0; prev < 2; prev++) {
            if (a == 2 && prev == 1) continue;
            for (int lv = 0; lv < 2; lv++) add_cls(prev, lv, a, 0, 0);
        }
    }
    for (int lv = 0; lv < 2; lv++) add_cls(0, lv, 0, 1, 0);
    for (int lv = 0; lv < 2; lv++) add_cls(0, lv, 0, 0, 1);
    if (idx != N_CLS_DP) { fprintf(stderr, "compact cls count mismatch %d\n", idx); abort(); }
    for (int prev = 0; prev < 2; prev++) for (int lv = 0; lv < 2; lv++) add_cls(prev, lv, 1, 0, 2);
    for (int prev = 0; prev < 2; prev++) for (int lv = 0; lv < 2; lv++) add_cls(prev, lv, 3, 0, 2);
    if (idx != N_CLS_START) { fprintf(stderr, "start cls count mismatch %d\n", idx); abort(); }

    // Build 9 source groups + group-collapsed Pull-DP edges + exact equivalence assertion
    uint32_t grp_mask[N_GROUPS][2] = {};
    for (int src_cls = 0; src_cls < N_CLS_START; src_cls++) {
        uint8_t rc = c_to_raw[src_cls];
        int prev = rc & 1, lv = (rc >> 1) & 1, a = (rc >> 2) & 3, need = (rc >> 4) & 1, fl = (rc >> 5) & 3;
        if (a != 3 && fl != 1) grp_mask[0][lv] |= (1u << src_cls);                  // G_S010
        if (need == 0 && fl != 1) grp_mask[1][lv] |= (1u << src_cls);               // G_NO010
        if (need == 0) grp_mask[2][lv] |= (1u << src_cls);                          // G_ALL_N0
        if (a == 0 || a == 2) grp_mask[3][lv] |= (1u << src_cls);                   // G_W0_A0
        if (a == 1) grp_mask[4][lv] |= (1u << src_cls);                             // G_W0_A2
        if (prev == 0 && a != 2 && need == 0 && fl != 2) grp_mask[5][lv] |= (1u << src_cls); // G_W2_P0_NA2
        if (prev == 1 && a != 2 && need == 0 && fl != 2) grp_mask[6][lv] |= (1u << src_cls); // G_W2_P1_NA2
        if (prev == 0 && a == 2 && need == 0 && fl != 2) grp_mask[7][lv] |= (1u << src_cls); // G_W2_P0_A2
        if (need == 0 && a != 2) grp_mask[8][lv] |= (1u << src_cls);                // G_W12
    }

    auto group_for = [&](int wi, int prev, int a) -> int {
        switch (wi) {
            case 4: case 5: case 6: case 7: case 10: return 0; // G_S010
            case 3: case 8: case 9: case 11: return 1;         // G_NO010
            case 1: return 2;                                  // G_ALL_N0
            case 0: return (a == 1) ? 4 : 3;                   // G_W0_A2 / G_W0_A0
            case 2: return (a == 2) ? 7 : ((prev == 0) ? 5 : 6); // G_W2_*
            case 12: return 8;                                 // G_W12
            default: abort();
        }
    };

    std::vector<GroupEdge> g_by_dst[N_CLS_DP];
    uint64_t expected_tuples[1024];
    int n_expected = 0;
    for (int src_cls = 0; src_cls < N_CLS_START; src_cls++) {
        uint8_t rc = c_to_raw[src_cls];
        int prev = rc & 1, lv = (rc >> 1) & 1, a = (rc >> 2) & 3, need = (rc >> 4) & 1, fl = (rc >> 5) & 3;
        for (int wi = 0; wi < 13; wi++) {
            WordDef w = H_WORDS[wi];
            int ci = (int)h_w_code[prev][wi];
            CodeDef k = h_codes[ci];
            bool ok = (need == 0 || k.s010) && (a != 3 || !k.s010) && (fl != 1 || !w.s00) && (fl != 2 || wi != 2) &&
                      (a != 2 || wi != 12);
            if (!ok) continue;
            int na = (wi == 2) ? ((a == 2) ? 3 : 1) : ((wi == 0) ? ((a == 1 || a == 3) ? 2 : 0) : 0);
            int nlv = lv ^ (int)k.flip;
            int nneed = (wi == 12) ? 1 : 0;
            int nfl = (wi == 6 || wi == 8) ? 1 : 0;
            int dst_raw = (int)k.last | (nlv << 1) | (na << 2) | (nneed << 4) | (nfl << 5);
            int dst_cls = raw_to_c[dst_raw];
            if (dst_cls < 0 || dst_cls >= N_CLS_DP) {
                fprintf(stderr, "closure failed for src_cls=%d wi=%d -> dst_raw=%d\n", src_cls, wi, dst_raw);
                abort();
            }
            int8_t drds = (lv == 0) ? k.end : (int8_t)(-k.end);
            int8_t lo = (lv == 0) ? k.lo : (int8_t)(-k.hi);
            int8_t hi = (lv == 0) ? k.hi : (int8_t)(-k.lo);
            uint64_t sig_tup = ((uint64_t)src_cls << 40) | ((uint64_t)wi << 32) | ((uint64_t)dst_cls << 24) |
                               ((uint64_t)ci << 16) | ((uint64_t)(uint8_t)drds << 8) | ((uint64_t)(uint8_t)lo);
            expected_tuples[n_expected++] = sig_tup;

            int grp = group_for(wi, prev, a);
            GroupEdge ge = {};
            ge.grp = (uint8_t)grp;
            ge.src_lv = (uint8_t)lv;
            ge.wi = (uint8_t)wi;
            ge.dlayer = (uint8_t)(w.n / 2);
            ge.ci = (uint8_t)ci;
            ge.drds = drds;
            ge.lo = lo;
            ge.hi = hi;
            bool dup = false;
            for (const auto &ex : g_by_dst[dst_cls]) {
                if (ex.grp == ge.grp && ex.src_lv == ge.src_lv && ex.wi == ge.wi) {
                    if (ex.ci != ge.ci || ex.drds != ge.drds || ex.lo != ge.lo || ex.hi != ge.hi) {
                        fprintf(stderr, "group edge conflict dst=%d grp=%d wi=%d\n", dst_cls, grp, wi);
                        abort();
                    }
                    dup = true;
                    break;
                }
            }
            if (!dup) g_by_dst[dst_cls].push_back(ge);
        }
    }

    uint16_t gedge_off[N_CLS_DP + 1];
    std::vector<GroupEdge> flat_gedges;
    for (int d = 0; d < N_CLS_DP; d++) {
        gedge_off[d] = (uint16_t)flat_gedges.size();
        flat_gedges.insert(flat_gedges.end(), g_by_dst[d].begin(), g_by_dst[d].end());
    }
    gedge_off[N_CLS_DP] = (uint16_t)flat_gedges.size();
    if (flat_gedges.size() > MAX_GROUP_EDGES) {
        fprintf(stderr, "too many group edges %zu\n", flat_gedges.size());
        abort();
    }

    // Verify exact 1-to-1 equivalence between group expansion and raw 17PP edges
    std::vector<uint64_t> expanded_tuples;
    for (int d = 0; d < N_CLS_DP; d++) {
        for (int e = gedge_off[d]; e < gedge_off[d + 1]; e++) {
            GroupEdge ge = flat_gedges[e];
            uint32_t m = grp_mask[ge.grp][ge.src_lv];
            for (int sc = 0; sc < N_CLS_START; sc++) {
                if ((m >> sc) & 1u) {
                    uint64_t sig_tup = ((uint64_t)sc << 40) | ((uint64_t)ge.wi << 32) | ((uint64_t)d << 24) |
                                       ((uint64_t)ge.ci << 16) | ((uint64_t)(uint8_t)ge.drds << 8) |
                                       ((uint64_t)(uint8_t)ge.lo);
                    expanded_tuples.push_back(sig_tup);
                }
            }
        }
    }
    if ((int)expanded_tuples.size() != n_expected) {
        fprintf(stderr, "group expansion count mismatch: got %zu expected %d\n", expanded_tuples.size(), n_expected);
        abort();
    }
    for (uint64_t tup : expanded_tuples) {
        bool found = false;
        for (int i = 0; i < n_expected; i++) {
            if (expected_tuples[i] == tup) { found = true; break; }
        }
        if (!found) {
            fprintf(stderr, "group expansion produced invalid tuple 0x%llx\n", (unsigned long long)tup);
            abort();
        }
    }
    for (int i = 0; i < n_expected; i++) {
        bool found = false;
        for (uint64_t tup : expanded_tuples) {
            if (tup == expected_tuples[i]) { found = true; break; }
        }
        if (!found) {
            fprintf(stderr, "group expansion missed tuple 0x%llx\n", (unsigned long long)expected_tuples[i]);
            abort();
        }
    }

    uint16_t wfit23[23], dmask23[23], wfit13[13], dmask13[13];
    for (int t = 0; t < 23; t++) {
        int room = 46 - 2 - t * 2;
        uint16_t wf = 0, dm = 0;
        for (int wi = 0; wi < 13; wi++) if (H_WORDS[wi].n <= room) wf |= (1u << wi);
        for (int di = 0; di < 12; di++) if (H_DCW[di].n == room + 2) dm |= (1u << di);
        wfit23[t] = wf;
        dmask23[t] = dm;
    }
    for (int t = 0; t < 13; t++) {
        int room = 26 - 2 - t * 2;
        uint16_t wf = 0, dm = 0;
        for (int wi = 0; wi < 13; wi++) if (H_WORDS[wi].n <= room) wf |= (1u << wi);
        for (int di = 0; di < 12; di++) if (H_DCW[di].n == room + 2) dm |= (1u << di);
        wfit13[t] = wf;
        dmask13[t] = dm;
    }
    uint16_t stream_map[1240];
    for (int d = 0; d < 1240; d++) {
        stream_map[d] = (uint16_t)(d < 25 ? d : d + 1 + (d - 25) / 45);
    }

    cudaMemcpyToSymbol(d_codes, h_codes, sizeof(h_codes));
    cudaMemcpyToSymbol(d_words, H_WORDS, sizeof(H_WORDS));
    cudaMemcpyToSymbol(d_dcw, H_DCW, sizeof(H_DCW));
    cudaMemcpyToSymbol(d_w_code, h_w_code, sizeof(h_w_code));
    cudaMemcpyToSymbol(d_sync_order, H_SYNC_ORDER, sizeof(H_SYNC_ORDER));
    cudaMemcpyToSymbol(d_sync_id, H_SYNC_ID, sizeof(H_SYNC_ID));
    cudaMemcpyToSymbol(d_sync_tail, H_SYNC_TAIL, sizeof(H_SYNC_TAIL));
    cudaMemcpyToSymbol(d_raw_to_compact, raw_to_c, sizeof(raw_to_c));
    cudaMemcpyToSymbol(d_compact_to_raw, c_to_raw, sizeof(c_to_raw));
    cudaMemcpyToSymbol(d_grp_mask, grp_mask, sizeof(grp_mask));
    cudaMemcpyToSymbol(d_gedge_off, gedge_off, sizeof(gedge_off));
    cudaMemcpyToSymbol(d_gedges, flat_gedges.data(), flat_gedges.size() * sizeof(GroupEdge));
    cudaMemcpyToSymbol(d_wfit_free23, wfit23, sizeof(wfit23));
    cudaMemcpyToSymbol(d_dmask_free23, dmask23, sizeof(dmask23));
    cudaMemcpyToSymbol(d_wfit_free13, wfit13, sizeof(wfit13));
    cudaMemcpyToSymbol(d_dmask_free13, dmask13, sizeof(dmask13));
    cudaMemcpyToSymbol(d_stream_of_data, stream_map, sizeof(stream_map));
    cudaMemcpyToSymbol(d_params, &sp, sizeof(sp));
}

RI_EXPORT int ri_gpugen_init(int g_m, int g_s, int rds_max, int emargin, int keep, float beam, float penalty,
                           int phi_bins, int repair) {
    if (rds_max > 12 || keep > MAX_KEEP) return -2;
    if (!g_stream) cudaStreamCreate(&g_stream);
    g_phi_bins = phi_bins;
    int zero = 0;
    cudaMemcpyToSymbol(d_suf_n_dbins, &zero, sizeof(int));
    cudaFuncSetAttribute(direct_bis_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(precompute_suffix_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(memo_span_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    SolverParams sp = {g_m, g_s, rds_max, emargin, keep, beam, penalty, phi_bins, repair};
    build_tables_and_upload(sp);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

RI_EXPORT int ri_gpugen_build_suffix_table(int n_dbins, const int32_t *dbins, const float *dqs) {
    if (!g_stream) cudaStreamCreate(&g_stream);
    if (d_suf_cnt) { cudaFree(d_suf_cnt); d_suf_cnt = nullptr; }
    if (d_suf_key) { cudaFree(d_suf_key); d_suf_key = nullptr; }
    if (d_suf_pay) { cudaFree(d_suf_pay); d_suf_pay = nullptr; }
    int n = (n_dbins > MAX_SUF_DBINS) ? MAX_SUF_DBINS : n_dbins;
    if (n <= 0) {
        int zero = 0;
        cudaMemcpyToSymbol(d_suf_n_dbins, &zero, sizeof(int));
        return 0;
    }
    int total_states = n * 3 * g_phi_bins * N_STATES_DP;
    if (cudaMalloc(&d_suf_cnt, (size_t)total_states) != cudaSuccess) return -1;
    if (cudaMalloc(&d_suf_key, (size_t)total_states * K_SUF * sizeof(SuffixKey)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_suf_pay, (size_t)total_states * K_SUF * sizeof(SuffixPayload)) != cudaSuccess) return -1;
    cudaMemcpyToSymbol(d_suf_dbins, dbins, (size_t)n * sizeof(int32_t));
    cudaMemcpyToSymbol(d_suf_dqs, dqs, (size_t)n * sizeof(float));
    cudaMemcpyToSymbol(d_suf_n_dbins, &n, sizeof(int));
    precompute_suffix_kernel<<<total_states, 128, 0, g_stream>>>(total_states, g_phi_bins, d_suf_cnt, d_suf_key,
                                                                 d_suf_pay);
    cudaError_t err = cudaStreamSynchronize(g_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error in ri_gpugen_build_suffix_table: %s\n", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

RI_EXPORT int ri_gpugen_upload_memo(int n_entries, const int32_t *dbin, const uint16_t *phi, const uint8_t *kind,
                                  const int8_t *sig, const uint32_t *start, const uint32_t *trans_off,
                                  const uint8_t *trans_cnt, int n_trans, const uint32_t *t_end, const float *t_score,
                                  const uint64_t *t_bits, const uint8_t *t_fail) {
    uint32_t cap = 1024;
    while (cap < (uint32_t)n_entries * 2u) cap <<= 1;
    uint32_t mask = cap - 1u;

    std::vector<MemoSlot> slots(cap);
    for (uint32_t i = 0; i < cap; i++) slots[i].off_cnt = MEMO_EMPTY_OFF;

    auto h_hash = [](uint32_t st, int32_t db, uint32_t meta) -> uint32_t {
        uint64_t x = 0;
        auto mix = [&](uint64_t v) {
            x = (x ^ v) * 0x9E3779B97F4A7C15ULL;
            x = (x << 29) | (x >> 35);
        };
        mix((uint64_t)st);
        mix((uint64_t)(uint32_t)db);
        mix((uint64_t)meta);
        x ^= x >> 33;
        x *= 0xFF51AFD7ED558CCDULL;
        x ^= x >> 33;
        return (uint32_t)x;
    };

    for (int i = 0; i < n_entries; i++) {
        uint32_t meta = (uint32_t)phi[i] | ((uint32_t)kind[i] << 16) | (((uint32_t)(uint8_t)sig[i]) << 24);
        uint32_t s = h_hash(start[i], dbin[i], meta) & mask;
        while (slots[s].off_cnt != MEMO_EMPTY_OFF) s = (s + 1u) & mask;
        slots[s].start = start[i];
        slots[s].dbin = dbin[i];
        slots[s].meta = meta;
        slots[s].off_cnt = (trans_off[i] << 4) | (uint32_t)(trans_cnt[i] & 0xFu);
    }

    std::vector<MemoTrans> h_trans(n_trans);
    for (int i = 0; i < n_trans; i++) {
        h_trans[i].end = t_end[i];
        h_trans[i].score = t_score[i];
        h_trans[i].bits_fail = (t_bits[i] & ((1ULL << 46) - 1ULL)) | ((uint64_t)t_fail[i] << 48);
    }

    if (d_memo_slots) cudaFree(d_memo_slots);
    if (d_memo_trans) cudaFree(d_memo_trans);
    if (cudaMalloc(&d_memo_slots, cap * sizeof(MemoSlot)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_memo_trans, (size_t)n_trans * sizeof(MemoTrans)) != cudaSuccess) return -1;
    cudaMemcpy(d_memo_slots, slots.data(), cap * sizeof(MemoSlot), cudaMemcpyHostToDevice);
    cudaMemcpy(d_memo_trans, h_trans.data(), (size_t)n_trans * sizeof(MemoTrans), cudaMemcpyHostToDevice);
    g_memo_mask = mask;
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

__global__ void init_batch_kernel(int n_clusters, uint32_t canon_packed, uint32_t *cur_st, float *cur_sc,
                                  uint32_t *cur_len, double *score_off, uint32_t *miss_cnt,
                                  uint32_t *infeasible_cnt) {
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c == 0) {
        *miss_cnt = 0;
        *infeasible_cnt = 0;
    }
    if (c < n_clusters) {
        cur_st[c * MAX_KEEP] = canon_packed;
        cur_sc[c * MAX_KEEP] = 0.0f;
        cur_len[c] = 1;
        score_off[c] = 0.0;
    }
}

static int ensure_batch_alloc(int n_clusters) {
    if (n_clusters <= g_cap) return 0;
    if (g_cap) {
        cudaFree(d_bis); cudaFree(d_phb); cudaFree(d_dp); cudaFree(d_dbin); cudaFree(d_phi);
        cudaFree(d_cur_st); cudaFree(d_cur_sc); cudaFree(d_cur_len); cudaFree(d_score_off); cudaFree(d_score_out);
        cudaFree(d_arena); cudaFree(d_st429_cands); cudaFree(d_st429_out); cudaFree(d_dc430_out);
        cudaFree(d_nonrobust_out); cudaFree(d_ldc_out); cudaFree(d_direct_queue); cudaFree(d_direct_cnt);
        cudaFree(d_miss_cnt); cudaFree(d_infeasible_cnt);
    }
    g_cap = n_clusters;
    if (cudaMalloc(&d_bis, (size_t)g_cap * DESIGN_FRAMES * 3) != cudaSuccess) return -1;
    if (cudaMalloc(&d_phb, (size_t)g_cap * B_END * sizeof(float)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_dp, (size_t)g_cap * B_END * sizeof(float)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_dbin, (size_t)g_cap * B_END * sizeof(int32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_phi, (size_t)g_cap * B_END * sizeof(uint16_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_cur_st, (size_t)g_cap * MAX_KEEP * sizeof(uint32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_cur_sc, (size_t)g_cap * MAX_KEEP * sizeof(float)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_cur_len, (size_t)g_cap * sizeof(uint32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_score_off, (size_t)g_cap * sizeof(double)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_score_out, (size_t)g_cap * sizeof(double)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_arena, (size_t)g_cap * N_BLOCKS * MAX_KEEP * sizeof(uint64_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_st429_cands, (size_t)g_cap * MAX_KEEP * sizeof(uint32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_st429_out, (size_t)g_cap * sizeof(uint32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_dc430_out, (size_t)g_cap * sizeof(uint32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_nonrobust_out, (size_t)g_cap * sizeof(uint32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_ldc_out, (size_t)g_cap * DESIGN_FRAMES * LDC_COLS) != cudaSuccess) return -1;
    if (cudaMalloc(&d_direct_queue, (size_t)g_cap * sizeof(DirectItem)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_direct_cnt, sizeof(uint32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_miss_cnt, sizeof(uint32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&d_infeasible_cnt, sizeof(uint32_t)) != cudaSuccess) return -1;
    return 0;
}

RI_EXPORT int ri_gpugen_design_batch(int n_clusters, const uint8_t *bis_all, const float *phase_b_all,
                                   const float *dphase_all, const int32_t *dbin_all, const uint16_t *phi_all,
                                   uint32_t canon_packed, int use_bis_suffix, uint8_t *ldc_out,
                                   uint32_t *st429_out, uint32_t *dc430_out, uint32_t *nonrobust_out,
                                   double *score_out, double *timings_ms_out) {
    if (n_clusters <= 0) return 0;
    if (ensure_batch_alloc(n_clusters) != 0) return -1;

    static cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr, e3 = nullptr, e4 = nullptr;
    if (!e0) {
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventCreate(&e3); cudaEventCreate(&e4);
    }

    cudaEventRecord(e0, g_stream);
    cudaMemcpyAsync(d_bis, bis_all, (size_t)n_clusters * DESIGN_FRAMES * 3, cudaMemcpyHostToDevice, g_stream);
    cudaMemcpyAsync(d_phb, phase_b_all, (size_t)n_clusters * B_END * sizeof(float), cudaMemcpyHostToDevice, g_stream);
    cudaMemcpyAsync(d_dp, dphase_all, (size_t)n_clusters * B_END * sizeof(float), cudaMemcpyHostToDevice, g_stream);
    cudaMemcpyAsync(d_dbin, dbin_all, (size_t)n_clusters * B_END * sizeof(int32_t), cudaMemcpyHostToDevice, g_stream);
    cudaMemcpyAsync(d_phi, phi_all, (size_t)n_clusters * B_END * sizeof(uint16_t), cudaMemcpyHostToDevice, g_stream);
    init_batch_kernel<<<(n_clusters + 127) / 128, 128, 0, g_stream>>>(n_clusters, canon_packed, d_cur_st, d_cur_sc,
                                                                      d_cur_len, d_score_off, d_miss_cnt,
                                                                      d_infeasible_cnt);
    cudaEventRecord(e1, g_stream);

    int memo_blocks = (n_clusters + 3) / 4;
    bool split_prof = getenv("RAYINK_GTIME") != nullptr;
    static unsigned long long *d_prof_clk = nullptr;
    if (split_prof && !d_prof_clk) cudaMalloc(&d_prof_clk, 8 * sizeof(unsigned long long));
    if (split_prof) cudaMemsetAsync(d_prof_clk, 0, 8 * sizeof(unsigned long long), g_stream);
    double memo_ms = 0.0, direct_ms = 0.0;
    auto run_span = [&](int bs, int be) {
        cudaMemsetAsync(d_direct_cnt, 0, sizeof(uint32_t), g_stream);
        if (split_prof) {
            cudaEvent_t sa, sb, sc;
            cudaEventCreate(&sa); cudaEventCreate(&sb); cudaEventCreate(&sc);
            cudaEventRecord(sa, g_stream);
            memo_span_kernel<<<memo_blocks, 128, 0, g_stream>>>(
                n_clusters, bs, be, d_bis, d_dbin, d_phi, d_memo_slots, g_memo_mask, d_memo_trans, d_cur_st, d_cur_sc,
                d_cur_len, d_score_off, d_arena, d_st429_cands, d_direct_queue, d_direct_cnt, d_miss_cnt);
            cudaEventRecord(sb, g_stream);
            direct_bis_kernel<<<n_clusters, 128, 0, g_stream>>>(n_clusters, be, d_direct_queue, d_direct_cnt, d_bis,
                                                                d_phb, d_dp, d_dbin, d_phi, use_bis_suffix, d_suf_cnt,
                                                                d_suf_key, d_suf_pay, d_cur_st, d_cur_sc, d_cur_len,
                                                                d_score_off, d_arena, d_st429_cands, d_prof_clk);
            cudaEventRecord(sc, g_stream);
            cudaEventSynchronize(sc);
            float ma = 0, da = 0;
            cudaEventElapsedTime(&ma, sa, sb);
            cudaEventElapsedTime(&da, sb, sc);
            memo_ms += ma;
            direct_ms += da;
            cudaEventDestroy(sa); cudaEventDestroy(sb); cudaEventDestroy(sc);
        } else {
            memo_span_kernel<<<memo_blocks, 128, 0, g_stream>>>(
                n_clusters, bs, be, d_bis, d_dbin, d_phi, d_memo_slots, g_memo_mask, d_memo_trans, d_cur_st, d_cur_sc,
                d_cur_len, d_score_off, d_arena, d_st429_cands, d_direct_queue, d_direct_cnt, d_miss_cnt);
            direct_bis_kernel<<<n_clusters, 128, 0, g_stream>>>(n_clusters, be, d_direct_queue, d_direct_cnt, d_bis,
                                                                d_phb, d_dp, d_dbin, d_phi, use_bis_suffix, d_suf_cnt,
                                                                d_suf_key, d_suf_pay, d_cur_st, d_cur_sc, d_cur_len,
                                                                d_score_off, d_arena, d_st429_cands, nullptr);
        }
    };

    // Frame 0 starts at b=4
    run_span(4, 7);
    run_span(7, 8);
    run_span(8, 14);
    run_span(14, 15);
    run_span(15, 21);
    run_span(21, 22);
    run_span(22, 28 + 7);
    for (int f = 1; f < DESIGN_FRAMES - 1; f++) {
        int fb = f * DC_PER_FRAME;
        run_span(fb + 7, fb + 8);
        run_span(fb + 8, fb + 14);
        run_span(fb + 14, fb + 15);
        run_span(fb + 15, fb + 21);
        run_span(fb + 21, fb + 22);
        run_span(fb + 22, fb + DC_PER_FRAME + 7);
    }
    {
        int fb = (DESIGN_FRAMES - 1) * DC_PER_FRAME;
        run_span(fb + 7, fb + 8);
        run_span(fb + 8, fb + 14);
        run_span(fb + 14, fb + 15);
        run_span(fb + 15, fb + 21);
        run_span(fb + 21, fb + 22);
        run_span(fb + 22, B_END);
    }

    cudaEventRecord(e2, g_stream);
    traceback_pack_kernel<<<(n_clusters + 127) / 128, 128, 0, g_stream>>>(
        n_clusters, d_cur_len, d_cur_sc, d_score_off, d_arena, d_st429_cands, d_ldc_out, d_st429_out, d_dc430_out,
        d_nonrobust_out, d_score_out, d_infeasible_cnt);
    cudaEventRecord(e3, g_stream);

    cudaMemcpyAsync(ldc_out, d_ldc_out, (size_t)n_clusters * DESIGN_FRAMES * LDC_COLS, cudaMemcpyDeviceToHost, g_stream);
    cudaMemcpyAsync(st429_out, d_st429_out, (size_t)n_clusters * sizeof(uint32_t), cudaMemcpyDeviceToHost, g_stream);
    cudaMemcpyAsync(dc430_out, d_dc430_out, (size_t)n_clusters * sizeof(uint32_t), cudaMemcpyDeviceToHost, g_stream);
    cudaMemcpyAsync(nonrobust_out, d_nonrobust_out, (size_t)n_clusters * sizeof(uint32_t), cudaMemcpyDeviceToHost,
                    g_stream);
    cudaMemcpyAsync(score_out, d_score_out, (size_t)n_clusters * sizeof(double), cudaMemcpyDeviceToHost, g_stream);
    uint32_t h_misses = 0, h_infeas = 0;
    cudaMemcpyAsync(&h_misses, d_miss_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, g_stream);
    cudaMemcpyAsync(&h_infeas, d_infeasible_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, g_stream);
    cudaEventRecord(e4, g_stream);

    cudaError_t err = cudaStreamSynchronize(g_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error in ri_gpugen_design_batch: %s\n", cudaGetErrorString(err));
        return -1;
    }
    if (h_infeas > 0) {
        fprintf(stderr, "GPU infeasible clusters: %u\n", h_infeas);
        return -3;
    }
    if (split_prof) {
        unsigned long long h_clk[8] = {};
        cudaMemcpy(h_clk, d_prof_clk, 8 * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        double nblk = (double)(h_clk[4] ? h_clk[4] : 1);
        fprintf(stderr,
                "  RAYINK_GTIME: memo %.1f ms, direct %.1f ms | blks %llu reps %llu | avg_kclk dp=%.1f compact=%.1f trace=%.1f rep+prune=%.1f\n",
                memo_ms, direct_ms, h_clk[4], h_clk[5],
                h_clk[0] / nblk / 1e3, h_clk[1] / nblk / 1e3, h_clk[2] / nblk / 1e3, h_clk[3] / nblk / 1e3);
    }
    if (timings_ms_out) {
        float h2d = 0, dp = 0, tb = 0, d2h = 0;
        cudaEventElapsedTime(&h2d, e0, e1);
        cudaEventElapsedTime(&dp, e1, e2);
        cudaEventElapsedTime(&tb, e2, e3);
        cudaEventElapsedTime(&d2h, e3, e4);
        timings_ms_out[0] = h2d;
        timings_ms_out[1] = dp;
        timings_ms_out[2] = tb;
        timings_ms_out[3] = d2h;
        timings_ms_out[4] = (double)h_misses;
    }
    return 0;
}
