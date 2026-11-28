// CUDA DLL: full per-cluster verification.
//
// Two kernels, so that the hot one has a small per-thread footprint:
//   vverify_kernel           encode + per-frame amplitude + RDS/run stats (all clusters)
//   vverify_variants_kernel  the 16 drive variants (only the sampled clusters)
// One thread per cluster.  The host does ECC, the target phases and the aggregation.
//
// build (vcvars64):
//   nvcc -O3 -arch=sm_86 -shared -Xcompiler "/MD" cuda\vverify.cu -o out\rayink_cuda.dll

#include "vpp_dev.h"

#ifdef _WIN32
#define RI_EXPORT extern "C" __declspec(dllexport)
#else
#define RI_EXPORT extern "C" __attribute__((visibility("default")))
#endif

__device__ inline void push_link(Chan &st) {
    for (int k = 0; k < TOTAL_CBS - CLUSTER_CBS; k++) {
        uint8_t c;
        link_at(k, c);
        if (c) st.level = -st.level;
        st.rds += st.level;
    }
    uint8_t last;
    link_at(TOTAL_CBS - CLUSTER_CBS - 1, last);
    st.prev = last;
    st.term = 0;
}

// sync + 1932 channel bits of frame f into `cbs`; `bits0` is this frame's modulator
// stream, `bits1` the next one (or unused when the look-ahead runs into the link)
__host__ __device__ void encode_frame(const uint8_t *rows, int f, int nframes, Chan &st, uint8_t *cbs, uint8_t *bits0,
                                      uint8_t *bits1, int *track, int crit, int placeholder, int tie) {
    for (int k = 0; k < FRAME_IN_BITS; k++) bits0[k] = 0;
    const uint8_t *row = rows + (size_t)f * FRAME_BYTES;
    for (int d = 0; d < FRAME_DATA_BITS; d++) bits0[stream_of_data(d)] = (row[d >> 3] >> (7 - (d & 7))) & 1;
    if (f + 1 < nframes) {
        for (int k = 0; k < FRAME_IN_BITS; k++) bits1[k] = 0;
        const uint8_t *row2 = rows + (size_t)(f + 1) * FRAME_BYTES;
        for (int d = 0; d < FRAME_DATA_BITS; d++) bits1[stream_of_data(d)] = (row2[d >> 3] >> (7 - (d & 7))) & 1;
    }
    int op = 0;
    uint8_t s30[SYNC_CBS];
    sync_bits(f, st.term, s30);
    st.term = 0;
    push(st, s30, SYNC_CBS, cbs, op);
    uint8_t sync2[SYNC_CBS];
    int dc = 0, i = 0;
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
                if (f + 1 < nframes) bits1[25] = placeholder;
            }
            long long sc[2];
            for (int v = 0; v < 2; v++) {
                bits0[q] = v;
                Chan s2 = st;
                int tlen = 0, si = f, bi = i;
                while (tlen < limit && si < nframes + 1) {
                    if (bi < 0) {
                        int fn = si, term2 = s2.term;
                        s2.term = 0;
                        if (fn < nframes) {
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
                            for (int k = 0; k < TOTAL_CBS - CLUSTER_CBS && tlen < limit; k++) {
                                uint8_t c;
                                link_at(k, c);
                                if (c) s2.level = -s2.level;
                                s2.rds += s2.level;
                                track[tlen++] = s2.rds;
                            }
                            si = nframes + 1;
                            break;
                        }
                        continue;
                    }
                    const uint8_t *b = (si == f) ? bits0 : bits1;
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
                        bi = -1;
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

static constexpr int MAX_PAL = 8;
static constexpr int DESIGN_FRAMES = 431;

__global__ void vverify_kernel(int n, int step, int groups, int k_pal, int strat_code, const uint8_t *rows,
                               const uint8_t *states, const float *phb, const float *dp, const uint32_t *pat_cell,
                               float *pat_f32_out, uint32_t *pat_u32_out, float *accmap, float *accn, int *rds_out,
                               uint64_t *hist_out, int *end_out) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const uint8_t *rowp = rows + (size_t)c * FRAMES * FRAME_BYTES;
    Chan st;
    st.level = (int8_t)states[(size_t)c * 8 + 0];
    st.prev = states[(size_t)c * 8 + 1];
    st.term = states[(size_t)c * 8 + 2];
    st.rds = *(const int *)(states + (size_t)c * 8 + 4);
    int crit = strat_code & 3, ph = (strat_code >> 2) & 1, tie = (strat_code >> 3) & 1;
    int level = st.level, rds = st.rds;
    int rmin = 2147483647, rmax = -2147483648;
    uint64_t hist[12];
    for (int k = 0; k < 12; k++) hist[k] = 0;
    float sa_re[MAX_PAL], sa_im[MAX_PAL], sa_all_re[MAX_PAL], sa_all_im[MAX_PAL];
    float s_abs[MAX_PAL], s_re[MAX_PAL], s_bnd[MAX_PAL];
    uint32_t nc_des[MAX_PAL], nc_all[MAX_PAL];
    for (int p = 0; p < MAX_PAL; p++) {
        sa_re[p] = 0.0f; sa_im[p] = 0.0f; sa_all_re[p] = 0.0f; sa_all_im[p] = 0.0f;
        s_abs[p] = 0.0f; s_re[p] = 0.0f; s_bnd[p] = 0.0f;
        nc_des[p] = 0; nc_all[p] = 0;
    }
    int run = 0;
    uint8_t cbs[FRAME_CBS];
    uint8_t bits0[FRAME_IN_BITS], bits1[FRAME_IN_BITS];
    int track[128];
    const float two_pi = 6.283185307179586476925286766559f;
    for (int f = 0; f < FRAMES; f++) {
        encode_frame(rowp, f, FRAMES, st, cbs, bits0, bits1, track, crit, ph, tie);
        const float *f_phb = phb + ((size_t)c * FRAMES + f) * DC_PER_FRAME;
        const float *f_dp = dp + ((size_t)c * FRAMES + f) * groups;
        const uint32_t *f_pc = pat_cell + ((size_t)c * FRAMES + f) * groups;
        bool designed = (f < DESIGN_FRAMES);
        for (int g = 0; g < groups; g++) {
            int j0 = g * step;
            int j1 = j0 + step;
            if (j1 > DC_PER_FRAME) j1 = DC_PER_FRAME;
            float sd, cd;
            sincosf(two_pi * f_dp[g], &sd, &cd);
            float re = 0.0f, im = 0.0f, bound = 0.0f;
            for (int j = j0; j < j1; j++) {
                float s, cc;
                sincosf(two_pi * f_phb[j], &s, &cc);
                for (int k = j * BLOCK_CBS; k < (j + 1) * BLOCK_CBS; k++) {
                    uint8_t b = cbs[k];
                    if (b != 0) {
                        level = -level;
                        int ri = run < 11 ? run : 11;
                        hist[ri] += 1;
                        run = 0;
                    }
                    run += 1;
                    rds += level;
                    if (rds < rmin) rmin = rds;
                    if (rds > rmax) rmax = rds;
                    float y = (float)level;
                    re += y * cc;
                    im -= y * s;
                    bound += cc < 0.0f ? -cc : cc;
                    float nc = cc * cd - s * sd;
                    s = s * cd + cc * sd;
                    cc = nc;
                }
            }
            uint32_t pc = f_pc[g];
            int p = (int)(pc & 0xFu);
            int cell = (int)(pc >> 4) - 1;
            uint32_t gcbs = (uint32_t)((j1 - j0) * BLOCK_CBS);
            sa_all_re[p] += re;
            sa_all_im[p] += im;
            nc_all[p] += gcbs;
            if (designed) {
                sa_re[p] += re;
                sa_im[p] += im;
                s_abs[p] += sqrtf(re * re + im * im);
                s_re[p] += re;
                s_bnd[p] += bound;
                nc_des[p] += gcbs;
            }
            if (accmap != nullptr && cell >= 0) {
                size_t idx_acc = (size_t)cell * (size_t)k_pal + (size_t)p;
                atomicAdd(&accmap[idx_acc * 2 + 0], re);
                atomicAdd(&accmap[idx_acc * 2 + 1], im);
                atomicAdd(&accn[idx_acc], (float)gcbs);
            }
        }
    }
    push_link(st);
    end_out[(size_t)c * 4 + 0] = st.level;
    end_out[(size_t)c * 4 + 1] = st.rds;
    end_out[(size_t)c * 4 + 2] = st.prev;
    end_out[(size_t)c * 4 + 3] = st.term;
    rds_out[(size_t)c * 2 + 0] = rmin;
    rds_out[(size_t)c * 2 + 1] = rmax;
    for (int k = 0; k < 12; k++) hist_out[(size_t)c * 12 + k] = hist[k];
    float *pf = pat_f32_out + (size_t)c * k_pal * 7;
    uint32_t *pu = pat_u32_out + (size_t)c * k_pal * 2;
    for (int p = 0; p < k_pal; p++) {
        pf[p * 7 + 0] = sa_re[p];
        pf[p * 7 + 1] = sa_im[p];
        pf[p * 7 + 2] = sa_all_re[p];
        pf[p * 7 + 3] = sa_all_im[p];
        pf[p * 7 + 4] = s_abs[p];
        pf[p * 7 + 5] = s_re[p];
        pf[p * 7 + 6] = s_bnd[p];
        pu[p * 2 + 0] = nc_des[p];
        pu[p * 2 + 1] = nc_all[p];
    }
}

__global__ void vverify_variants_kernel(int nv, const int32_t *vlist, const uint8_t *rows, const uint8_t *states,
                                        uint64_t *vardiff_out) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nv * 16) return;
    int c = vlist[j >> 4];
    int v = j & 15;
    const uint8_t *rowp = rows + (size_t)c * FRAMES * FRAME_BYTES;
    Chan st;
    st.level = (int8_t)states[(size_t)c * 8 + 0];
    st.prev = states[(size_t)c * 8 + 1];
    st.term = states[(size_t)c * 8 + 2];
    st.rds = *(const int *)(states + (size_t)c * 8 + 4);
    Chan bst = st;
    uint8_t cbs[FRAME_CBS], vcbs[FRAME_CBS], bpar[FRAME_CBS];
    uint8_t bits0[FRAME_IN_BITS], bits1[FRAME_IN_BITS];
    int track[128];
    int l1 = 1, l2 = 1;
    Chan vs = st;
    uint64_t vd = 0;
    int crit = v & 3, ph = (v >> 2) & 1, tie = (v >> 3) & 1;
    for (int f = 0; f < FRAMES; f++) {
        encode_frame(rowp, f, FRAMES, bst, cbs, bits0, bits1, track, 0, 0, 0);
        int b = l1;
        for (int k = 0; k < FRAME_CBS; k++) {
            if (cbs[k] != 0) b = -b;
            bpar[k] = b > 0;
        }
        l1 = b;
        encode_frame(rowp, f, FRAMES, vs, vcbs, bits0, bits1, track, crit, ph, tie);
        int b2 = l2;
        for (int k = 0; k < FRAME_CBS; k++) {
            if (vcbs[k] != 0) b2 = -b2;
            bool cmp = (f >= 1 && f <= 429) || (f == 430 && k < FRAME_CBS - 12);
            if (cmp && bpar[k] != (b2 > 0)) vd += 1;
        }
        l2 = b2;
    }
    vardiff_out[(size_t)c * 16 + v] = vd;
}

static float *g_accmap = nullptr, *g_accn = nullptr;
static size_t g_acc_elems = 0;

RI_EXPORT int ri_gpu_acc_reset(int nr, int nt, int k_pal) {
    size_t elems = (size_t)nr * (size_t)nt * (size_t)k_pal;
    if (elems == 0) {
        if (g_accmap) { cudaFree(g_accmap); g_accmap = nullptr; }
        if (g_accn) { cudaFree(g_accn); g_accn = nullptr; }
        g_acc_elems = 0;
        return 0;
    }
    if (elems > g_acc_elems) {
        if (g_accmap) cudaFree(g_accmap);
        if (g_accn) cudaFree(g_accn);
        g_acc_elems = elems;
        if (cudaMalloc(&g_accmap, elems * 2 * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&g_accn, elems * sizeof(float)) != cudaSuccess) return -1;
    }
    cudaMemset(g_accmap, 0, elems * 2 * sizeof(float));
    cudaMemset(g_accn, 0, elems * sizeof(float));
    return 0;
}

RI_EXPORT int ri_gpu_acc_finish(int nr, int nt, int k_pal, float *accmap_out, float *accn_out) {
    size_t elems = (size_t)nr * (size_t)nt * (size_t)k_pal;
    if (elems == 0 || !g_accmap || !g_accn) return 0;
    if (cudaMemcpy(accmap_out, g_accmap, elems * 2 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    if (cudaMemcpy(accn_out, g_accn, elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    return 0;
}

RI_EXPORT int ri_gpu_verify_batch(int n, int step, int k_pal, int strat_code,
                                                         const uint8_t *rows, const uint8_t *states, const float *phb,
                                                         const float *dp, const uint32_t *pat_cell,
                                                         const int32_t *vlist, int32_t nv, float *pat_f32_out,
                                                         uint32_t *pat_u32_out, int *rds, uint64_t *hist, int *end,
                                                         uint64_t *vardiff) {
    if (step <= 0 || step > DC_PER_FRAME) step = DC_PER_FRAME;
    if (k_pal <= 0 || k_pal > MAX_PAL) return -2;
    int groups = (DC_PER_FRAME + step - 1) / step;
    static uint8_t *d_rows = nullptr, *d_states = nullptr;
    static int32_t *d_vlist = nullptr;
    static float *d_phb = nullptr, *d_dp = nullptr, *d_pf32 = nullptr;
    static uint32_t *d_pc = nullptr, *d_pu32 = nullptr;
    static int *d_rds = nullptr, *d_end = nullptr;
    static uint64_t *d_hist = nullptr, *d_vardiff = nullptr;
    static int cap = 0;
    static size_t cap_ng = 0;
    size_t need_ng = (size_t)n * (size_t)groups;
    if (n > cap) {
        if (cap) {
            cudaFree(d_rows); cudaFree(d_states); cudaFree(d_phb);
            cudaFree(d_vlist); cudaFree(d_pf32); cudaFree(d_pu32);
            cudaFree(d_rds); cudaFree(d_hist); cudaFree(d_end);
            cudaFree(d_vardiff);
        }
        cap = n;
        cudaMalloc(&d_rows, (size_t)cap * FRAMES * FRAME_BYTES);
        cudaMalloc(&d_states, (size_t)cap * 8);
        cudaMalloc(&d_phb, (size_t)cap * FRAMES * DC_PER_FRAME * 4);
        cudaMalloc(&d_vlist, (size_t)cap * 4);
        cudaMalloc(&d_pf32, (size_t)cap * MAX_PAL * 7 * 4);
        cudaMalloc(&d_pu32, (size_t)cap * MAX_PAL * 2 * 4);
        cudaMalloc(&d_rds, (size_t)cap * 2 * 4);
        cudaMalloc(&d_hist, (size_t)cap * 12 * 8);
        cudaMalloc(&d_end, (size_t)cap * 4 * 4);
        cudaMalloc(&d_vardiff, (size_t)cap * 16 * 8);
    }
    if (need_ng > cap_ng) {
        if (cap_ng) {
            cudaFree(d_dp); cudaFree(d_pc);
        }
        cap_ng = need_ng;
        cudaMalloc(&d_dp, cap_ng * FRAMES * 4);
        cudaMalloc(&d_pc, cap_ng * FRAMES * 4);
    }
    cudaMemcpy(d_rows, rows, (size_t)n * FRAMES * FRAME_BYTES, cudaMemcpyHostToDevice);
    cudaMemcpy(d_states, states, (size_t)n * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_phb, phb, (size_t)n * FRAMES * DC_PER_FRAME * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dp, dp, need_ng * FRAMES * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pc, pat_cell, need_ng * FRAMES * 4, cudaMemcpyHostToDevice);
    if (nv > 0) {
        cudaMemcpy(d_vlist, vlist, (size_t)nv * 4, cudaMemcpyHostToDevice);
    }
    cudaMemset(d_vardiff, 0, (size_t)n * 16 * 8);
    int threads = 64, blocks = (n + threads - 1) / threads;
    static cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    if (!e0) { cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); }
    cudaEventRecord(e0);
    vverify_kernel<<<blocks, threads>>>(n, step, groups, k_pal, strat_code, d_rows, d_states, d_phb, d_dp, d_pc,
                                        d_pf32, d_pu32, g_accmap, g_accn, d_rds, d_hist, d_end);
    cudaEventRecord(e1);
    if (nv > 0) {
        int vthreads = nv * 16;
        int vblocks = (vthreads + threads - 1) / threads;
        vverify_variants_kernel<<<vblocks, threads>>>(nv, d_vlist, d_rows, d_states, d_vardiff);
    }
    cudaEventRecord(e2);
    cudaError_t err = cudaDeviceSynchronize();
    if (getenv("RAYINK_GTIME")) {
        float a = 0, b = 0;
        cudaEventElapsedTime(&a, e0, e1);
        cudaEventElapsedTime(&b, e1, e2);
        fprintf(stderr, "  gpu kernels: meas %.2f s, variants %.2f s\n", a / 1000.0, b / 1000.0);
    }
    if (err != cudaSuccess) return -1;
    cudaMemcpy(pat_f32_out, d_pf32, (size_t)n * (size_t)k_pal * 7 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(pat_u32_out, d_pu32, (size_t)n * (size_t)k_pal * 2 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(rds, d_rds, (size_t)n * 2 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hist, d_hist, (size_t)n * 12 * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(end, d_end, (size_t)n * 4 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(vardiff, d_vardiff, (size_t)n * 16 * 8, cudaMemcpyDeviceToHost);
    return 0;
}
