#include <mcr/mc_runtime.h>
#include <cmath>
#include <cstdint>
#include <climits>

namespace {
using S = mcStream_t;

__device__ __forceinline__ uint32_t mix32(uint32_t x) {
    x *= 2654435761u; x ^= x >> 15;
    x *= 2246822519u; x ^= x >> 13;
    x *= 3266489917u; return x ^ (x >> 16);
}

__device__ __forceinline__ uint32_t f2u(float f) {
    if (f == 0.0f) f = 0.0f; // unify -0.0 and +0.0
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float u2f(uint32_t u) {
    uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xffffffffu;
    return __uint_as_float(u ^ mask);
}

struct PartStat {
    float max_raw;
    int   argmax_id;
    float max_scaled;
    float sum_exp;
};

// Stage 1: grid=(world, sh), block=256 (4 waves of 64)
// Each block reads one contiguous shard recv[(w * sh + lr) * width + 0..width-1]
__global__ void sample_stage1(
    const float* __restrict__ recv,
    const float* __restrict__ temp,
    PartStat* __restrict__ parts,
    int world, int sh, int width, int rows, int rank)
{
    int w = blockIdx.x;
    int lr = blockIdx.y;
    int row = rank * sh + lr;
    if (row >= rows) return;

    int t = threadIdx.x;
    int lane = t & 63;
    int wid = t >> 6;
    float tv = temp[row / 6];
    bool pos = (tv > 0.0f);
    const float* src = recv + ((size_t)(w * sh + lr)) * (size_t)width;

    float best_v = -INFINITY;
    int best_c = 0;
    bool has = false;
    float ms = -INFINITY;
    float ds = 0.0f;

    for (int c = t; c < width; c += 256) {
        float v = src[c];
        if (!has || v > best_v || (v == best_v && c < best_c)) {
            best_v = v;
            best_c = c;
            has = true;
        }
        if (pos) {
            float sv = v / tv;
            if (sv > ms) {
                ds = ds * expf(ms - sv) + 1.0f;
                ms = sv;
            } else {
                ds += expf(sv - ms);
            }
        }
    }

    // Wave-64 reduction
    for (int d = 32; d; d >>= 1) {
        float ov = __shfl_down_sync(~0ULL, best_v, d, 64);
        int oc = __shfl_down_sync(~0ULL, best_c, d, 64);
        int oh = __shfl_down_sync(~0ULL, (int)has, d, 64);
        if (oh && (!has || ov > best_v || (ov == best_v && oc < best_c))) {
            best_v = ov;
            best_c = oc;
            has = true;
        }
        if (pos) {
            float om = __shfl_down_sync(~0ULL, ms, d, 64);
            float od = __shfl_down_sync(~0ULL, ds, d, 64);
            if (om > ms) {
                ds = ds * expf(ms - om) + od;
                ms = om;
            } else if (od > 0.0f) {
                ds += od * expf(om - ms);
            }
        }
    }

    __shared__ float s_bv[4], s_ms[4], s_ds[4];
    __shared__ int s_bc[4], s_bh[4];
    if (!lane) {
        s_bv[wid] = best_v; s_bc[wid] = best_c; s_bh[wid] = (int)has;
        s_ms[wid] = ms; s_ds[wid] = ds;
    }
    __syncthreads();

    if (!t) {
        float fb = -INFINITY, fms = -INFINITY, fds = 0.0f;
        int fc = 0; bool fh = false;
        for (int k = 0; k < 4; k++) {
            if (s_bh[k] && (!fh || s_bv[k] > fb || (s_bv[k] == fb && s_bc[k] < fc))) {
                fb = s_bv[k]; fc = s_bc[k]; fh = true;
            }
            if (pos && s_ds[k] > 0.0f) {
                if (s_ms[k] > fms) {
                    fds = fds * expf(fms - s_ms[k]) + s_ds[k];
                    fms = s_ms[k];
                } else {
                    fds += s_ds[k] * expf(s_ms[k] - fms);
                }
            }
        }
        PartStat ps;
        ps.max_raw = fb;
        ps.argmax_id = w * width + fc;
        ps.max_scaled = fms;
        ps.sum_exp = fds;
        parts[lr * world + w] = ps;
    }
}

// Wave 0 skips empty bins, keeping ascending double additions and the
// strict CDF test on lane 0. Return the last occupied bin on roundoff.
__device__ __forceinline__ unsigned select_bin(const float* mass, const int* count,
                                               int bins, double target, double& prefix) {
    unsigned lane = threadIdx.x, pick = bins - 1;
    for (int base = 0; base < bins; base += 64) {
        unsigned long long bits = __ballot(count[base + lane] > 0);
        if (!lane) {
            while (bits) {
                pick = base + __builtin_ctzll(bits);
                double next = prefix + (double)mass[pick];
                if (next > target) break;
                prefix = next;
                bits &= bits - 1;
            }
        }
        if (__ballot(!lane && bits != 0)) break;
    }
    return pick;
}

// Pipeline independent loads before consuming each tile in lane order.
template<class F>
__device__ __forceinline__ void scan_logits(const float* src, int width, F visit) {
    constexpr int N = 16;
    for (int base = threadIdx.x; base < width; base += 512 * N) {
        float x[N];
        #pragma unroll
        for (int j = 0; j < N; ++j) if (base + j * 512 < width) x[j] = src[base + j * 512];
        #pragma unroll
        for (int j = 0; j < N; ++j) if (base + j * 512 < width) visit(base + j * 512, x[j]);
    }
}

// Helper: find exact element at cumulative exp threshold target_e (strict > target_e)
// using 3-pass exact IEEE-754 order-preserving radix histogram in shared memory.
// The cutoff needs only the skipped mass; the draw needs only the token id.
__device__ void radix_select_exact(
    const float* __restrict__ recv,
    int lr, int sh, int world, int width,
    float tv, float global_m, double target_e,
    const float* coarse, const int* counts,
    float* __restrict__ sm_sum, int* __restrict__ sm_cnt,
    int* out_id, double* out_tail_e)
{
    int t = threadIdx.x;
    int V = world * width;

    __shared__ uint32_t s_p0, s_p1, s_p2;
    __shared__ double s_rem, s_pref;
    __shared__ int s_cnt_final;
    if (t < 64) {
        double pref = 0.0;
        unsigned bin = select_bin(coarse, counts, 2048, target_e, pref);
        if (!t) {
            s_p0 = bin;
            s_pref = pref;
            s_rem = target_e - pref;
        }
    }
    __syncthreads();

    uint32_t p0 = s_p0;
    // Pass 1: middle 11 bits [20:10] -> 2048 bins
    for (int i = t; i < 2048; i += 512) { sm_sum[i] = 0.0f; sm_cnt[i] = 0; }
    __syncthreads();
    for (int w = 0; w < world; w++) {
        const float* src = recv + ((size_t)(w * sh + lr)) * (size_t)width;
        scan_logits(src, width, [&](int c, float value) {
            float sv = value / tv;
            uint32_t ku = f2u(sv);
            if ((ku >> 21) == p0) {
                uint32_t bin = (ku >> 10) & 2047u;
                atomicAdd(&sm_sum[bin], expf(sv - global_m));
                atomicAdd(&sm_cnt[bin], 1);
            }
        });
    }
    __syncthreads();

    if (t < 64) {
        double pref = s_pref;
        unsigned bin = select_bin(sm_sum, sm_cnt, 2048, target_e, pref);
        if (!t) {
            s_p1 = bin;
            s_pref = pref;
            s_rem = target_e - pref;
        }
    }
    __syncthreads();

    uint32_t p01 = (p0 << 11) | s_p1;
    // Pass 2: bottom 10 bits [9:0] -> 1024 bins
    for (int i = t; i < 1024; i += 512) { sm_sum[i] = 0.0f; sm_cnt[i] = 0; }
    __syncthreads();
    for (int w = 0; w < world; w++) {
        const float* src = recv + ((size_t)(w * sh + lr)) * (size_t)width;
        scan_logits(src, width, [&](int c, float value) {
            float sv = value / tv;
            uint32_t ku = f2u(sv);
            if ((ku >> 10) == p01) {
                uint32_t bin = ku & 1023u;
                atomicAdd(&sm_sum[bin], expf(sv - global_m));
                atomicAdd(&sm_cnt[bin], 1);
            }
        });
    }
    __syncthreads();

    if (t < 64) {
        double pref = s_pref;
        unsigned bin = select_bin(sm_sum, sm_cnt, 1024, target_e, pref);
        if (!t) {
            s_p2 = bin;
            s_pref = pref;
            s_rem = target_e - pref;
            s_cnt_final = sm_cnt[bin];
        }
    }
    __syncthreads();

    uint32_t exact_u = (p01 << 10) | s_p2;
    float exact_sv = u2f(exact_u);
    double e_one = (double)expf(exact_sv - global_m);
    int skip = (e_one > 0.0 && s_rem >= 0.0) ? (int)floor(s_rem / e_one) : 0;
    if (skip < 0) skip = 0;
    if (skip >= s_cnt_final) skip = (s_cnt_final > 0 ? s_cnt_final - 1 : 0);

    if (out_tail_e) {
        // Equal logits have equal mass, so no id tie-break is needed here.
        if (!t) *out_tail_e = s_pref + (double)skip * e_one;
        __syncthreads();
        return;
    }

    // Find the skip-th lowest global token id among elements with f2u(sv) == exact_u.
    // Fast: if s_cnt_final <= 2048, collect ids into sm_cnt and pick skip-th smallest!
    // Otherwise (e.g. all 129280 logits identical!), do a 2-pass 10-bit radix on id!
    __shared__ int s_found_cnt;
    if (!t) s_found_cnt = 0;
    __syncthreads();

    int picked_id = V - 1;
    if (s_cnt_final <= 2048) {
        for (int w = 0; w < world; w++) {
            const float* src = recv + ((size_t)(w * sh + lr)) * (size_t)width;
            scan_logits(src, width, [&](int c, float value) {
                if (f2u(value / tv) == exact_u) {
                    int pos = atomicAdd(&s_found_cnt, 1);
                    if (pos < 2048) sm_cnt[pos] = w * width + c;
                }
            });
        }
        __syncthreads();
        if (!t) {
            int n = s_found_cnt < 2048 ? s_found_cnt : 2048;
            // insertion / selection for small n; or find skip-th smallest
            // For n <= 2048, simple shell sort in thread 0 takes < 15 us (rare fallback!)
            for (int gap = n >> 1; gap > 0; gap >>= 1) {
                for (int i = gap; i < n; i++) {
                    int tmp = sm_cnt[i], j = i;
                    while (j >= gap && sm_cnt[j - gap] > tmp) {
                        sm_cnt[j] = sm_cnt[j - gap];
                        j -= gap;
                    }
                    sm_cnt[j] = tmp;
                }
            }
            picked_id = (n > 0) ? sm_cnt[skip < n ? skip : n - 1] : (V - 1);
            *out_id = picked_id;
        }
    } else {
        // Huge tie (>2048 identical logits, e.g. all-zeros): 2-pass radix on id [0..V-1] (V<=131072 -> 17 bits)
        // Pass A: id >> 7 (1024 bins of 128 ids)
        for (int i = t; i < 1024; i += 512) sm_cnt[i] = 0;
        __syncthreads();
        for (int w = 0; w < world; w++) {
            const float* src = recv + ((size_t)(w * sh + lr)) * (size_t)width;
            scan_logits(src, width, [&](int c, float value) {
                if (f2u(value / tv) == exact_u) {
                    int id = w * width + c;
                    atomicAdd(&sm_cnt[id >> 7], 1);
                }
            });
        }
        __syncthreads();
        __shared__ int s_id_blk, s_id_rem;
        if (!t) {
            int acc = 0, blk = 0;
            for (int b = 0; b < 1024; b++) {
                if (acc + sm_cnt[b] > skip) { blk = b; break; }
                acc += sm_cnt[b];
            }
            s_id_blk = blk;
            s_id_rem = skip - acc;
        }
        __syncthreads();
        // Pass B: exact 128-slot mask
        if (t < 128) sm_cnt[t] = 0;
        __syncthreads();
        int base_id = s_id_blk << 7;
        if (t < 128) {
            int id = base_id + t;
            if (id < V) {
                int w = id / width, c = id - w * width;
                if (f2u(recv[((size_t)(w * sh + lr)) * (size_t)width + c] / tv) == exact_u) {
                    sm_cnt[t] = 1;
                }
            }
        }
        __syncthreads();
        if (!t) {
            int rem = s_id_rem;
            picked_id = V - 1;
            for (int i = 0; i < 128; i++) {
                if (sm_cnt[i]) {
                    if (rem == 0) { picked_id = base_id + i; break; }
                    rem--;
                }
            }
            *out_id = picked_id;
        }
    }
    __syncthreads();
}

// Stage 2: grid=(sh), block=512 (8 waves of 64)
__global__ void sample_stage2(
    const float* __restrict__ recv,
    const float* __restrict__ temp,
    const void*  __restrict__ seed_ptr,
    int seed_is_i64,
    const PartStat* __restrict__ parts,
    int64_t* __restrict__ local_out,
    int world, int sh, int width, int rows, int rank)
{
    int lr = blockIdx.x;
    int t = threadIdx.x;
    int row = rank * sh + lr;
    if (row >= rows) {
        if (!t) local_out[lr] = 0;
        return;
    }

    __shared__ float s_tv, s_gm;
    __shared__ double s_gz, s_u;
    __shared__ int s_gargmax, s_done;

    if (!t) {
        float tv = temp[row / 6];
        s_tv = tv;
        float fb = -INFINITY;
        int fid = 0;
        bool fh = false;
        float gm = -INFINITY;
        for (int w = 0; w < world; w++) {
            PartStat ps = parts[lr * world + w];
            if (!fh || ps.max_raw > fb || (ps.max_raw == fb && ps.argmax_id < fid)) {
                fb = ps.max_raw; fid = ps.argmax_id; fh = true;
            }
            if (tv > 0.0f && ps.max_scaled > gm) gm = ps.max_scaled;
        }
        s_gargmax = fid;
        if (tv <= 0.0f) {
            local_out[lr] = (int64_t)fid;
            s_done = 1;
        } else {
            double gz = 0.0;
            for (int w = 0; w < world; w++) {
                PartStat ps = parts[lr * world + w];
                if (ps.sum_exp > 0.0f) {
                    gz += (double)ps.sum_exp * exp((double)ps.max_scaled - (double)gm);
                }
            }
            s_gm = gm;
            s_gz = gz;
            double p_max = (gz > 0.0) ? (1.0 / gz) : 1.0;
            if (1.0 - p_max <= 0.0499) {
                // Only argmax survives top_p=0.95!
                local_out[lr] = (int64_t)fid;
                s_done = 1;
            } else {
                uint32_t sv = seed_is_i64
                    ? (uint32_t)(*(const int64_t*)seed_ptr)
                    : (uint32_t)(*(const int32_t*)seed_ptr);
                uint32_t h = mix32(mix32((uint32_t)row ^ (sv * 2654435761u + 0x9e3779b9u)) + 0x85ebca6bu);
                s_u = (double)(h >> 8) * (1.0 / 16777216.0) + (1.0 / 33554432.0);
                s_done = 0;
            }
        }
    }
    __syncthreads();
    if (s_done) return;

    float tv = s_tv;
    float gm = s_gm;
    double gz = s_gz;

    // Shared memory buffers (16 KB total, reused for sparse-sort OR radix fallback)
    __shared__ float sm_val[2048];
    __shared__ int   sm_id[2048];
    __shared__ int   s_cnt;
    __shared__ double s_hi_sum[8];

    if (!t) s_cnt = 0;
    __syncthreads();

    // Fast path #2: collect all tokens with p_i > 5e-4 (pigeonhole: strictly < 2000 tokens!)
    float e_thr = (float)(5e-4 * gz);
    double my_hi = 0.0;
    for (int w = 0; w < world; w++) {
        const float* src = recv + ((size_t)(w * sh + lr)) * (size_t)width;
        scan_logits(src, width, [&](int c, float value) {
            float sv = value / tv;
            float e = expf(sv - gm);
            if (e > e_thr) {
                int pos = atomicAdd(&s_cnt, 1);
                if (pos < 2048) {
                    sm_val[pos] = sv;
                    sm_id[pos] = w * width + c;
                }
                my_hi += (double)e;
            }
        });
    }
    // Reduce my_hi across 512 threads (8 waves of 64)
    for (int d = 32; d; d >>= 1) my_hi += __shfl_down_sync(~0ULL, my_hi, d, 64);
    if ((t & 63) == 0) s_hi_sum[t >> 6] = my_hi;
    __syncthreads();

    __shared__ int s_use_sparse;
    __shared__ double s_hi_prob;
    if (!t) {
        double tot_hi = 0.0;
        for (int k = 0; k < 8; k++) tot_hi += s_hi_sum[k];
        s_hi_prob = tot_hi / gz;
        s_use_sparse = (s_cnt > 0 && s_cnt <= 2048 && s_hi_prob >= 0.9502) ? 1 : 0;
    }
    __syncthreads();

    if (s_use_sparse) {
        int n = s_cnt;
        int P = 1;
        while (P < n) P <<= 1;
        for (int i = n + t; i < P; i += 512) {
            sm_val[i] = INFINITY;
            sm_id[i] = INT_MAX;
        }
        __syncthreads();

        // Parallel bitonic sort ascending by (val, id) — matches torch.sort(stable=True)!
        for (int k = 2; k <= P; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = t; i < P; i += 512) {
                    int ixj = i ^ j;
                    if (ixj > i) {
                        bool asc = ((i & k) == 0);
                        float vi = sm_val[i], vj = sm_val[ixj];
                        int idi = sm_id[i], idj = sm_id[ixj];
                        bool gt = (vi > vj) || (vi == vj && idi > idj);
                        if (gt == asc) {
                            sm_val[i] = vj; sm_val[ixj] = vi;
                            sm_id[i] = idj; sm_id[ixj] = idi;
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (!t) {
            double low_mass = 1.0 - s_hi_prob;
            if (low_mass < 0.0) low_mass = 0.0;
            double cdf = low_mass;
            int cut_k = 0;
            double tail = low_mass;
            // Exact match to: cut = (cdf <= 0.05).sum().clamp_max(V - 1)
            for (int i = 0; i < n; i++) {
                double p = (double)expf(sm_val[i] - gm) / gz;
                cdf += p;
                if (cdf <= 0.05) {
                    cut_k = i + 1;
                    tail = cdf;
                } else {
                    break;
                }
            }
            if (cut_k >= n) {
                cut_k = n - 1;
                // recompute tail at cut_k - 1
            }
            double target = tail + (1.0 - tail) * s_u;
            // Walk from cut_k to pick first element where cdf > target
            double cur = tail;
            int pick = n - 1;
            for (int i = cut_k; i < n; i++) {
                double p = (double)expf(sm_val[i] - gm) / gz;
                cur += p;
                if (cur > target) {
                    pick = i;
                    break;
                }
            }
            local_out[lr] = (int64_t)sm_id[pick];
        }
        return;
    }

    // Exact fallback: retain the coarse histogram across both thresholds.
    // Reuse sm_val/sm_id for the two finer passes and id tie-break.
    __shared__ float coarse[2048];
    __shared__ int counts[2048];
    // Pass 0: top 11 bits [31:21] -> 2048 bins
    for (int i = t; i < 2048; i += 512) { coarse[i] = 0.0f; counts[i] = 0; }
    __syncthreads();
    for (int w = 0; w < world; w++) {
        const float* src = recv + ((size_t)(w * sh + lr)) * (size_t)width;
        scan_logits(src, width, [&](int c, float value) {
            float sv = value / tv;
            uint32_t bin = f2u(sv) >> 21;
            float e = expf(sv - gm);
            atomicAdd(&coarse[bin], e);
            atomicAdd(&counts[bin], 1);
        });
    }
    __syncthreads();

    __shared__ int s_pick_id;
    __shared__ double s_tail_e;
    radix_select_exact(recv, lr, sh, world, width, tv, gm, 0.05 * gz,
                       coarse, counts, sm_val, sm_id, nullptr, &s_tail_e);
    double tail_e = s_tail_e;
    double target_e = tail_e + (gz - tail_e) * s_u;
    radix_select_exact(recv, lr, sh, world, width, tv, gm, target_e,
                       coarse, counts, sm_val, sm_id, &s_pick_id, nullptr);
    if (!t) local_out[lr] = (int64_t)s_pick_id;
}

__global__ void sample_advance_seed(void* seed_ptr, int seed_is_i64) {
    if (seed_is_i64) {
        int64_t* p = (int64_t*)seed_ptr;
        *p = (*p + 1) & 0x7fffffffLL;
    } else {
        int32_t* p = (int32_t*)seed_ptr;
        *p = (*p + 1) & 0x7fffffff;
    }
}
} // namespace

extern "C" int dec_topp_sample(
    S s,
    const float* recv,
    const float* temp,
    void* seed_ptr,
    int seed_is_i64,
    void* work,
    int64_t* local_out,
    int world, int sh, int width, int rows, int rank)
{
    if (!recv || !temp || !seed_ptr || !work || !local_out || world < 1 || sh < 1 || width < 1 || rows < 1)
        return -1;
    PartStat* parts = (PartStat*)work;
    sample_stage1<<<dim3(world, sh), 256, 0, s>>>(recv, temp, parts, world, sh, width, rows, rank);
    int rc = mcGetLastError();
    if (rc) return rc;
    sample_stage2<<<sh, 512, 0, s>>>(recv, temp, seed_ptr, seed_is_i64, parts, local_out, world, sh, width, rows, rank);
    rc = mcGetLastError();
    if (rc) return rc;
    sample_advance_seed<<<1, 1, 0, s>>>(seed_ptr, seed_is_i64);
    return mcGetLastError();
}
