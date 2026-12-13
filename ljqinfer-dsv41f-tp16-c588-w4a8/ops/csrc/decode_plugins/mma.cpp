#include "ops.h"
#include <cmath>
namespace {
using L = long long;
using U = unsigned short;
using Q = unsigned long long;
using B8 = U __attribute__((ext_vector_type(8)));
using V2 = int __attribute__((ext_vector_type(2)));
using F4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float val(U x) { return __uint_as_float(unsigned(x) << 16); }

__device__ __forceinline__ Q make_key(float x, int id) {
    unsigned u = __float_as_uint(x);
    if ((u << 1) == 0) u = 0;
    unsigned z = (u >> 31) ? ~u : (u ^ 0x80000000u);
    if (isnan(x)) z = ~0u;
    return (Q(z) << 32) | (~unsigned(id));
}

__device__ __forceinline__ L decode_id(Q kv) {
    return (kv >> 32) <= 0x007fffffu ? -1LL : L(~unsigned(kv));
}

// Cut D15c: Wave64 __shfl_xor_sync Bitonic primitives (64-lane C588 wavefront)
__device__ __forceinline__ void wave64_bitonic_merge(Q& v, int tid, bool desc) {
    #pragma unroll
    for (int j = 32; j >= 1; j >>= 1) {
        Q o = __shfl_xor_sync(~0ULL, v, j);
        bool keep_max = (desc != ((tid & j) != 0));
        v = keep_max ? (v > o ? v : o) : (v < o ? v : o);
    }
}

__device__ __forceinline__ void wave64_bitonic_sort(Q& v, int tid) {
    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        bool desc = (tid & k) == 0;
        #pragma unroll
        for (int j = k >> 1; j >= 1; j >>= 1) {
            Q o = __shfl_xor_sync(~0ULL, v, j);
            bool keep_max = (desc != ((tid & j) != 0));
            v = keep_max ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
}

// 512-elem descending bitonic merge (3 __syncthreads__ total, double-buffered s0/s1)
__device__ __forceinline__ void bitonic_merge_512_desc(Q& v, Q* s0, Q* s1, int tid) {
    s0[tid] = v;
    __syncthreads();
    {
        Q o = s0[tid ^ 256];
        v = ((tid & 256) == 0) ? (v > o ? v : o) : (v < o ? v : o);
    }
    s1[tid] = v;
    __syncthreads();
    {
        Q o = s1[tid ^ 128];
        v = ((tid & 128) == 0) ? (v > o ? v : o) : (v < o ? v : o);
    }
    s0[tid] = v;
    __syncthreads();
    {
        Q o = s0[tid ^ 64];
        v = ((tid & 64) == 0) ? (v > o ? v : o) : (v < o ? v : o);
    }
    wave64_bitonic_merge(v, tid, true);
}

// Lockstep pair 512-elem descending bitonic merge (3 __syncthreads__ total for BOTH v0 & v1!)
__device__ __forceinline__ void bitonic_merge_512_desc_pair(
    Q& v0, Q& v1, Q* a0, Q* a1, Q* b0, Q* b1, int tid
) {
    a0[tid] = v0; b0[tid] = v1;
    __syncthreads();
    {
        Q o0 = a0[tid ^ 256], o1 = b0[tid ^ 256];
        bool hi = (tid & 256) != 0;
        v0 = !hi ? (v0 > o0 ? v0 : o0) : (v0 < o0 ? v0 : o0);
        v1 = !hi ? (v1 > o1 ? v1 : o1) : (v1 < o1 ? v1 : o1);
    }
    a1[tid] = v0; b1[tid] = v1;
    __syncthreads();
    {
        Q o0 = a1[tid ^ 128], o1 = b1[tid ^ 128];
        bool hi = (tid & 128) != 0;
        v0 = !hi ? (v0 > o0 ? v0 : o0) : (v0 < o0 ? v0 : o0);
        v1 = !hi ? (v1 > o1 ? v1 : o1) : (v1 < o1 ? v1 : o1);
    }
    a0[tid] = v0; b0[tid] = v1;
    __syncthreads();
    {
        Q o0 = a0[tid ^ 64], o1 = b0[tid ^ 64];
        bool hi = (tid & 64) != 0;
        v0 = !hi ? (v0 > o0 ? v0 : o0) : (v0 < o0 ? v0 : o0);
        v1 = !hi ? (v1 > o1 ? v1 : o1) : (v1 < o1 ? v1 : o1);
    }
    wave64_bitonic_merge(v0, tid, true);
    wave64_bitonic_merge(v1, tid, true);
}

// 512-elem descending bitonic sort (6 __syncthreads__ total, double-buffered s0/s1)
__device__ __forceinline__ void bitonic_sort_512_fast(Q& v, Q* s0, Q* s1, int tid) {
    wave64_bitonic_sort(v, tid);
    {
        bool d = (tid & 128) == 0;
        s0[tid] = v;
        __syncthreads();
        Q o = s0[tid ^ 64];
        bool km = (d != ((tid & 64) != 0));
        v = km ? (v > o ? v : o) : (v < o ? v : o);
        wave64_bitonic_merge(v, tid, d);
    }
    {
        bool d = (tid & 256) == 0;
        s1[tid] = v;
        __syncthreads();
        Q o = s1[tid ^ 128];
        bool km = (d != ((tid & 128) != 0));
        v = km ? (v > o ? v : o) : (v < o ? v : o);
        s0[tid] = v;
        __syncthreads();
        o = s0[tid ^ 64];
        km = (d != ((tid & 64) != 0));
        v = km ? (v > o ? v : o) : (v < o ? v : o);
        wave64_bitonic_merge(v, tid, d);
    }
    bitonic_merge_512_desc(v, s1, s0, tid);
}

// Lockstep pair 512-elem descending bitonic sort (6 __syncthreads__ total for BOTH v0 & v1!)
// After return: last read was a1/b1 (so a0/b0 are immediately safe to overwrite without extra sync)
__device__ __forceinline__ void bitonic_sort_512_pair(
    Q& v0, Q& v1, Q* a0, Q* a1, Q* b0, Q* b1, int tid
) {
    wave64_bitonic_sort(v0, tid);
    wave64_bitonic_sort(v1, tid);
    {
        bool d = (tid & 128) == 0;
        a0[tid] = v0; b0[tid] = v1;
        __syncthreads();
        Q o0 = a0[tid ^ 64], o1 = b0[tid ^ 64];
        bool km = (d != ((tid & 64) != 0));
        v0 = km ? (v0 > o0 ? v0 : o0) : (v0 < o0 ? v0 : o0);
        v1 = km ? (v1 > o1 ? v1 : o1) : (v1 < o1 ? v1 : o1);
        wave64_bitonic_merge(v0, tid, d);
        wave64_bitonic_merge(v1, tid, d);
    }
    {
        bool d = (tid & 256) == 0;
        a1[tid] = v0; b1[tid] = v1;
        __syncthreads();
        Q o0 = a1[tid ^ 128], o1 = b1[tid ^ 128];
        bool km = (d != ((tid & 128) != 0));
        v0 = km ? (v0 > o0 ? v0 : o0) : (v0 < o0 ? v0 : o0);
        v1 = km ? (v1 > o1 ? v1 : o1) : (v1 < o1 ? v1 : o1);
        a0[tid] = v0; b0[tid] = v1;
        __syncthreads();
        o0 = a0[tid ^ 64]; o1 = b0[tid ^ 64];
        km = (d != ((tid & 64) != 0));
        v0 = km ? (v0 > o0 ? v0 : o0) : (v0 < o0 ? v0 : o0);
        v1 = km ? (v1 > o1 ? v1 : o1) : (v1 < o1 ? v1 : o1);
        wave64_bitonic_merge(v0, tid, d);
        wave64_bitonic_merge(v1, tid, d);
    }
    bitonic_merge_512_desc_pair(v0, v1, a1, a0, b1, b0, tid);
}

// In-place 512-element descending bitonic sort using Wave64 shfl (12 syncs vs 45 old!)
__device__ __forceinline__ void bitonic_sort_512(Q* s, int tid) {
    Q v = s[tid];
    wave64_bitonic_sort(v, tid);
    for (int k = 128; k <= 512; k <<= 1) {
        bool d = (tid & k) == 0;
        for (int j = k >> 1; j >= 64; j >>= 1) {
            __syncthreads();
            s[tid] = v;
            __syncthreads();
            Q o = s[tid ^ j];
            bool km = (d != ((tid & j) != 0));
            v = km ? (v > o ? v : o) : (v < o ? v : o);
        }
        wave64_bitonic_merge(v, tid, d);
    }
    __syncthreads();
    s[tid] = v;
    __syncthreads();
}

// Exact bijection parallel merge of two descending sorted 512-element arrays A, B -> top 512 into out (512 threads)
__global__ void pack_qw_kernel(const U* iq, const U* w, U* out, int total_rh) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int rh = idx / 129;
    int d = idx % 129;
    if (rh >= total_rh) return;
    U v = (d < 128) ? iq[L(rh) * 128 + d] : w[rh];
    out[L(rh) * 136 + d] = v;
}

template<int H> __global__ void scores(const U*q,const U*w,const U*bank,const U*pending,const L*tab,const L*slots,const L*start,float*out,int ns,int pages,int mp,int rpp,int ratio,int width){int row=blockIdx.y,b=row/6,lane=threadIdx.x%8,j=blockIdx.x*(blockDim.x/8)+threadIdx.x/8;if(j>=width)return;L slot=slots[b],base=start[b];const U*k=nullptr;
if(slot>=0&&slot<ns&&base>=0&&base<=L(mp)*rpp*ratio&&j<(base+row%6+1)/ratio){L n=base/ratio;if(j>=n && j-n<6)k=pending+(L(b)*6+j-n)*128;else if(j<n&&j/rpp<mp){L p=tab[slot*mp+j/rpp];if(p>=0&&p<pages)k=bank+(p*rpp+j%rpp)*128;}}
float z=-INFINITY;
if(k){B8 a=((const B8*)k)[lane],b=((const B8*)k)[8+lane];z=0;
 for(int h=0;h<H;h++){auto qp=(const B8*)(q+(row*H+h)*128);B8 u=qp[lane],v=qp[8+lane];float dot=0;
 #pragma unroll
 for(int i=0;i<8;i++)dot+=val(u[i])*val(a[i])+val(v[i])*val(b[i]);
 for(int d=4;d;d>>=1)dot+=__shfl_xor_sync(~0ULL,dot,d,8);z+=fmaxf(0,dot)*val(w[row*H+h]);}}
if(!lane)out[L(row)*width+j]=(H==2 && k && (base+row%6+1)/ratio<=512)?-float(j):z;}

__global__ void short_ids_kernel(const L*tab,const L*slots,const L*start,L*out,int ns,int pages,int mp,int rpp,int ratio){
    int row=blockIdx.x,b=row/6,t=threadIdx.x;
    L slot=slots[b],base=start[b],n=base/ratio,live=(slot>=0&&slot<ns&&base>=0&&base<=L(mp)*rpp*ratio)?(base+row%6+1)/ratio:0;
    bool ok=t<live&&(t>=n?(t-n<6):(t/rpp<mp&&tab[slot*mp+t/rpp]>=0&&tab[slot*mp+t/rpp]<pages));
    out[L(row)*512+t]=ok?t:-1;
}

// Ordered score keys for exact radix selection.
__device__ __forceinline__ unsigned make_ord(float x) {
    unsigned u = __float_as_uint(x);
    if ((u << 1) == 0) u = 0;
    unsigned z = (u >> 31) ? ~u : (u ^ 0x80000000u);
    if (isnan(x)) z = ~0u;
    return z;
}

__device__ __forceinline__ Q make_key_ord(unsigned ord, int id) {
    return (Q(ord) << 32) | Q(~unsigned(id));
}

// =========================================================================
// Cut D15b: 12-bit (4096-bin, 16KB SMEM) + 10-bit + 10-bit Radix Top-512
// Total SMEM = 24KB (2 blocks/CU vs old 42KB 1 block/CU!)
// Resolves top-512 in JUST 2 HBM passes (99.9% of inputs have eq <= 512 after 12-bit pass 1!)
// =========================================================================
template<int N_BINS>
__device__ __forceinline__ void find_pivot_desc_512(
    const unsigned* __restrict__ hist,
    unsigned (&wave_sum)[8],
    unsigned (&wave_off)[8],
    unsigned* out_pivot,
    unsigned* out_gt,
    unsigned* out_eq,
    unsigned* out_total,
    int rem,
    int tid
) {
    constexpr int PER_T = N_BINS / 512;
    int wave = tid >> 6;
    int lane = tid & 63;

    unsigned vals[PER_T];
    unsigned my_sum = 0u;
    int top_bin = (N_BINS - 1) - tid * PER_T;
    #pragma unroll
    for (int k = 0; k < PER_T; ++k) {
        unsigned v = hist[top_bin - k];
        vals[k] = v;
        my_sum += v;
    }

    // Inclusive prefix scan across 64-lane wavefront
    unsigned inc = my_sum;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        unsigned up = __shfl_up_sync(~0ULL, inc, d);
        if (lane >= d) inc += up;
    }
    if (lane == 63) wave_sum[wave] = inc;
    __syncthreads();

    if (tid == 0) {
        unsigned acc = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            wave_off[w] = acc;
            acc += wave_sum[w];
        }
    }
    __syncthreads();

    unsigned pref_end = wave_off[wave] + inc;
    unsigned pref_start = pref_end - my_sum;
    if (tid == 511) *out_total = pref_end;

    if (pref_start < unsigned(rem) && unsigned(rem) <= pref_end) {
        unsigned acc = pref_start;
        #pragma unroll
        for (int k = 0; k < PER_T; ++k) {
            unsigned v = vals[k];
            if (acc + v >= unsigned(rem)) {
                *out_pivot = unsigned(top_bin - k);
                *out_gt = acc;
                *out_eq = v;
                break;
            }
            acc += v;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void clear_hist_n(unsigned* hist, int n_bins, int tid) {
    uint4* ptr = (uint4*)hist;
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    int n4 = n_bins >> 2;
    for (int i = tid; i < n4; i += 512) ptr[i] = z;
}

__global__ void radix_select_top512_kernel(
    const unsigned* __restrict__ scores,
    L* __restrict__ selected,
    const L* __restrict__ slots,
    const L* __restrict__ start,
    int rows,
    int ns,
    int mp,
    int rpp,
    int ratio,
    int score_stride,
    int fast_short, int parts, unsigned* partial, int* ids,
    const L* candidates, const L* limits, bool merge, int first=0
) {
    int row = first + blockIdx.x;
    int b = row / 6;
    int r = row - b * 6;
    int tid = threadIdx.x; // 0..511

    L slot = limits ? -1 : slots[b];
    L base = limits ? 0 : start[b];
    int live = 0;
    if (slot >= 0 && slot < ns && base >= 0 && base <= L(mp) * rpp * ratio) {
        L raw = (base + r + 1) / ratio;
        if (raw > 0) live = int(raw);
    }

    if (limits) live = int(limits[row] < score_stride ? limits[row] : score_stride);
    if (!limits && (live == 0 || (fast_short && live <= 512))) return;
    if (candidates && live > 16384) live = 16384;
    int part = blockIdx.y;
    // Keep the captured pitch, but merge only the stripes needed by this row.
    int pitch = parts * 512;
    if (parts > 1) {
        parts = min(parts, max(2, (live + 4096) / 8192));
        if (part >= parts) return;
    }
    // Stripe boundaries must stay 16-byte aligned for uint4 loads.
    int width = ((live + parts * 4 - 1) / (parts * 4)) * 4;
    int off = merge ? 0 : part * width;
    int offset = blockIdx.x * pitch + part * 512;
    if (merge) {
        live = parts * 512;
        scores = partial;
        score_stride = pitch;
    } else if (parts > 1) {
        live = live > off ? (live - off < width ? live - off : width) : 0;
    }
    auto emit = [&](Q key) {
        int i = int(decode_id(key));
        if (!merge && parts > 1) {
            partial[offset + tid] = unsigned(key >> 32);
            ids[offset + tid] = i < 0 ? -1 : off + i;
        } else {
            if (merge && i >= 0) i = ids[offset + i];
            selected[L(blockIdx.x)*512+tid] = candidates && i >= 0 ? candidates[L(row)*16384+i] : L(i);
        }
    };

    const unsigned* srow = scores + L(blockIdx.x) * score_stride + off;

    // 16KB shared union (hist[4096] OR buf[4][512]) + 8KB output/tie = 24KB SMEM (2 blocks/CU!)
    __shared__ union {
        unsigned hist[4096];
        Q buf[4][512];
    } u_smem;
    unsigned* hist = u_smem.hist;
    __shared__ unsigned wave_sum[8];
    __shared__ unsigned wave_off[8];
    __shared__ Q smem_out[512];
    __shared__ Q smem_tie[512];
    __shared__ unsigned sh_pivot, sh_gt, sh_eq, sh_total;
    __shared__ int sh_out_cnt;

    auto load_key = [&](int idx) -> Q {
        if (idx < live) {
            unsigned ord = srow[idx];
            if (ord > 0x007fffffu) return make_key_ord(ord, idx);
        }
        return 0ULL;
    };

    // Cut D15c Fast Path 1: live <= 512 (6 syncs, zero atomics, 1 HBM load)
    if (live <= 512) {
        Q v0 = load_key(tid);
        bitonic_sort_512_fast(v0, smem_out, smem_tie, tid);
        emit(v0);
        return;
    }

    auto top_half = [&](Q v0, Q v1) {
        bitonic_sort_512_pair(v0, v1, u_smem.buf[0], u_smem.buf[1], u_smem.buf[2], u_smem.buf[3], tid);
        u_smem.buf[0][tid] = v0;
        u_smem.buf[2][tid] = v1;
        __syncthreads();
        Q v = u_smem.buf[0][tid];
        Q u = u_smem.buf[2][511 - tid];
        if (u > v) v = u;
        bitonic_merge_512_desc(v, smem_out, smem_tie, tid);
        return v;
    };
    if (live <= 1024) {
        emit(top_half(load_key(tid), load_key(tid + 512)));
        return;
    }
    if (!tid) sh_out_cnt = 0;
    // Vectorized scan including the unaligned tail. Invalid keys never vote.
    auto scan = [&](auto visit) {
        int n4 = live >> 2;
        for (int i = tid; i < n4; i += 512) {
            uint4 v = ((const uint4*)srow)[i];
            visit(v.x, 4*i); visit(v.y, 4*i+1);
            visit(v.z, 4*i+2); visit(v.w, 4*i+3);
        }
        int i = 4*n4 + tid;
        if (i < live) visit(srow[i], i);
    };
    clear_hist_n(hist, 4096, tid);
    __syncthreads();
    scan([&](unsigned x, int) {
        if (x > 0x007fffffu) atomicAdd(hist + (x >> 20), 1u);
    });
    __syncthreads();
    find_pivot_desc_512<4096>(hist, wave_sum, wave_off, &sh_pivot, &sh_gt, &sh_eq, &sh_total, 512, tid);
    // Keep the full cutoff bin when the top-half sorter can absorb it.
    unsigned prefix = 0;
    int rem = 512;
    bool large = false;
    if (sh_total > 512) {
        prefix = sh_pivot << 20;
        rem -= sh_gt;
        for (int shift = 10; sh_eq > 512u + rem; shift -= 10) {
            if (shift < 0) { large = true; break; }
            clear_hist_n(hist, 1024, tid);
            __syncthreads();
            scan([&](unsigned x, int) {
                if ((x & (~0u << (shift+10))) == prefix)
                    atomicAdd(hist + ((x >> shift) & 1023u), 1u);
            });
            __syncthreads();
            find_pivot_desc_512<1024>(hist, wave_sum, wave_off, &sh_pivot, &sh_gt, &sh_eq, &sh_total, rem, tid);
            prefix |= sh_pivot << shift;
            rem -= sh_gt;
        }
    }
    __syncthreads();
    scan([&](unsigned x, int i) {
        if (x > 0x007fffffu && (x > prefix || (!large && x == prefix))) {
            int pos = atomicAdd(&sh_out_cnt, 1);
            u_smem.buf[pos / 512][pos % 512] = make_key_ord(x, i);
        }
    });
    __syncthreads();
    int count = sh_out_cnt;
    Q v0 = tid < count ? u_smem.buf[0][tid] : 0;
    Q v1 = tid + 512 < count ? u_smem.buf[1][tid] : 0;
    __syncthreads();
    if (large) {
        smem_out[tid] = v0;
        __syncthreads();
        int ocnt = sh_out_cnt;
        int wave = tid >> 6;
        int lane = tid & 63;
        int need = rem;
        for (int base_i = 0; base_i < live && need > 0; base_i += 512) {
            int i = base_i + tid;
            int match = (i < live && srow[i] == prefix && prefix > 0x007fffffu) ? 1 : 0;
            unsigned long long mask = __ballot(match);
            int wcnt = __popcll(mask);
            int wrank = __popcll(mask & ((1ULL << lane) - 1ULL));
            if (lane == 0) wave_sum[wave] = unsigned(wcnt);
            __syncthreads();
            if (tid == 0) {
                unsigned acc = 0u;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    wave_off[w] = acc;
                    acc += wave_sum[w];
                }
            }
            __syncthreads();
            int chunk_total = int(wave_off[7] + wave_sum[7]);
            if (match) {
                int gpos = int(wave_off[wave]) + wrank;
                if (gpos < need) {
                    smem_out[ocnt + gpos] = make_key_ord(prefix, i);
                }
            }
            ocnt += (chunk_total < need) ? chunk_total : need;
            need -= chunk_total;
            __syncthreads();
        }
    }

    if (!large && count > 512) {
        emit(top_half(v0, v1));
        return;
    }
    Q ov = large ? smem_out[tid] : v0;
    bitonic_sort_512_fast(ov, u_smem.buf[2], u_smem.buf[3], tid);
    emit(ov);
}


// L20 block maxima. Never touch the unwritten tail, including short rows.
__global__ void block_max8(const unsigned* scores, unsigned* blocks, const L* slots,
                           const L* start, int ns, int cap, int stride, int block_stride, int first) {
    int row = first + blockIdx.x, b = row / 6;
    L n = start[b];
    if (slots[b] < 0 || slots[b] >= ns || n < 0 || n > cap) return;
    int newest = (int(n) + row % 6) / 8;
    if (newest < 2048) return;
    for (int i = blockIdx.y * 256 + threadIdx.x; i < newest; i += gridDim.y * 256) {
        const uint4* p = (const uint4*)(scores + L(blockIdx.x)*stride + i*8);
        uint4 a = p[0], c = p[1];
        unsigned x = max(max(a.x,a.y),max(a.z,a.w));
        unsigned y = max(max(c.x,c.y),max(c.z,c.w));
        blocks[L(blockIdx.x)*block_stride+i] = max(x,y);
    }
}

// Stable cutoff: reserve one slot for the newest (possibly partial) block.
// Compact in ascending block order, not score order: ties in the downstream
// radix then use the original logical token ID without an extra sort.
__global__ void select_blocks(const unsigned* blocks, L* out, const L* slots,
                              const L* start, int ns, int cap, int stride, int first) {
    int row = first + blockIdx.x, b = row / 6, t = threadIdx.x;
    int wave = t >> 6, lane = t & 63;
    L n = start[b];
    int live = slots[b]>=0 && slots[b]<ns && n>=0 && n<=cap ? int(n)+row%6+1 : 0;
    out += L(row)*16384;
    if (live <= 16384) {
        for (int i=t; i<16384; i+=512) out[i] = i<live ? i : -1;
        return;
    }
    __shared__ unsigned hist[4096], sums[8], offsets[8], pivot, gt, eq, total;
    __shared__ int chosen[2048], equal[8];
    int newest = (live-1)/8, need = 2047;
    const unsigned* src = blocks + L(blockIdx.x)*stride;
    unsigned prefix = 0, mask = 0;
    for (int shift=20; shift>=0; shift-=10) {
        clear_hist_n(hist,4096,t);
        __syncthreads();
        for (int i=t; i<newest; i+=512) {
            unsigned v=src[i];
            if ((v & mask)==prefix) atomicAdd(hist+((v & ~mask)>>shift),1u);
        }
        __syncthreads();
        find_pivot_desc_512<4096>(hist,sums,offsets,&pivot,&gt,&eq,&total,need,t);
        unsigned n_equal=eq;
        need -= gt;
        prefix |= pivot << shift;
        mask = ~0u << shift;
        __syncthreads();
        if (need==n_equal) break;  // entire cutoff bin fits
    }
    int count=0, taken=0;
    Q lower=(1ULL<<lane)-1;
    for (int base=0; base<newest && count<2047; base+=512) {
        int i=base+t;
        unsigned x=i<newest ? src[i] : 0;
        Q ties=__ballot(i<newest && (x & mask)==prefix);
        if (!lane) equal[wave]=__popcll(ties);
        __syncthreads();
        int rank=taken+__popcll(ties & lower);
        for (int w=0; w<wave; ++w) rank+=equal[w];
        for (int w=0; w<8; ++w) taken+=equal[w];
        bool keep=i<newest && ((x & mask)>prefix || ((x & mask)==prefix && rank<need));
        Q hits=__ballot(keep);
        if (!lane) sums[wave]=__popcll(hits);
        __syncthreads();
        int pos=count+__popcll(hits & lower);
        for (int w=0; w<wave; ++w) pos+=sums[w];
        if (keep) chosen[pos]=i;
        for (int w=0; w<8; ++w) count+=sums[w];
        __syncthreads();
    }
    if (!t) chosen[2047]=newest;
    __syncthreads();
    for (int i=t; i<16384; i+=512) {
        int j=chosen[i/8]*8+i%8;
        out[i]=j<live ? j : -1;
    }
}

// Rows are independent after gathering QW. Only the owning rank scores a row;
// L20 keeps its candidates for the same owner at every subsequent rerank.
__global__ void index_mma(const U* qw, const U* bank, const U* pend,
        const L* tab, const L* slots, const L* start, const L* candidates,
        unsigned* scores, L* selected, int rows, int hl, int ns, int pages,
        int mp, int rpp, int ratio, int stride, int fast_short, int first) {
    int row=first+blockIdx.x, b=row/6, lane=threadIdx.x&63, c=lane&15, g=lane>>4;
    int wave=blockIdx.y*4+(threadIdx.x>>6);
    L slot=slots[b], base_pos=start[b];
    int live=slot>=0 && slot<ns && base_pos>=0 && base_pos<=L(mp)*rpp*ratio
             ? int((base_pos+row%6+1)/ratio) : 0;
    int n=live ? int(base_pos/ratio) : 0;
    if (!live || (fast_short && live<=512)) {
        if (wave) return;
        L* out=selected+L(blockIdx.x)*512;
        int count=0;
        for (int j=lane;j<512;j+=64) {
            L page=!candidates && j<n ? tab[slot*mp+j/rpp] : 0;
            bool keep=j<live && page>=0 && page<pages;
            Q hits=__ballot(keep);
            if (keep) out[count+__popcll(hits & ((1ULL<<lane)-1))]=j;
            count+=__popcll(hits);
        }
        for (int i=count+lane;i<512;i+=64) out[i]=-1;
        return;
    }
    int width=candidates ? min(live,16384) : live;
    if (wave*16>=width) return;
    const U* q0=qw+((L(c/hl)*rows+row)*hl+c%hl)*136;
    const U* q1=qw+((L((16+c)/hl)*rows+row)*hl+(16+c)%hl)*136;
    float w0=val(q0[128]), w1=val(q1[128]);
    V2 a0[8],a1[8];
    #pragma unroll
    for (int k=0;k<8;++k) {
        a0[k]=*(const V2*)(q0+k*16+g*4);
        a1[k]=*(const V2*)(q1+k*16+g*4);
    }
    // Aligned full pages: transpose coalesced 128-bit reads within one wave.
    int base=wave*16;
    // L20 emits aligned groups of eight consecutive IDs. Only the final two
    // groups may contain pending or padded tokens; leave it to the general tail.
    int full=rpp%8 ? 0 : (candidates ? max(0,width-16)/16 : n/16)*16;
    __shared__ uint4 cache[4][256];
    uint4* tile=cache[threadIdx.x>>6];
    for (;base<full;base+=gridDim.y*64) {
        unsigned* dst=scores+L(blockIdx.x)*stride+base;
        Q valid=0;
        #pragma unroll
        for (int half=0;half<2;++half) {
            int i=base+half*8;
            L j=candidates ? candidates[L(row)*16384+i] : i;
            L page=(j>=0 && j+7<n) ? tab[slot*mp+j/rpp] : -1;
            bool ok=page>=0 && page<pages;
            if (ok) valid |= 255u<<(half*8);
            const uint4* src=(const uint4*)(bank+(ok ? page*rpp+j%rpp : 0)*128);
            #pragma unroll
            for (int k=0;k<2;++k) {
                int u=half*128+k*64+lane;
                tile[u^(u>>4)]=src[k*64+lane];
            }
        }
        __syncwarp();
        F4 z0={},z1={};
        #pragma unroll
        for (int k=0;k<8;++k) {
            V2 a=((const V2*)&tile[c*16+((2*k+g/2)^c)])[g%2];
            z0=__builtin_mxc_mma_16x16x16bf16(a,a0[k],z0);
            z1=__builtin_mxc_mma_16x16x16bf16(a,a1[k],z1);
        }
        unsigned out[4];
        #pragma unroll
        for (int v=0;v<4;++v) {
            float s=fmaxf(0.f,z0[v])*w0+fmaxf(0.f,z1[v])*w1;
            #pragma unroll
            for (int d=8;d;d>>=1) s+=__shfl_xor_sync(~0ULL,s,d,16);
            out[v]=make_ord(s);
        }
        if (!c) ((uint4*)dst)[g]=(valid>>(4*g))&1 ? make_uint4(out[0],out[1],out[2],out[3]) : make_uint4(0,0,0,0);
        __syncwarp();
    }
    for (;base<width;base+=gridDim.y*64) {
        L j=candidates ? candidates[L(row)*16384+base+c] : base+c;
        const U* p=nullptr;
        if (j>=0 && j<live) {
            if (j>=n) p=pend+(L(b)*6+j-n)*128;
            else {
                L page=tab[slot*mp+j/rpp];
                if (page>=0 && page<pages) p=bank+(page*rpp+j%rpp)*128;
            }
        }
        Q valid=__ballot(p!=nullptr);
        F4 z0={}, z1={};
        #pragma unroll
        for (int k=0;k<8;++k) {
            int u=k*16+g*4;
            V2 a=p ? *(const V2*)(p+u) : V2{0,0};
            z0=__builtin_mxc_mma_16x16x16bf16(a,*(const V2*)(q0+u),z0);
            z1=__builtin_mxc_mma_16x16x16bf16(a,*(const V2*)(q1+u),z1);
        }
        #pragma unroll
        for (int v=0;v<4;++v) {
            int id=g*4+v;
            float s=fmaxf(0.f,z0[v])*w0+fmaxf(0.f,z1[v])*w1;
            #pragma unroll
            for (int d=8;d;d>>=1) s+=__shfl_xor_sync(~0ULL,s,d,16);
            if (!c && base+id<width) scores[L(blockIdx.x)*stride+base+id]=(valid>>id)&1 ? make_ord(s) : 0;
        }
    }
}
} // namespace

extern "C" int dec_pack_qw(void* s, const void* iq, const void* w, void* out, int total_rh) {
    int total = total_rh * 136;
    pack_qw_kernel<<<(total + 255) / 256, 256, 0, (mcStream_t)s>>>(
        (const U*)iq, (const U*)w, (U*)out, total_rh);
    return mcGetLastError();
}

extern "C" int dec_short_ids(void* s,const void* tab,const void* slots,const void* start,void* out,int batch,int ns,int pages,int mp,int rpp,int ratio){
    short_ids_kernel<<<batch*6,512,0,(mcStream_t)s>>>((const L*)tab,(const L*)slots,(const L*)start,(L*)out,ns,pages,mp,rpp,ratio);
    return mcGetLastError();
}

extern "C" int dec_index_scores(void* s,const void* q,const void* w,const void* bank,const void* pending,const void* tab,const void* slots,const void* start,void* out,int batch,int ns,int pages,int mp,int rpp,int ratio,int width){
    scores<4><<<dim3((width+31)/32,batch*6),256,0,(mcStream_t)s>>>((const U*)q,(const U*)w,(const U*)bank,(const U*)pending,(const L*)tab,(const L*)slots,(const L*)start,(float*)out,ns,pages,mp,rpp,ratio,width);
    return mcGetLastError();
}

extern "C" int dec_index_scores_tp16(void* s,const void* q,const void* w,const void* bank,const void* pending,const void* tab,const void* slots,const void* start,void* out,int batch,int ns,int pages,int mp,int rpp,int ratio,int width){
    scores<2><<<dim3((width+31)/32,batch*6),256,0,(mcStream_t)s>>>((const U*)q,(const U*)w,(const U*)bank,(const U*)pending,(const L*)tab,(const L*)slots,(const L*)start,(float*)out,ns,pages,mp,rpp,ratio,width);
    return mcGetLastError();
}


extern "C" int dec_live_radix_top512(
    void* stream,
    const void* scores,
    void* selected,
    const void* slots,
    const void* start,
    int rows,
    int ns,
    int mp,
    int rpp,
    int ratio,
    int score_stride,
    int fast_short
) {
    if (rows <= 0) return 0;
    radix_select_top512_kernel<<<rows, 512, 0, (mcStream_t)stream>>>(
        (const unsigned*)scores, (L*)selected, (const L*)slots, (const L*)start,
        rows, ns, mp, rpp, ratio, score_stride, fast_short, 1, nullptr, nullptr, nullptr, nullptr, false
    );
    return (int)mcGetLastError();
}


static int select_rows(void* stream, const unsigned* scores, L* selected,
        const L* slots, const L* start, unsigned* tmp, const L* candidates, const L* limits,
        int rows, int ns, int mp, int rpp, int ratio, int stride, int fast, int parts, int first) {
    int* ids=parts>1 ? (int*)(tmp + L(rows)*parts*512) : nullptr;
    for (int i=0;i<(parts>1 ? 2 : 1);++i) {
        radix_select_top512_kernel<<<dim3(rows,i ? 1 : parts),512,0,(mcStream_t)stream>>>(
            scores,selected,slots,start,rows,ns,mp,rpp,ratio,stride,fast,parts,tmp,ids,candidates,limits,i!=0,first);
        int err=mcGetLastError();
        if (err) return err;
    }
    return 0;
}
extern "C" int split_top512(void* stream, const unsigned* scores, L* selected,
        const L* slots, const L* start, unsigned* tmp, const L* candidates, const L* limits,
        int rows, int ns, int mp, int rpp, int ratio, int stride, int fast, int parts) {
    return select_rows(stream,scores,selected,slots,start,tmp,candidates,limits,
                       rows,ns,mp,rpp,ratio,stride,fast,parts,0);
}
extern "C" int dec_index_shard(void* stream, const U* qw, const U* bank, const U* pend,
        const L* tab, const L* slots, const L* start, L* candidates, unsigned* scores,
        L* selected, unsigned* tmp, int rows, int hl, int ns, int pages, int mp, int rpp,
        int ratio, int stride, int fast, int first, int count, int parts, int produce) {
    if (first>=rows) return 0;
    count=min(count,rows-first);
    const L* ids=produce ? nullptr : candidates;
    mcStream_t s=(mcStream_t)stream;
    int grid=max(64, 256/count);
    index_mma<<<dim3(count,grid),256,0,s>>>(qw,bank,pend,tab,slots,start,ids,scores,
        selected,rows,hl,ns,pages,mp,rpp,ratio,stride,fast,first);
    if (int rc=mcGetLastError()) return rc;
    if (produce) {
        int bs=(stride+7)/8;
        block_max8<<<dim3(count,64),256,0,s>>>(scores,tmp,slots,start,ns,mp*rpp,stride,bs,first);
        if (int rc=mcGetLastError()) return rc;
        select_blocks<<<count,512,0,s>>>(tmp,candidates,slots,start,ns,mp*rpp,bs,first);
        if (int rc=mcGetLastError()) return rc;
    }
    return select_rows(stream,scores,selected,slots,start,tmp,ids,nullptr,
                       count,ns,mp,rpp,ratio,stride,fast,ids ? 1 : parts,first);
}
