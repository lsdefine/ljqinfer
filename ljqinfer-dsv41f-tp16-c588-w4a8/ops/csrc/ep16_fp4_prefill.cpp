// Prefill: bucket all local slots, cooperative LDS-shared FP4 grouped GEMM.
#include <mcr/mc_runtime.h>
#include "routed_types.h"
#include "ep16_bucket.h"

namespace {
constexpr int EP16_HALF = 1152, EP16_N2 = 5120, EP16_N13 = 2304, E = 48;
#include "routed_fp4.h"

__global__ void prepare(const U* x, U* q, const long long* ids, int* hist) {
    bool live=false;
    #pragma unroll
    for (int i=0; i<6; ++i) {
        unsigned long long id=ids[blockIdx.x*6+i];
        if (id<E) {
            if (!threadIdx.x) atomicAdd(hist+id,1);
            live=true;
        }
    }
    if (!live) return;
    int offset = blockIdx.x * 5120;
    fp8_row<5120>(x + offset, q + offset);
}

__global__ void reduce_top6(const U* part, const long long* ids, F4* out) {
    int c = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    F4 v = {};
    for (int i = r * 6; i < r * 6 + 6; i++) if ((unsigned long long)ids[i] < E) {
        U4 a = ((const U4*)part)[i * 1280 + c];
        for (int k = 0; k < 4; k++) v[k] += fb(a[k]);
    }
    out[r * 1280 + c] = v;
}

__global__ void scan48(int* cnt, int* base, int) {
    int t=threadIdx.x;
    int c=t<E?cnt[t]:0,v=c;
    #pragma unroll
    for (int d=1;d<64;d<<=1){
        int a=__shfl_up_sync(~0ULL,v,d,64);
        if(t>=d) v+=a;
    }
    if(t<E) base[t]=v-c;
}
// 4 lanes r,r+16,...,r+48 each own 4+4 BF16 of the same 32 columns.
__device__ __forceinline__ void gated_q(F4 (&a)[4],U* out,int row,int col,int lane,bool valid,
                                  float prob,const float* silu,float lim) {
    U8 t;
    int m = 0x38d2;
    #pragma unroll
    for(int i=0;i<2;i++) {
        #pragma unroll
        for(int j=0;j<4;j++) {
            U g=bf(a[2*i][j]*.5f);
            float u=fb(bf(a[2*i+1][j]*.5f));
            U v=bf((silu[g]*fmaxf(-lim,fminf(lim,u)))*prob);
            t[i*4+j]=v;
            m=max(m,int(v & 32767));
        }
    }
    m=max(m,__shfl_xor_sync(~0ULL,m,16,64));
    m=max(m,__shfl_xor_sync(~0ULL,m,32,64));
    int floor_exp=(m>>7)-8+int((m&127)>96)-6;
    #pragma unroll
    for (int i=0;i<8;i++) {
        int e=max(floor_exp,int(t[i]>>7)&255)-3;
        float z=rintf(fb(t[i])*__uint_as_float((254-e)<<23))*__uint_as_float(e<<23);
        t[i]=__builtin_bit_cast(U, (_Float16)z);
    }
    // BF16 index 4*k -> fp8_row maps k to k/16*16 + k%4*4 + k%16/4
    int k=col/8;
    if (valid) *(U8*)(out+row*1152+((k&~15)+(lane/16)*4+(k%16)/4)*4)=t;
}

// 4-wave (256-thread) cooperative LDS double-buffered FP4 grouped GEMM.
// Each wave computes (WM*16) rows x (T*16) cols -> CTA computes (WM*16) x 256 cols.
template<int H> struct Height { static constexpr int value=H; };
template<bool Up, int MaxWM>
__global__ void __launch_bounds__(256)
project_lds(
    const int* __restrict__ base, const int* __restrict__ cnt, const int* __restrict__ order,
    const U* __restrict__ x, const U* __restrict__ w, const U* __restrict__ sc,
    U* __restrict__ out, const float* __restrict__ p, const float* __restrict__ silu, float limit)
{
    constexpr int K = Up ? 5120 : 1152;
    constexpr int N = Up ? 2304 : 5120;
    constexpr int T = 4;
    constexpr int K_STEPS = K / 64;
    constexpr int Rows = MaxWM * 16;
    constexpr int Cols = 4 * T * 16;
    static_assert(N % Cols == 0 && K % 64 == 0, "N/K alignment");
    using Pair = unsigned long long __attribute__((ext_vector_type(2)));

    __shared__ int t_off[E + 1];
    __shared__ I4 tilex[2][Rows][8];

    int tid = threadIdx.x;
    if (tid < 64) {
        int c = (tid < E) ? ((cnt[tid] + Rows - 1) / Rows) : 0;
        int v = c;
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            int up = __shfl_up_sync(~0ULL, v, d, 64);
            if (tid >= d) v += up;
        }
        if (tid < E) t_off[tid + 1] = v;
        if (tid == 0) t_off[0] = 0;
    }
    __syncthreads();

    int ntiles = t_off[E];
    if (blockIdx.y >= ntiles) return;

    int wave = tid >> 6;
    int lane = tid & 63;
    int r = lane & 15;
    int g = lane >> 4;
    int col = blockIdx.x * Cols + wave * (16 * T);

    for (int tidx = blockIdx.y; tidx < ntiles; tidx += gridDim.y) {
        int lo = 0, hi = E;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (t_off[mid] <= tidx) lo = mid; else hi = mid;
        }
        int first = (tidx - t_off[lo]) * Rows;
        int live = cnt[lo] - first;
        int row_base = base[lo] + first;

        // live and branch choice are CTA-uniform. Each expert starts a fresh span.
        auto do_tile = [&](auto W) __attribute__((always_inline)) {
            constexpr int WM = decltype(W)::value;
            constexpr int Rows = WM * 16;
            int remain = min(live, Rows);
            F4 acc[WM][T] = {};
            constexpr int V = (WM+1)/2;
            const I4* xp[V];
            int lr = tid >> 3, v = tid & 7;
            #pragma unroll
            for (int i=0; i<V; ++i) {
                int ri = lr + 32*i;
                int row = row_base + (ri < remain ? ri : 0);
                int xr = Up ? order[row] / 6 : row;
                xp[i] = (const I4*)(x + (size_t)xr * K) + v;
            }
            const U* we = w + (size_t)lo * ((size_t)K * N / 4);
            const U* sce = sc + (size_t)lo * ((size_t)K * N / 128);

            struct WTile { Pair v[T / 2]; Q scale[T / 2]; };
            auto load_w = [&](int j) __attribute__((always_inline)) -> WTile {
                WTile wt;
                #pragma unroll
                for (int i = 0; i < T / 2; i++) {
                    int pair = (j * N + col) / 2 + i * 16;
                    wt.v[i] = ((const Pair*)we)[pair * 4 + lane];
                    wt.scale[i] = sce[pair + r];
                }
                return wt;
            };

            struct XTile { I4 xv[V]; };
            auto load_x = [&](int j) __attribute__((always_inline)) -> XTile {
                XTile t{};
                #pragma unroll
                for (int i=0; i<V; ++i) if (lr+i*32 < Rows) t.xv[i] = xp[i][j*8];
                return t;
            };
            auto stage = [&](int buf, const XTile& t) __attribute__((always_inline)) {
                #pragma unroll
                for (int i=0; i<V; ++i) if (lr+i*32 < Rows) tilex[buf][lr+i*32][v ^ (lr&7)] = t.xv[i];
            };

            auto compute_step = [&](int buf, const WTile& wt) __attribute__((always_inline)) {
                int lds_c0 = (g * 2 + 0) ^ (r & 7);
                int lds_c1 = (g * 2 + 1) ^ (r & 7);
                #pragma unroll
                for (int rk = 0; rk < 2; rk++) {
                    int lds_c = (rk == 0) ? lds_c0 : lds_c1;
                    I4 xv[WM];
                    #pragma unroll
                    for (int m = 0; m < WM; m++) {
                        xv[m] = tilex[buf][m * 16 + r][lds_c];
                    }
                    #pragma unroll
                    for (int n = 0; n < T; n++) {
                        Q bits = Q(wt.v[n / 2][n % 2] >> (32 * rk));
                        Q scale = (wt.scale[n / 2] >> (8 * (n % 2) + 4 * rk)) & 15;
                        Half4 w0, w1;
                        scaled_half_pair(bits, scale, w0, w1);
                        #pragma unroll
                        for (int m = 0; m < WM; m++) {
                            F4 dot = __builtin_mxc_mma_16x16x16f16(w0, xv[m].xy, acc[m][n]);
                            acc[m][n] = __builtin_mxc_mma_16x16x16f16(w1, xv[m].zw, dot);
                        }
                    }
                }
            };

            stage(0,load_x(0));
            WTile wt = load_w(0);
            __syncthreads();
            for (int j = 1; j < K_STEPS; j++) {
                int cur = (j - 1) & 1;
                int nxt = j & 1;
                XTile next_x = load_x(j);
                WTile next_wt = load_w(j);
                compute_step(cur, wt);
                stage(nxt, next_x);
                __syncthreads();
                wt = next_wt;
            }
            compute_step((K_STEPS - 1) & 1, wt);
            __syncthreads();

            #pragma unroll
            for (int m = 0; m < WM; m++) {
                int idx = m * 16 + r;
                // Keep full-wave participation in both shuffles, including the last row group.
                // Padded lanes read an in-range slot but never store.
                if constexpr (Up) {
                    bool valid = idx < remain;
                    int row = row_base + (valid ? idx : 0);
                    gated_q(acc[m], out, row, col, lane, valid, p[order[row]], silu, limit);
                } else if (idx < remain) {
                    int slot = order[row_base + idx];
                    fp4_store<false>(acc[m], out, slot, col, lane, 0.f, silu, limit);
                }
            }
        };
        if (live<=16) do_tile(Height<1>{});
        else if (live<=32 || MaxWM==2) do_tile(Height<2>{});
        else do_tile(Height<MaxWM>{});
        __syncthreads();
    }
}

template<int WM>
void launch_prefill(const int* base, const int* hist, const int* order,
        const U* qx, const U* w13, const U* s13, U* qa,
        const U* w2, const U* s2, U* part,
        const float* p, const float* silu, float limit, int rows, mcStream_t st) {
    // Grid-stride over 64-row spans (32 at small M); grid size is not a cap.
    constexpr int div = WM == 4 ? 512 : 1024;
    constexpr int min_gy = 64;
    int gy = (rows + div - 1) / div + E;
    if (gy < min_gy) gy = min_gy;
    project_lds<true, WM><<<dim3(9, gy), 256, 0, st>>>(base, hist, order, qx, w13, s13, qa, p, silu, limit);
    project_lds<false, WM><<<dim3(20, gy), 256, 0, st>>>(base, hist, order, qa, w2, s2, part, nullptr, nullptr, limit);
}

} // namespace

extern "C" int ep16_routed(const U* x, const long long* id, const float* p,
        const U* w13, const U* s13, const U* w2, const U* s2,
        int* hist, int* order, U* qa, U* qx, U* /*act*/, U* part, F4* out,
        int m, int e, float limit, const float* silu, mcStream_t st) {
    if (m < 1 || m > 12288 || e != E || !(limit > 0)) return -1;
    int rows = m * 6, ng = (rows + 255) / 256;
    int *base = hist + E, *cur = base + E;
    clear_counts<<<(3 * E + 255) / 256, 256, 0, st>>>(hist, 3 * E);
    prepare<<<m, 256, 0, st>>>(x, qx, id, hist);
    scan48<<<1, 64, 0, st>>>(hist, base, E);
    scatter<<<ng, 256, 0, st>>>(id, base, cur, order, rows, E);

    if (m <= 2560)
        launch_prefill<2>(base, hist, order, qx, w13, s13, qa, w2, s2, part, p, silu, limit, rows, st);
    else
        launch_prefill<4>(base, hist, order, qx, w13, s13, qa, w2, s2, part, p, silu, limit, rows, st);
    reduce_top6<<<dim3(5, m), 256, 0, st>>>(part, id, out);
    return mcGetLastError();
}
