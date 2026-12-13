#include <mc_runtime.h>
using U=unsigned short;
using V=int __attribute__((ext_vector_type(2)));
using A=float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ unsigned make_ord32(float x) {
    if (x == 0.0f) x = 0.0f;
    unsigned u = __float_as_uint(x);
    return (u >> 31) ? ~u : (u ^ 0x80000000u);
}

// Four waves cover 64 keys. Each key fragment feeds two 16-row MMA tiles;
// per-head ReLU/FP32 weighting is fused before neighboring head lanes sum.
template<bool fused> __global__ void gemm(const U*q,const U*k,const float*w,float*out,int m,int n,int d){
    int t=threadIdx.x,c=t%16,g=(t%64)/16,ri=blockIdx.y*32+c;
    int col=blockIdx.x*64+16*(t/64),ki=col+c;
    A acc[2]={};
    for(int j=4*g;j<d;j+=16){
        V a={};if(ki<n)a=*(const V*)(k+(long long)ki*d+j);
#pragma unroll
        for(int h=0;h<2;h++){V b={};int r=ri+16*h;if(r<m)b=*(const V*)(q+(long long)r*d+j);acc[h]=__builtin_mxc_mma_16x16x16bf16(a,b,acc[h]);}
    }
#pragma unroll
    for(int h=0;h<2;h++){int r=ri+h*16;
        for(int v=0;v<4;v++){int j=col+4*g+v;float x=acc[h][v];
            if(fused){x=fmaxf(x,0.f)*(r<m?w[r]:0.f);float other=__shfl_xor_sync(0xffffffffffffffffULL,x,1,16);x+=other;}
            if(r<m && (!fused||!(r&1)) && j<n)out[(long long)(fused?r/2:r)*n+j]=x;
        }
    }
}

// 32-head SMEM-tiled BF16 MFMA index scorer for prefill:
//   q: [m, 32, 128] bf16, k: [n, 128] bf16, w: [m, 32] fp32
//   out: [m, stride] uint32 sortable ord (stride >= n, stride % 4 == 0)
// 512 threads = 8 waves = 8 queries/block sharing 64x128 K in 16KB XOR-swizzled SMEM.
__global__ void index32_ord_kernel(
    const U* __restrict__ q,
    const U* __restrict__ k,
    const float* __restrict__ w,
    unsigned* __restrict__ out,
    int m, int n, int stride
) {
    __shared__ uint4 sk_u4[64 * 16];

    const int tid = threadIdx.x;
    const int wave = tid >> 6;      // 0..7 -> query offset inside block
    const int lane = tid & 63;
    const int c = lane & 15;        // head mod 16 / key mod 16
    const int g = lane >> 4;        // 0..3 -> 4-elem k-slice / 4-key group
    const int q_row = blockIdx.y * 8 + wave;
    const bool valid_q = (q_row < m);

    V qb0[8], qb1[8];
    float w0 = 0.f, w1 = 0.f;
    if (valid_q) {
        const U* q0 = q + ((long long)q_row * 32 + c) * 128;
        const U* q1 = q + ((long long)q_row * 32 + 16 + c) * 128;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qb0[ks] = *(const V*)(q0 + (ks << 4) + (g << 2));
            qb1[ks] = *(const V*)(q1 + (ks << 4) + (g << 2));
        }
        w0 = w[(long long)q_row * 32 + c];
        w1 = w[(long long)q_row * 32 + 16 + c];
    }

    unsigned* out_row = valid_q ? (out + (long long)q_row * stride) : nullptr;

    // 512 threads load 1024 uint4s (64 keys x 128 bf16) -> 2 uint4 loads/thread
    const int idx0 = tid;
    const int key0 = idx0 >> 4, col0 = idx0 & 15;
    const int sw0 = (key0 << 4) | (col0 ^ (key0 & 15));

    const int idx1 = tid + 512;
    const int key1 = idx1 >> 4, col1 = idx1 & 15;
    const int sw1 = (key1 << 4) | (col1 ^ (key1 & 15));

    const int n_full = n >> 6;
    const int grid_k = gridDim.x;
    int ch = blockIdx.x;

    // Fast path: full 64-key chunks with register prefetch overlapping HBM + MFMA
    if (ch < n_full) {
        const uint4* src_cur = (const uint4*)(k + (long long)ch * 64 * 128);
        uint4 v0 = src_cur[idx0];
        uint4 v1 = src_cur[idx1];

        for (; ch < n_full; ch += grid_k) {
            sk_u4[sw0] = v0;
            sk_u4[sw1] = v1;
            __syncthreads();

            int nxt = ch + grid_k;
            if (nxt < n_full) {
                const uint4* src_nxt = (const uint4*)(k + (long long)nxt * 64 * 128);
                v0 = src_nxt[idx0];
                v1 = src_nxt[idx1];
            }

            if (valid_q) {
                const int base_j = ch << 6;
                #pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    const int key_i = (blk << 4) + c;
                    A z0 = {0.f, 0.f, 0.f, 0.f};
                    A z1 = {0.f, 0.f, 0.f, 0.f};
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const int col_u4 = (ks << 1) | (g >> 1);
                        V ka = ((const V*)&sk_u4[(key_i << 4) | (col_u4 ^ c)])[g & 1];
                        z0 = __builtin_mxc_mma_16x16x16bf16(ka, qb0[ks], z0);
                        z1 = __builtin_mxc_mma_16x16x16bf16(ka, qb1[ks], z1);
                    }
                    unsigned o0, o1, o2, o3;
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        float s = fmaxf(0.f, z0[v]) * w0 + fmaxf(0.f, z1[v]) * w1;
                        s += __shfl_xor_sync(~0ULL, s, 8, 16);
                        s += __shfl_xor_sync(~0ULL, s, 4, 16);
                        s += __shfl_xor_sync(~0ULL, s, 2, 16);
                        s += __shfl_xor_sync(~0ULL, s, 1, 16);
                        unsigned ord = make_ord32(s);
                        if (v == 0) o0 = ord;
                        else if (v == 1) o1 = ord;
                        else if (v == 2) o2 = ord;
                        else o3 = ord;
                    }
                    if (c == 0) {
                        *(uint4*)(out_row + base_j + (blk << 4) + (g << 2)) = make_uint4(o0, o1, o2, o3);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Tail partial chunk (< 64 keys)
    const int rem = n & 63;
    if (rem > 0 && ch == n_full) {
        const uint4* src_tail = (const uint4*)(k + (long long)n_full * 64 * 128);
        uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        sk_u4[sw0] = (key0 < rem) ? src_tail[idx0] : zero4;
        sk_u4[sw1] = (key1 < rem) ? src_tail[idx1] : zero4;
        __syncthreads();

        if (valid_q) {
            const int base_j = n_full << 6;
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const int j_blk = base_j + (blk << 4);
                if (j_blk >= n) break;
                const int key_i = (blk << 4) + c;
                A z0 = {0.f, 0.f, 0.f, 0.f};
                A z1 = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int col_u4 = (ks << 1) | (g >> 1);
                    V ka = ((const V*)&sk_u4[(key_i << 4) | (col_u4 ^ c)])[g & 1];
                    z0 = __builtin_mxc_mma_16x16x16bf16(ka, qb0[ks], z0);
                    z1 = __builtin_mxc_mma_16x16x16bf16(ka, qb1[ks], z1);
                }
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    float s = fmaxf(0.f, z0[v]) * w0 + fmaxf(0.f, z1[v]) * w1;
                    s += __shfl_xor_sync(~0ULL, s, 8, 16);
                    s += __shfl_xor_sync(~0ULL, s, 4, 16);
                    s += __shfl_xor_sync(~0ULL, s, 2, 16);
                    s += __shfl_xor_sync(~0ULL, s, 1, 16);
                    if (c == 0) {
                        int j = j_blk + (g << 2) + v;
                        if (j < n) out_row[j] = make_ord32(s);
                    }
                }
            }
        }
    }
}

extern "C" int index2(const U*q,const U*k,const float*w,float*y,int m,int n,int d,mcStream_t st){
    if(m<2||m%2||n<1||d<16||d%16)return 1;
    gemm<true><<<dim3((n+63)/64,(m+31)/32),256,0,st>>>(q,k,w,y,m,n,d);return mcGetLastError();}
extern "C" int index7(const U*q,const U*k,float*y,int m,int n,int d,mcStream_t st){
    if(m<1||n<1||d<16||d%16)return 1;
    gemm<false><<<dim3((n+63)/64,(m+31)/32),256,0,st>>>(q,k,nullptr,y,m,n,d);return mcGetLastError();}
extern "C" int index32_ord(const U*q,const U*k,const float*w,unsigned*y,int m,int n,int stride,int d,mcStream_t st){
    if(m<1||n<1||stride<n||(stride&3)||d!=128)return 1;
    int n_chunks = (n + 63) >> 6;
    int grid_y = (m + 7) >> 3;
    int target_blocks = 512;
    int grid_x = (target_blocks + grid_y - 1) / grid_y;
    if (grid_x > n_chunks) grid_x = n_chunks;
    if (grid_x < 1) grid_x = 1;
    index32_ord_kernel<<<dim3(grid_x, grid_y), 512, 0, st>>>(q, k, w, y, m, n, stride);
    return mcGetLastError();
}
