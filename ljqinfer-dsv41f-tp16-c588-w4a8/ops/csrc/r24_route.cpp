#include <cmath>
#include <mcr/mc_runtime.h>
__device__ void sort64(float &a,int &idx,int l){unsigned v=__float_as_uint(a==0?0.f:a);v^=(v>>31)?~0u:0x80000000u; unsigned long long key=((unsigned long long)v<<32)|(384-idx);
#pragma unroll
for(int k=2;k<=64;k*=2){
#pragma unroll
for(int j=k/2;j;j/=2){auto b=__shfl_xor_sync(~0ULL,key,j,64);bool hi=(((l&k)==0)==((l&j)==0));key=hi?(key>b?key:b):(key<b?key:b);}}v=key>>32;v^=v>>31?0x80000000u:~0u;a=__uint_as_float(v);idx=384-(unsigned)key;}
__device__ unsigned long long enc(float a,int i){unsigned v=__float_as_uint(a==0?0.f:a);v^=v>>31?~0u:0x80000000u;return ((unsigned long long)v<<32)|(384-i);}
__device__ unsigned long long merge(unsigned long long key,int l){
#pragma unroll
for(int k=16;k<=64;k*=2){auto b=__shfl_xor_sync(~0ULL,key,k-1,64);key=(l&(k/2))?min(key,b):max(key,b);
#pragma unroll
for(int j=k/4;j;j/=2){b=__shfl_xor_sync(~0ULL,key,j,64);key=(l&j)?min(key,b):max(key,b);}}return key;}
__device__ unsigned long long top8(unsigned long long key,int l){
#pragma unroll
for(int k=2;k<=8;k*=2){
#pragma unroll
for(int j=k/2;j;j/=2){auto b=__shfl_xor_sync(~0ULL,key,j,64);key=(((l&k)==0)==((l&j)==0))?max(key,b):min(key,b);}}
// Bitonic stage k=8 alternated the direction by octet. Restore descending.
auto rev=__shfl_xor_sync(~0ULL,key,7,64);if(l&8)key=rev;
#pragma unroll
for(int d=8;d<=32;d*=2){auto b=__shfl_xor_sync(~0ULL,key,d|7,64);key=max(key,b);
#pragma unroll
for(int j=4;j;j/=2){b=__shfl_xor_sync(~0ULL,key,j,64);key=(l&j)?min(key,b):max(key,b);}}return key;}
__global__ void shortlist(const float*x,const float*b,long long*id,float*p,float temp,float scale){int r=blockIdx.x,t=threadIdx.x,l=t%64,w=t/64;__shared__ unsigned long long v[48];__shared__ float orig[384];float z=x[r*384+t]/temp;float val=sqrtf(fmaxf(z,0)+log1pf(expf(-fabsf(z))));orig[t]=val;float a=val+b[t];int i=t;auto zkey=top8(enc(a,i),l);if(l<8)v[8*w+l]=l<6?zkey:0;__syncthreads();if(!w){auto key=l<48?v[l]:0;
#pragma unroll
for(int d=8;d<=32;d*=2){auto b=__shfl_xor_sync(~0ULL,key,d|7,64);key=max(key,b);
#pragma unroll
for(int j=4;j;j/=2){b=__shfl_xor_sync(~0ULL,key,j,64);key=(l&j)?min(key,b):max(key,b);}}i=384-(unsigned)key;float q=l<6?orig[i]:0;float sum=0;for(int k=0;k<6;k++)sum+=__shfl_sync(~0ULL,q,k,64);if(l<6){id[r*6+l]=i;p[r*6+l]=q/(sum+1e-20f)*scale;}}}
extern "C" int dec_route(mcStream_t s,const float*x,const float*b,long long*i,float*p,int n,float temp,float scale){shortlist<<<6*n,384,0,s>>>(x,b,i,p,temp,scale);return mcGetLastError();}

// One projection produces [gate, up, router]. Both consumers are independent.
__global__ void route_shared_kernel(const unsigned short* x, const float* b,
    long long* id, float* p, unsigned short* y, int mid, float scale) {
    int r = blockIdx.x, t = threadIdx.x, l = t % 64, w = t / 64;
    x += r * (2 * mid + 384);
    if (blockIdx.y) {
        int j = (blockIdx.y - 1) * 384 + t;
        if (j >= mid) return;
        float g = fminf(__uint_as_float(unsigned(x[j]) << 16), 10.f);
        float u = __uint_as_float(unsigned(x[mid + j]) << 16);
        float z = g * (1.f / (1.f + expf(-g))) * fmaxf(-10.f, fminf(10.f, u));
        unsigned a = __float_as_uint(z);
        y[r * mid + j] = (a + 32767 + ((a >> 16) & 1)) >> 16;
        return;
    }
    __shared__ unsigned long long v[48];
    __shared__ float orig[384];
    float z = __uint_as_float((unsigned)x[2 * mid + t] << 16);
    float val = sqrtf(fmaxf(z, 0.f) + log1pf(expf(-fabsf(z))));
    orig[t] = val;
    float a = val + b[t];
    int i = t;
    auto zkey = top8(enc(a, i), l);
    if (l < 8) v[8 * w + l] = l < 6 ? zkey : 0;
    __syncthreads();
    if (!w) {
        auto key = l < 48 ? v[l] : 0;
        #pragma unroll
        for (int d = 8; d <= 32; d *= 2) {
            auto bb = __shfl_xor_sync(~0ULL, key, d | 7, 64);
            key = max(key, bb);
            #pragma unroll
            for (int j = 4; j; j /= 2) {
                bb = __shfl_xor_sync(~0ULL, key, j, 64);
                key = (l & j) ? min(key, bb) : max(key, bb);
            }
        }
        i = 384 - (unsigned)key;
        float q = l < 6 ? orig[i] : 0.f;
        float sum = 0.f;
        for (int k = 0; k < 6; k++) sum += __shfl_sync(~0ULL, q, k, 64);
        if (l < 6) { id[r * 6 + l] = i; p[r * 6 + l] = q / (sum + 1e-20f) * scale; }
    }
}
extern "C" int dec_route_shared(mcStream_t s, const unsigned short* x, const float* b,
    long long* id, float* p, unsigned short* y, int rows, int mid, float scale) {
    if (rows < 1 || mid < 1) return -1;
    dim3 grid(rows, 1 + (mid + 383) / 384);
    route_shared_kernel<<<grid, 384, 0, s>>>(x, b, id, p, y, mid, scale);
    return mcGetLastError();
}
