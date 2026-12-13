#include <mcblas/mcblas.h>
#include "ops.h"
namespace {
constexpr int stride=2234624;
// C588 wave64 MMA. `base` is row zero of the expert prefix table made by
// route384; `order` maps sorted dispatch rows to original (token, top6) slots.
// Expert e starts at tile floor(base[e]/16)+e. One extra tile per expert
// bounds padding even for empty or very skewed buckets; no D2H launch plan.
using accumulator4 = int __attribute__((ext_vector_type(4)));
template<int N,int K,bool Up,bool Dequant=false>
__global__ void grouped_dot(const char* slab,const int* base,const int* counts,
                            const int* order,const unsigned* x,int* y,const float* scales=nullptr){
    int tile=blockIdx.y, lo=0, hi=384;
    while(lo+1<hi){int mid=(lo+hi)/2;if(base[mid]/16+mid<=tile)lo=mid;else hi=mid;}
    int first=16*(tile-base[lo]/16-lo), remain=counts[lo]-first;
    if(remain<=0)return;
    int lane=threadIdx.x%64, row=lane%16, col=blockIdx.x*64+(threadIdx.x/64)*16+row;
    if(col-row>=N)return; // entire wave outside N
    int slot=row<remain?order[base[lo]+first+row]:0;
    const unsigned* a=reinterpret_cast<const unsigned*>(slab+(long long)lo*stride+(Up?0:1474560))+(col/2)*(K/4);
    const unsigned* b=x+(Up?slot/6:slot)*(K/4);
    accumulator4 c={0,0,0,0};
    if constexpr(Up || K%64==0){
        using u4=unsigned __attribute__((ext_vector_type(4)));
        for(int k=4*(lane/16);k<K/4;k+=16){
            u4 av=*reinterpret_cast<const u4*>(a+k),bv=*reinterpret_cast<const u4*>(b+k);
            #pragma unroll
            for(int j=0;j<4;j++){unsigned v=(av[j]>>(4*(col%2)))&0x0f0f0f0fu;v|=(v&0x08080808u)*30u;c=__builtin_mxc_mma_16x16x16i8((int)v,(int)bv[j],c);}
        }
    }else{
    for(int k=lane/16;k<K/4;k+=4){
        unsigned v=(a[k]>>(4*(col%2)))&0x0f0f0f0fu;
        // Separate bytes: expand sign bit to the high nibble, without borrowing across lanes.
        v|=(v&0x08080808u)*30u;
        c=__builtin_mxc_mma_16x16x16i8((int)v,(int)b[k],c);
    }
    }
    if(row<remain){int n=col-row+4*(lane/16);if constexpr(Dequant){const float* ch=(const float*)(slab+(long long)lo*stride+2214144);for(int j=0;j<4;j++){float v=__half2float(__float2half_rn((c[j]*ch[n+j])*scales[slot]));unsigned u=__float_as_uint(v);((unsigned short*)y)[slot*N+n+j]=(u+32767+((u>>16)&1))>>16;}}else for(int j=0;j<4;j++)y[slot*N+n+j]=c[j];}
}
template<int N,int K,bool Up>
__global__ void two_dot(const char* slab,const int* base,const int* counts,
                            const int* order,const unsigned* x,int* y,const float* scales=nullptr){
    int tile=blockIdx.y, lo=0, hi=384;
    while(lo+1<hi){int mid=(lo+hi)/2;if(base[mid]/32+mid<=tile)lo=mid;else hi=mid;}
    int first=32*(tile-base[lo]/32-lo), remain=counts[lo]-first;
    if(remain<=0)return;
    int lane=threadIdx.x%64, row=lane%16, col=blockIdx.x*64+(threadIdx.x/64)*16+row;
    if(col-row>=N)return; // entire wave outside N
    int slot=row<remain?order[base[lo]+first+row]:0;
    const unsigned* a=reinterpret_cast<const unsigned*>(slab+(long long)lo*stride+(Up?0:1474560))+(col/2)*(K/4);
    const unsigned* b=x+(Up?slot/6:slot)*(K/4);
    int ss=row+16<remain?order[base[lo]+first+row+16]:0;const unsigned* bb=x+(Up?ss/6:ss)*(K/4);accumulator4 c={},d={};
    if constexpr(Up || K%64==0){
        using u4=unsigned __attribute__((ext_vector_type(4)));
        for(int k=4*(lane/16);k<K/4;k+=16){
            u4 av=*reinterpret_cast<const u4*>(a+k),bv=*reinterpret_cast<const u4*>(b+k),dv=*reinterpret_cast<const u4*>(bb+k);
            #pragma unroll
            for(int j=0;j<4;j++){unsigned v=(av[j]>>(4*(col%2)))&0x0f0f0f0fu;v|=(v&0x08080808u)*30u;c=__builtin_mxc_mma_16x16x16i8((int)v,(int)bv[j],c);d=__builtin_mxc_mma_16x16x16i8((int)v,(int)dv[j],d);}
        }
    }else{
    for(int k=lane/16;k<K/4;k+=4){
        unsigned v=(a[k]>>(4*(col%2)))&0x0f0f0f0fu;
        // Separate bytes: expand sign bit to the high nibble, without borrowing across lanes.
        v|=(v&0x08080808u)*30u;
        c=__builtin_mxc_mma_16x16x16i8((int)v,(int)b[k],c);d=__builtin_mxc_mma_16x16x16i8((int)v,(int)bb[k],d);
    }
    }
    int n=col-row+4*(lane/16);if(row<remain)for(int j=0;j<4;j++)y[slot*N+n+j]=c[j];if(row+16<remain)for(int j=0;j<4;j++)y[ss*N+n+j]=d[j];
}
__device__ float rb(float x){unsigned u=__float_as_uint(x);return __uint_as_float((u+32767+((u>>16)&1))&0xffff0000u);}
__global__ void slot_gate(const char* slab,const int* ids,int stride,const int* dot,const float* rows,const float* prob,unsigned short* h,float* mx,int n){
 int r=blockIdx.x,j=threadIdx.x; __shared__ float sm[256];float a=0;const float* ch=(const float*)(slab+(long long)ids[r]*stride+2211840);
 for(int i=j;i<n;i+=256){float g=rb(__half2float(__float2half_rn((dot[r*2*n+i]*ch[i])*rows[r/6])));float u=rb(__half2float(__float2half_rn((dot[r*2*n+n+i]*ch[n+i])*rows[r/6])));
 g=fminf(g,10.f);u=fmaxf(-10.f,fminf(u,10.f));float y=rb(((g/(1.f+expf(-g)))*u)*prob[r]);h[r*n+i]=__float_as_uint(y)>>16;a=fmaxf(a,fabsf(y));}
 sm[j]=a;__syncthreads();for(int k=128;k;k/=2){if(j<k)sm[j]=fmaxf(sm[j],sm[j+k]);__syncthreads();}if(!j)mx[r]=sm[0];}
__global__ void gate_quant(const unsigned short* h,const float* mx,signed char* q,float* scale,int n){int r=blockIdx.x;float s=mx[r]==0?1.f:mx[r]/127.f;if(!threadIdx.x)scale[r]=s;for(int i=threadIdx.x;i<n;i+=256)q[r*n+i]=__float2int_rn(__uint_as_float(unsigned(h[r*n+i])<<16)/s);}

__global__ void emit(const char* slab,const int* ids,int stride,const int* dot,const float* sc,unsigned short* out){int r=blockIdx.y,k=blockIdx.x*256+threadIdx.x;float v=0;for(int s=r*6;s<r*6+6;s++){const float* ch=(const float*)(slab+(long long)ids[s]*stride+2214144);v+=rb(__half2float(__float2half_rn((dot[s*5120+k]*ch[k])*sc[s])));}out[r*5120+k]=__float_as_uint(rb(v))>>16;}
}
extern "C" int ljq_group_up(const char* slab,const int* ids,const int* base,const int* counts,const int* order,const unsigned*x,const float*scale,const float*prob,int*dot,unsigned short*h,float*mx,int m,mcStream_t st){
    grouped_dot<576,5120,true><<<dim3(9,(6*m+15)/16+384),256,0,st>>>(slab,base,counts,order,x,dot);
    slot_gate<<<6*m,256,0,st>>>(slab,ids,stride,dot,scale,prob,h,mx,288);return mcGetLastError();}
extern "C" int ljq_group_down(const char* slab,const int* ids,const int* base,const int* counts,const int* order,const unsigned short*h,const float*mx,signed char*q,float*sc,int*dot,unsigned short*out,int m,mcStream_t st){
    gate_quant<<<6*m,256,0,st>>>(h,mx,q,sc,288);
    grouped_dot<5120,288,false><<<dim3(80,(6*m+15)/16+384),256,0,st>>>(slab,base,counts,order,(unsigned*)q,dot);
    emit<<<dim3(20,m),256,0,st>>>(slab,ids,stride,dot,sc,out);return mcGetLastError();}

namespace {__global__ void combine6(const unsigned short* a,unsigned short* out,int n){int j=blockIdx.x*256+threadIdx.x;if(j<n){int r=j/5120,k=j%5120;float v=0;for(int s=0;s<6;s++)v+=__uint_as_float(unsigned(a[(r*6+s)*5120+k])<<16);out[j]=__float_as_uint(rb(v))>>16;}}}
extern "C" int ljq_down_bf16(const char* slab,const int* base,const int* counts,const int* order,const unsigned short*h,const float*mx,signed char*q,float*sc,unsigned short*scratch,unsigned short*out,int m,mcStream_t st){gate_quant<<<6*m,256,0,st>>>(h,mx,q,sc,288);grouped_dot<5120,288,false,true><<<dim3(80,(6*m+15)/16+384),256,0,st>>>(slab,base,counts,order,(unsigned*)q,(int*)scratch,sc);combine6<<<20*m,256,0,st>>>(scratch,out,5120*m);return mcGetLastError();}

// Cold transform to MFMA lane order. No unpack or row-strided weight loads in hot loop.
namespace {
template<int N,int K,int OFF>__global__ void reorder(const char* slab,unsigned* out){int e=blockIdx.y;int j=blockIdx.x*256+threadIdx.x;if(j>=N*K/4)return;int lane=j%64,word=(j/64)%(K/16)*4+lane/16,col=j/(K*4)*16+lane%16;const unsigned* w=(const unsigned*)(slab+(long long)e*stride+OFF);unsigned v=(w[(col/2)*(K/4)+word]>>(4*(col%2)))&0x0f0f0f0fu;out[(long long)e*N*(K/4)+j]=v|((v&0x08080808u)*30u);}
template<int N,int K,bool UP>__global__ void packed_dot(const unsigned* w,const int* b,const int* counts,const int* ord,const unsigned*x,int*y){int tile=blockIdx.y,e=0,hi=384;while(e+1<hi){int t=(hi+e)/2;if(b[t]/16+t<=tile)e=t;else hi=t;}int first=16*(tile-b[e]/16-e),rem=counts[e]-first;if(rem<=0)return;int lane=threadIdx.x%64,row=lane%16,col=blockIdx.x*64+threadIdx.x/64*16;if(col>=N)return;int slot=row<rem?ord[b[e]+first+row]:0;const unsigned* a=w+((long long)e*N+col)*(K/4)+lane;const unsigned*v=x+(UP?slot/6:slot)*(K/4)+lane/16;accumulator4 z={};
#pragma unroll 4
for(int i=0;i<K/16;i++)z=__builtin_mxc_mma_16x16x16i8((int)a[i*64],(int)v[i*4],z);if(row<rem){int j=slot*N+col+4*(lane/16);for(int k=0;k<4;k++)y[j+k]=z[k];}}
}
extern "C" int ljq_prepack(const char*slab,unsigned*up,unsigned*down,int experts,mcStream_t s){if(experts<1||experts>384)return -1;reorder<576,5120,0><<<dim3(2880,experts),256,0,s>>>(slab,up);reorder<5120,288,1474560><<<dim3(1440,experts),256,0,s>>>(slab,down);return mcGetLastError();}
extern "C" int ljq_packed_up(const unsigned*w,const char*sl,const int* ids,const int*b,const int*c,const int*ord,const unsigned*x,const float*sc,const float*prob,int*dot,unsigned short*h,float*mx,int m,mcStream_t s){packed_dot<576,5120,true><<<dim3(9,(6*m+15)/16+384),256,0,s>>>(w,b,c,ord,x,dot);slot_gate<<<6*m,256,0,s>>>(sl,ids,stride,dot,sc,prob,h,mx,288);return mcGetLastError();}
extern "C" int ljq_packed_down(const unsigned*w,const char*sl,const int*ids,const int*b,const int*c,const int*ord,const unsigned short*h,const float*mx,signed char*q,float*sc,int*dot,unsigned short*out,int m,mcStream_t s){gate_quant<<<6*m,256,0,s>>>(h,mx,q,sc,288);packed_dot<5120,288,false><<<dim3(80,(6*m+15)/16+384),256,0,s>>>(w,b,c,ord,(unsigned*)q,dot);emit<<<dim3(20,m),256,0,s>>>(sl,ids,stride,dot,sc,out);return mcGetLastError();}
extern "C" int ljq_two_up(const char* slab,const int* ids,const int* base,const int* counts,const int* order,const unsigned*x,const float*scale,const float*prob,int*dot,unsigned short*h,float*mx,int m,mcStream_t st){
    two_dot<576,5120,true><<<dim3(9,(6*m+31)/32+384),256,0,st>>>(slab,base,counts,order,x,dot);
    slot_gate<<<6*m,256,0,st>>>(slab,ids,stride,dot,scale,prob,h,mx,288);return mcGetLastError();}
extern "C" int ljq_two_down(const char* slab,const int* ids,const int* base,const int* counts,const int* order,const unsigned short*h,const float*mx,signed char*q,float*sc,int*dot,unsigned short*out,int m,mcStream_t st){
    gate_quant<<<6*m,256,0,st>>>(h,mx,q,sc,288);
    two_dot<5120,288,false><<<dim3(80,(6*m+31)/32+384),256,0,st>>>(slab,base,counts,order,(unsigned*)q,dot);
    emit<<<dim3(20,m),256,0,st>>>(slab,ids,stride,dot,sc,out);return mcGetLastError();}


namespace {
template<int N,int K,bool UP>__global__ void scatter_dot(const unsigned* w,const int* b,const int* counts,const int* ord,const unsigned*x,unsigned short*y,const float*sc,const char*sl){int tile=blockIdx.y,e=0,hi=384;while(e+1<hi){int t=(hi+e)/2;if(b[t]/16+t<=tile)e=t;else hi=t;}int first=16*(tile-b[e]/16-e),rem=counts[e]-first;if(rem<=0)return;int lane=threadIdx.x%64,row=lane%16,col=blockIdx.x*64+threadIdx.x/64*16;if(col>=N)return;int slot=row<rem?ord[b[e]+first+row]:0;const unsigned* a=w+((long long)e*N+col)*(K/4)+lane;const unsigned*v=x+(UP?slot/6:slot)*(K/4)+lane/16;accumulator4 z={};
#pragma unroll 4
for(int i=0;i<K/16;i++)z=__builtin_mxc_mma_16x16x16i8((int)a[i*64],(int)v[i*4],z);__shared__ unsigned short tmp[16][64];int cc=threadIdx.x/64*16+4*(lane/16);if(row<rem){const float*ch=(const float*)(sl+(long long)e*stride+2214144)+blockIdx.x*64+cc;for(int k=0;k<4;k++){float v=rb(__half2float(__float2half_rn((z[k]*ch[k])*sc[slot])));tmp[row][cc+k]=__float_as_uint(v)>>16;}}__syncthreads();int rr=threadIdx.x/16,kk=(threadIdx.x%16)*4;if(rr<rem){int ss=ord[b[e]+first+rr];using V=unsigned short __attribute__((ext_vector_type(4)));*(V*)(y+ss*N+blockIdx.x*64+kk)=*(V*)&tmp[rr][kk];}}
}
extern "C" int ljq_scatter_down(const unsigned*w,const char*sl,const int*b,const int*c,const int*ord,const unsigned short*h,const float*mx,signed char*q,float*sc,unsigned short*tmp,unsigned short*out,int m,mcStream_t s){gate_quant<<<6*m,256,0,s>>>(h,mx,q,sc,288);scatter_dot<5120,288,false><<<dim3(80,(6*m+15)/16+384),256,0,s>>>(w,b,c,ord,(unsigned*)q,tmp,sc,sl);combine6<<<20*m,256,0,s>>>(tmp,out,m*5120);return mcGetLastError();}

namespace {
template<int N,int K,bool Up,bool Dequant=false>
__global__ void sw_up(const char* slab,const int* base,const int* counts,
                            const int* order,const unsigned* x,int* y,const float* scales=nullptr){
    int tile=blockIdx.x, lo=0, hi=384;
    while(lo+1<hi){int mid=(lo+hi)/2;if(base[mid]/16+mid<=tile)lo=mid;else hi=mid;}
    int first=16*(tile-base[lo]/16-lo), remain=counts[lo]-first;
    if(remain<=0)return;
    int lane=threadIdx.x%64, row=lane%16, col=blockIdx.y*64+(threadIdx.x/64)*16+row;
    if(col-row>=N)return; // entire wave outside N
    int slot=row<remain?order[base[lo]+first+row]:0;
    const unsigned* a=reinterpret_cast<const unsigned*>(slab+(long long)lo*stride+(Up?0:1474560))+(col/2)*(K/4);
    const unsigned* b=x+(Up?slot/6:slot)*(K/4);
    accumulator4 c={0,0,0,0};
    if constexpr(Up || K%64==0){
        using u4=unsigned __attribute__((ext_vector_type(4)));
        for(int k=4*(lane/16);k<K/4;k+=16){
            u4 av=*reinterpret_cast<const u4*>(a+k),bv=*reinterpret_cast<const u4*>(b+k);
            #pragma unroll
            for(int j=0;j<4;j++){unsigned v=(av[j]>>(4*(col%2)))&0x0f0f0f0fu;v|=(v&0x08080808u)*30u;c=__builtin_mxc_mma_16x16x16i8((int)v,(int)bv[j],c);}
        }
    }else{
    for(int k=lane/16;k<K/4;k+=4){
        unsigned v=(a[k]>>(4*(col%2)))&0x0f0f0f0fu;
        // Separate bytes: expand sign bit to the high nibble, without borrowing across lanes.
        v|=(v&0x08080808u)*30u;
        c=__builtin_mxc_mma_16x16x16i8((int)v,(int)b[k],c);
    }
    }
    if(row<remain){int n=col-row+4*(lane/16);if constexpr(Dequant){const float* ch=(const float*)(slab+(long long)lo*stride+2214144);for(int j=0;j<4;j++){float v=__half2float(__float2half_rn((c[j]*ch[n+j])*scales[slot]));unsigned u=__float_as_uint(v);((unsigned short*)y)[slot*N+n+j]=(u+32767+((u>>16)&1))>>16;}}else for(int j=0;j<4;j++)y[slot*N+n+j]=c[j];}
}
template<int N,int K,bool UP>__global__ void sw_down(const unsigned* w,const int* b,const int* counts,const int* ord,const unsigned*x,int*y){int tile=blockIdx.x,e=0,hi=384;while(e+1<hi){int t=(hi+e)/2;if(b[t]/16+t<=tile)e=t;else hi=t;}int first=16*(tile-b[e]/16-e),rem=counts[e]-first;if(rem<=0)return;int lane=threadIdx.x%64,row=lane%16,col=blockIdx.y*64+threadIdx.x/64*16;if(col>=N)return;int slot=row<rem?ord[b[e]+first+row]:0;const unsigned* a=w+((long long)e*N+col)*(K/4)+lane;const unsigned*v=x+(UP?slot/6:slot)*(K/4)+lane/16;accumulator4 z={};
#pragma unroll 4
for(int i=0;i<K/16;i++)z=__builtin_mxc_mma_16x16x16i8((int)a[i*64],(int)v[i*4],z);if(row<rem){int j=slot*N+col+4*(lane/16);for(int k=0;k<4;k++)y[j+k]=z[k];}}
}

extern "C" int ljq_sw_up(const char* slab,const int* ids,const int* base,const int* counts,const int* order,const unsigned*x,const float*scale,const float*prob,int*dot,unsigned short*h,float*mx,int m,mcStream_t st){
    sw_up<576,5120,true><<<dim3((6*m+15)/16+384,9),256,0,st>>>(slab,base,counts,order,x,dot);
    slot_gate<<<6*m,256,0,st>>>(slab,ids,stride,dot,scale,prob,h,mx,288);return mcGetLastError();}

extern "C" int ljq_sw_down(const unsigned*w,const char*sl,const int*ids,const int*b,const int*c,const int*ord,const unsigned short*h,const float*mx,signed char*q,float*sc,int*dot,unsigned short*out,int m,mcStream_t s){gate_quant<<<6*m,256,0,s>>>(h,mx,q,sc,288);sw_down<5120,288,false><<<dim3((6*m+15)/16+384,80),256,0,s>>>(w,b,c,ord,(unsigned*)q,dot);emit<<<dim3(20,m),256,0,s>>>(sl,ids,stride,dot,sc,out);return mcGetLastError();}
namespace {
template<int N,int K,bool Up,bool Dequant=false>
__global__ void vector_up(const unsigned* packed,const char* slab,const int* base,const int* counts,
                            const int* order,const unsigned* x,int* y,const float* scales=nullptr){
    int tile=blockIdx.y, lo=0, hi=384;
    while(lo+1<hi){int mid=(lo+hi)/2;if(base[mid]/16+mid<=tile)lo=mid;else hi=mid;}
    int first=16*(tile-base[lo]/16-lo), remain=counts[lo]-first;
    if(remain<=0)return;
    int lane=threadIdx.x%64, row=lane%16, col=blockIdx.x*64+(threadIdx.x/64)*16+row;
    if(col-row>=N)return; // entire wave outside N
    int slot=row<remain?order[base[lo]+first+row]:0;
    const unsigned* a=reinterpret_cast<const unsigned*>(slab+(long long)lo*stride+(Up?0:1474560))+(col/2)*(K/4);
    const unsigned* b=x+(Up?slot/6:slot)*(K/4);
    accumulator4 c={0,0,0,0};
    if constexpr(Up || K%64==0){
        using u4=unsigned __attribute__((ext_vector_type(4)));
        for(int k=4*(lane/16);k<K/4;k+=16){
            u4 av=*reinterpret_cast<const u4*>(packed+(long long)lo*N*K/8+(((col/16)*(K/64)+(k/16))*32+lane/16*8+(col%16)/2)*4),bv=*reinterpret_cast<const u4*>(b+k);
            #pragma unroll
            for(int j=0;j<4;j++){unsigned v=(av[j]>>(4*(col%2)))&0x0f0f0f0fu;v|=(v&0x08080808u)*30u;c=__builtin_mxc_mma_16x16x16i8((int)v,(int)bv[j],c);}
        }
    }else{
    for(int k=lane/16;k<K/4;k+=4){
        unsigned v=(a[k]>>(4*(col%2)))&0x0f0f0f0fu;
        // Separate bytes: expand sign bit to the high nibble, without borrowing across lanes.
        v|=(v&0x08080808u)*30u;
        c=__builtin_mxc_mma_16x16x16i8((int)v,(int)b[k],c);
    }
    }
    if(row<remain){int n=col-row+4*(lane/16);if constexpr(Dequant){const float* ch=(const float*)(slab+(long long)lo*stride+2214144);for(int j=0;j<4;j++){float v=__half2float(__float2half_rn((c[j]*ch[n+j])*scales[slot]));unsigned u=__float_as_uint(v);((unsigned short*)y)[slot*N+n+j]=(u+32767+((u>>16)&1))>>16;}}else for(int j=0;j<4;j++)y[slot*N+n+j]=c[j];}
}
__global__ void vector_pack(const char*sl,unsigned*out){int e=blockIdx.y,j=blockIdx.x*256+threadIdx.x;if(j>=576*5120/8)return;int ch=j/4%8+(j/(128*80))*8,k=j%4+j/32%4*4+j/128%80*16;out[(long long)e*576*5120/8+j]=((const unsigned*)(sl+(long long)e*stride))[ch*1280+k];}}
extern "C" int ljq_vector_pack(const char*sl,unsigned*out,mcStream_t st){vector_pack<<<dim3(576*5120/8/256,384),256,0,st>>>(sl,out);return mcGetLastError();}
extern "C" int ljq_vector_up(const unsigned*pk,const char*sl,const int*ids,const int*base,const int*counts,const int*order,const unsigned*x,const float*sc,const float*p,int*dot,unsigned short*h,float*mx,int m,mcStream_t st){vector_up<576,5120,true><<<dim3(9,(6*m+15)/16+384),256,0,st>>>(pk,sl,base,counts,order,x,dot);slot_gate<<<6*m,256,0,st>>>(sl,ids,stride,dot,sc,p,h,mx,288);return mcGetLastError();}
