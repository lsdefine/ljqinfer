#include <algorithm>
#include <mcr/mc_runtime.h>
#include <mcblas/mcblasLt.h>
#include <flash_attn/flash_attn.h>
#include <mccl.h>
#include <new>
#include <initializer_list>
#include "../prefill/bf16_sink.hpp"
#include "ops.h"

struct GemmPlan {
    mcblasLtHandle_t h{}; mcblasLtMatmulDesc_t d{};
    mcblasLtMatrixLayout_t A{},B{},C{}; mcblasLtMatmulPreference_t pref{};
    mcblasLtMatmulHeuristicResult_t alg{}; bool i8,fp32out; size_t ws; int rows,tile,n,k;
    ~GemmPlan(){if(pref)mcblasLtMatmulPreferenceDestroy(pref); if(C)mcblasLtMatrixLayoutDestroy(C);
        if(B)mcblasLtMatrixLayoutDestroy(B); if(A)mcblasLtMatrixLayoutDestroy(A);
        if(d)mcblasLtMatmulDescDestroy(d); if(h)mcblasLtDestroy(h);}
};
extern "C" int ljq_gemm_plan(GemmPlan** out,int m,int n,int k,int i8,size_t ws){
    if(!out)return -1; *out=nullptr; if(m<1||n<1||k<1||(i8<0||i8>2))return -1;
    auto p=new(std::nothrow) GemmPlan{}; if(!p)return -2;
    p->rows=m; p->tile=(m%2048==0?2048:m);p->n=n;p->k=k;
    p->i8=i8==1;p->fp32out=i8==2;p->ws=ws; auto dt=p->i8?MACA_R_8I:MACA_R_16BF; mcblasOperation_t trans=MCBLAS_OP_T;
#define LT(x) do{auto rc=(x);if(rc){delete p;return rc;}}while(0)
    LT(mcblasLtCreate(&p->h));LT(mcblasLtMatmulDescCreate(&p->d,p->i8?MCBLAS_COMPUTE_32I:MCBLAS_COMPUTE_32F,p->i8?MACA_R_32I:MACA_R_32F));
    LT(mcblasLtMatmulDescSetAttribute(p->d,MCBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
    LT(mcblasLtMatrixLayoutCreate(&p->A,dt,k,n,k));LT(mcblasLtMatrixLayoutCreate(&p->B,dt,k,p->tile,k));
    LT(mcblasLtMatrixLayoutCreate(&p->C,p->i8?MACA_R_32I:(p->fp32out?MACA_R_32F:dt),n,p->tile,n));LT(mcblasLtMatmulPreferenceCreate(&p->pref));
    LT(mcblasLtMatmulPreferenceSetAttribute(p->pref,MCBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&ws,sizeof(ws)));
    int count=0;LT(mcblasLtMatmulAlgoGetHeuristic(p->h,p->d,p->A,p->B,p->C,p->C,p->pref,1,&p->alg,&count));
    if(!count||p->alg.state!=MCBLAS_STATUS_SUCCESS){delete p;return -3;} *out=p;return 0;
}
extern "C" void ljq_gemm_close(GemmPlan* p){delete p;}
extern "C" int ljq_gemm(GemmPlan* p,const void* w,const void* x,void* y,void* ws,mcStream_t stream){
    int ia=1,ib=0;float fa=1,fb=0;for(int r=0;r<p->rows;r+=p->tile){
        auto xr=(const char*)x+size_t(r)*p->k*(p->i8?1:2);auto yr=(char*)y+size_t(r)*p->n*((p->i8||p->fp32out)?4:2);
        int rc=mcblasLtMatmul(p->h,p->d,p->i8?(void*)&ia:(void*)&fa,w,p->A,xr,p->B,
        p->i8?(void*)&ib:(void*)&fb,yr,p->C,yr,p->C,&p->alg.algo,ws,p->ws,stream); if(rc)return rc;} return 0;
}
struct SwaTile { Tensor_t q{},kv{},o{},lse{}; int m,k; unsigned short* out;float* logz;
    ~SwaTile(){for(auto t:{q,kv,o,lse})if(t)release_tensor(t);} };
struct SwaPlan {int count;SwaTile* tiles;~SwaPlan(){delete[] tiles;}};
extern "C" int ljq_swa_plan(SwaPlan** plan,int m,int k,void* q,void* kv,unsigned short* o,float* z){
    if(!plan)return -1;*plan=nullptr;if(m<1||k<m||k-m>127||!q||!kv||!o||!z)return -1;
    auto p=new(std::nothrow) SwaPlan{};if(!p)return -2;int step=2048;p->count=(m+step-1)/step;
    p->tiles=new(std::nothrow) SwaTile[p->count]{};if(!p->tiles){delete p;return -2;}
    for(int t=0;t<p->count;t++){int row=t*step,cur=std::min(step,m-row),hist=std::min(127,k-m+row);auto& a=p->tiles[t];
        a.m=cur;a.k=cur+hist;a.out=o+size_t(row)*4096;a.logz=z+size_t(row)*8;
        a.q=make_contiguous_tensor4d((unsigned short*)q+size_t(row)*4096,MCFLASHATTN_DATATYPE_BF16,1,cur,8,512);
        a.kv=make_contiguous_tensor4d((unsigned short*)kv+size_t(k-m+row-hist)*512,MCFLASHATTN_DATATYPE_BF16,1,a.k,1,512);
        a.o=make_contiguous_tensor4d(a.out,MCFLASHATTN_DATATYPE_BF16,1,cur,8,512);
        a.lse=make_contiguous_tensor3d(a.logz,MCFLASHATTN_DATATYPE_FP32,1,8,cur);
        if(!a.q||!a.kv||!a.o||!a.lse){delete p;return -2;}}
    *plan=p;return 0;}
extern "C" void ljq_swa_close(SwaPlan* p){delete p;}
extern "C" int ljq_swa(SwaPlan* p,const float* sink,mcStream_t s){for(int i=0;i<p->count;i++){auto& a=p->tiles[i];int rc=mha_fwd(1,a.m,8,a.k,1,512,a.q,a.kv,a.kv,a.o,nullptr,nullptr,a.lse,nullptr,nullptr,0,0.044194173824f,true,127,0,s);if(rc)return rc;
    ljq::sink512<<<dim3(a.m,8),512,0,s>>>(a.out,a.logz,sink,a.m,8);rc=mcGetLastError();if(rc)return rc;}return 0;}
extern "C" int ljq_sum(const void* in,void* out,size_t count,mcclComm_t comm,mcStream_t s){return mcclAllReduce(in,out,count,mcclBfloat16,mcclSum,comm,s);}

namespace {template<bool ToFloat> __global__ void cvt(unsigned short*b,float*f,int n){int j=blockIdx.x*256+threadIdx.x;if(j<n){if constexpr(ToFloat)f[j]=__uint_as_float(unsigned(b[j])<<16);else{unsigned u=__float_as_uint(f[j]);b[j]=(u+32767+((u>>16)&1))>>16;}}}}
extern "C" int ljq_sum_fp32(unsigned short*b,float*f,int n,mcclComm_t comm,mcStream_t s){cvt<true><<<(n+255)/256,256,0,s>>>(b,f,n);int rc=mcclAllReduce(f,f,n,mcclFloat,mcclSum,comm,s);if(rc)return rc;cvt<false><<<(n+255)/256,256,0,s>>>(b,f,n);return mcGetLastError();}
