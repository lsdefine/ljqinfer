#pragma once
#include <mcr/mc_runtime.h>
#include <mccl.h>
struct GemmPlan; struct SwaPlan;
extern "C" {
// mode i8: 0=BF16, 1=INT8->I32, 2=BF16->F32 (HC logits only).
// Build on the owning device. Destroy only after all using streams finish.
int ljq_gemm_plan(GemmPlan**,int m,int n,int k,int i8,size_t workspace_bytes);
void ljq_gemm_close(GemmPlan*);
int ljq_gemm(GemmPlan*,const void* w,const void* x,void* out,void* workspace,mcStream_t);
// KV = contiguous [up to 127 history rows | m current rows], D512 MQA.
int ljq_swa_plan(SwaPlan**,int m,int kv_rows,void* q,void* kv,unsigned short* out,float* lse);
void ljq_swa_close(SwaPlan*);
int ljq_swa(SwaPlan*,const float* sink,mcStream_t);
int ljq_sum(const void*,void*,size_t,mcclComm_t,mcStream_t);
int ljq_group_up(const char* slab,const int* ids,const int* base,const int* counts,const int* order,const unsigned*x,const float*scale,const float*prob,int*dot,unsigned short*h,float*mx,int m,mcStream_t st);
int ljq_group_down(const char* slab,const int* ids,const int* base,const int* counts,const int* order,const unsigned short*h,const float*mx,signed char*q,float*sc,int*dot,unsigned short*out,int m,mcStream_t st);
int ljq_route384(const unsigned short* logits,const float* bias,int* ids,float* p,int* counts,int* tiles,int* order,int m,mcStream_t st);
int ljq_quant(const unsigned short* x,signed char* q,float* scales,int m,int k,mcStream_t s);
int ljq_scale(const int* dot,const float* row,const float* ch,unsigned short* out,int m,int n,mcStream_t s);
int ljq_rms(unsigned short*x,const unsigned short*w,int m,int k,mcStream_t s);
int ljq_rope(unsigned short*x,int m,int heads,int start,int inv,mcStream_t s);
int ljq_qdq(unsigned short*x,int m,mcStream_t s);
int ljq_hc(const unsigned short*h,const float*pre,const float*sc,const float*base,float*z,unsigned short*x,int m,mcStream_t s);
int ljq_finish(const unsigned short*h,const unsigned short*y,const float*z,unsigned short*out,float*pre,int m,mcStream_t s);
int ljq_swiglu(unsigned short*,const unsigned short*,int n,mcStream_t);
int ljq_add(unsigned short*,const unsigned short*,int n,mcStream_t);
int ljq_append(const unsigned short*,unsigned short*,int m,int pos,int cap,mcStream_t);
int ljq_sparse(const unsigned short*q,const unsigned short*kv,const unsigned short*ring,const float*sink,const unsigned short*bank,const int*tab,const int*ids,unsigned short*y,int start,int ratio,int m,int n,int page,mcStream_t st);
int ljq_index(const unsigned short*q,const unsigned short*w,const unsigned short*bank,const int*tab,int*ids,int start,int ratio,int m,int n,int page,mcStream_t st);
int ljq_engram_prefetch(const signed char*,const unsigned char*,const int*,unsigned short*,int,mcStream_t);
int ljq_sum_fp32(unsigned short*,float*,int,mcclComm_t,mcStream_t);
int ljq_down_bf16(const char*,const int*,const int*,const int*,const unsigned short*,const float*,signed char*,float*,unsigned short*,unsigned short*,int,mcStream_t);
int ljq_prepack(const char*,unsigned*,unsigned*,int,mcStream_t);
int ljq_packed_up(const unsigned*,const char* slab,const int* ids,const int* base,const int* counts,const int* order,const unsigned*x,const float*scale,const float*prob,int*dot,unsigned short*h,float*mx,int m,mcStream_t st);
int ljq_packed_down(const unsigned*,const char* slab,const int* ids,const int* base,const int* counts,const int* order,const unsigned short*h,const float*mx,signed char*q,float*sc,int*dot,unsigned short*out,int m,mcStream_t st);
int ljq_two_up(const char* slab,const int* ids,const int* base,const int* counts,const int* order,const unsigned*x,const float*scale,const float*prob,int*dot,unsigned short*h,float*mx,int m,mcStream_t st);
int ljq_two_down(const char* slab,const int* ids,const int* base,const int* counts,const int* order,const unsigned short*h,const float*mx,signed char*q,float*sc,int*dot,unsigned short*out,int m,mcStream_t st);
int ljq_index32(GemmPlan*,const unsigned short*,const unsigned short*,const unsigned short*,float*,float*,int*,int,int,int,int,void*,mcclComm_t,mcStream_t);
int ljq_decode_swa(const unsigned short*,const unsigned short*,const unsigned short*,const float*,unsigned short*,int,int,mcStream_t);
int ljq_table_rot(unsigned short*,const float*,int,int,int,int,int,mcStream_t);
int ljq_kv_prepare(const unsigned short*,const float*,const float*,unsigned short*,int,float,mcStream_t);
int ljq_scatter_down(const unsigned*,const char*,const int*,const int*,const int*,const unsigned short*,const float*,signed char*,float*,unsigned short*,unsigned short*,int,mcStream_t);

int ljq_sw_up(const char* slab,const int* ids,const int* base,const int* counts,const int* order,const unsigned*x,const float*scale,const float*prob,int*dot,unsigned short*h,float*mx,int m,mcStream_t st);
int ljq_sw_down(const unsigned*,const char* slab,const int* ids,const int* base,const int* counts,const int* order,const unsigned short*h,const float*mx,signed char*q,float*sc,int*dot,unsigned short*out,int m,mcStream_t st);
}

extern "C" {
int ljq_fold(const float*,const float*,float*,float*,float*,int,int,int,mcStream_t);
int ljq_fp4(const unsigned short*,unsigned short*,int,int,mcStream_t);
int ljq_freqs(const float*,const long long*,float*,int,int,mcStream_t);
}

extern "C" int ljq_pairbf(const unsigned short*,const unsigned short*,unsigned short*,int,mcStream_t);

extern "C" int ljq_index32_events(GemmPlan*,const unsigned short*,const unsigned short*,const unsigned short*,float*,float*,int*,int,int,int,int,void*,mcclComm_t,mcStream_t,mcEvent_t*);

extern "C" int ljq_vector_pack(const char*,unsigned*,mcStream_t);
extern "C" int ljq_vector_up(const unsigned*,const char*,const int*,const int*,const int*,const int*,const unsigned*,const float*,const float*,int*,unsigned short*,float*,int,mcStream_t);

extern "C" int ljq_sparse_one(const unsigned short*q,const unsigned short*kv,const unsigned short*ring,const float*sink,const unsigned short*bank,const int*tab,const int*ids,unsigned short*y,int start,int ratio,int m,int n,int page,mcStream_t st);

extern "C" int ljq_sparse_wave(const unsigned short*q,const unsigned short*kv,const unsigned short*ring,const float*sink,const unsigned short*bank,const int*tab,const int*ids,unsigned short*y,int start,int ratio,int m,int n,int page,mcStream_t st);

extern "C" int ljq_sparse_split(const unsigned short*q,const unsigned short*kv,const unsigned short*ring,const float*sink,const unsigned short*bank,const int*tab,const int*ids,unsigned short*y,int start,int ratio,int m,int n,int page,float*,mcStream_t st);
