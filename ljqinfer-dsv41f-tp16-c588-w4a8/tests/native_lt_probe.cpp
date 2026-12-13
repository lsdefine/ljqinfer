// Single-device q_a projection. No quant/dequant epilogue in these timings.
#include "../runtime/device.hpp"
#include <mcblas/mcblasLt.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#define LT(call) do { auto st=(call); if(st!=MCBLAS_STATUS_SUCCESS){std::fprintf(stderr,"line %d Lt status %d\n",__LINE__,int(st));return 2;} }while(0)
int main(int argc,char** argv){
    if(argc!=3) return 1;
    const int m=std::atoi(argv[1]), n=1280,k=5120; const bool i8=std::string(argv[2])=="i8";
    if((m!=8192 && m!=12288)||(!i8 && std::string(argv[2])!="bf16")) return 1;
    using namespace ljq; Stream stream; size_t ws=32u<<20;
    Arena arena(size_t(k)*(m+n)*2+size_t(m)*n*4+ws+1024);
    auto type=i8?Type::i8:Type::bf16; auto a=arena.cut(type,k*n), b=arena.cut(type,k*m), c=arena.cut(i8?Type::i32:type,m*n), work=arena.cut(Type::bytes,ws); arena.seal();
    std::vector<uint16_t> ones(std::max(a.bytes,b.bytes)/2,i8?0x0101:0x3f80);
    for(auto v:{a,b}) check(mcMemcpy(v.data,ones.data(),v.bytes,mcMemcpyHostToDevice));
    mcblasLtHandle_t h; mcblasLtMatmulDesc_t d; mcblasLtMatrixLayout_t A,B,C; mcblasLtMatmulPreference_t pref;
    LT(mcblasLtCreate(&h)); LT(mcblasLtMatmulDescCreate(&d,i8?MCBLAS_COMPUTE_32I:MCBLAS_COMPUTE_32F,i8?MACA_R_32I:MACA_R_32F));
    mcblasOperation_t trans=MCBLAS_OP_T; LT(mcblasLtMatmulDescSetAttribute(d,MCBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
    auto dt=i8?MACA_R_8I:MACA_R_16BF; LT(mcblasLtMatrixLayoutCreate(&A,dt,k,n,k)); LT(mcblasLtMatrixLayoutCreate(&B,dt,k,m,k)); LT(mcblasLtMatrixLayoutCreate(&C,i8?MACA_R_32I:dt,n,m,n));
    LT(mcblasLtMatmulPreferenceCreate(&pref)); LT(mcblasLtMatmulPreferenceSetAttribute(pref,MCBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&ws,sizeof(ws)));
    mcblasLtMatmulHeuristicResult_t alg{}; int count=0; LT(mcblasLtMatmulAlgoGetHeuristic(h,d,A,B,C,C,pref,1,&alg,&count)); if(!count||alg.state!=MCBLAS_STATUS_SUCCESS){std::fprintf(stderr,"no algorithm\n");return 2;}
    int32_t ia=1,ib=0;float fa=1,fb=0; const void* alpha=i8?(void*)&ia:(void*)&fa;const void* beta=i8?(void*)&ib:(void*)&fb;
    mcEvent_t start,end;check(mcEventCreate(&start));check(mcEventCreate(&end)); std::vector<float> ms;
    for(int j=0;j<12;++j){ check(mcEventRecord(start,stream.raw)); LT(mcblasLtMatmul(h,d,alpha,a.data,A,b.data,B,beta,c.data,C,c.data,C,&alg.algo,work.data,ws,stream.raw)); check(mcEventRecord(end,stream.raw)); check(mcEventSynchronize(end));float t;check(mcEventElapsedTime(&t,start,end));if(j>=3)ms.push_back(t); }
    std::vector<unsigned char> out(c.bytes); check(mcMemcpy(out.data(),c.data,c.bytes,mcMemcpyDeviceToHost)); for(size_t j=0;j<c.elements;++j){uint32_t val=0;size_t width=i8?4:2;std::memcpy(&val,out.data()+j*width,width);if(val!=(i8?5120u:0x45a0u)){std::fprintf(stderr,"wrong at %zu: %u\n",j,val);return 3;}}
    std::sort(ms.begin(),ms.end()); std::printf("%s M=%d N=%d K=%d min_ms=%.4f median_ms=%.4f max_ms=%.4f checked=%zu\n",argv[2],m,n,k,ms.front(),ms[4],ms.back(),c.elements);
    check(mcEventDestroy(end)); check(mcEventDestroy(start)); LT(mcblasLtMatmulPreferenceDestroy(pref)); LT(mcblasLtMatrixLayoutDestroy(C)); LT(mcblasLtMatrixLayoutDestroy(B)); LT(mcblasLtMatrixLayoutDestroy(A)); LT(mcblasLtMatmulDescDestroy(d)); LT(mcblasLtDestroy(h));
}
