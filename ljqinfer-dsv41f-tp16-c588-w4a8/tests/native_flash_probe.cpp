#include "../runtime/device.hpp"
#include <flash_attn/flash_attn.h>
#include "../ops/prefill/bf16_sink.hpp"
#include <cmath>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc,char**argv){
 if(argc!=3)return 1;int m=atoi(argv[1]),d=atoi(argv[2]),h=8;
 if((m!=8192&&m!=12288)||(d!=128&&d!=512))return 1;
 using namespace ljq;Stream s;Arena arena(size_t(m)*d*(h+1)*4+m*h*4+1024);
 auto q=arena.cut(Type::bf16,size_t(m)*h*d), kv=arena.cut(Type::bf16,size_t(m)*d),o=arena.cut(Type::bf16,q.elements),lse=arena.cut(Type::bytes,m*h*4),sink=arena.cut(Type::bytes,h*4);arena.seal();std::vector<float> bias(h);for(int i=0;i<h;i++)bias[i]=float(i-3);check(mcMemcpy(sink.data,bias.data(),sink.bytes,mcMemcpyHostToDevice));
 // q=0: output is the causal window mean of a square wave (0/1), LSE=log(window length).
 check(mcMemset(q.data,0,q.bytes));std::vector<uint16_t> ones(kv.elements,0x3f80);for(int row=0;row<m;row++) if((row/128)%2==0)std::fill_n(ones.data()+size_t(row)*d,d,0);check(mcMemcpy(kv.data,ones.data(),kv.bytes,mcMemcpyHostToDevice));
 auto ten=[&](View v,int heads){return make_contiguous_tensor4d(v.data,MCFLASHATTN_DATATYPE_BF16,1,m,heads,d);};
 auto Q=ten(q,h),K=ten(kv,1),O=ten(o,h),L=make_contiguous_tensor3d(lse.data,MCFLASHATTN_DATATYPE_FP32,1,h,m);
 mcEvent_t a,b;check(mcEventCreate(&a));check(mcEventCreate(&b));
 for(int j=0;j<4;j++){check(mcEventRecord(a,s.raw));int st=mha_fwd(1,m,h,m,1,d,Q,K,K,O,nullptr,nullptr,L,nullptr,nullptr,0,1/std::sqrt(float(d)),true,127,0,s.raw);
 std::printf("mha_fwd M=%d d=%d status=%d",m,d,st); if(st){puts("");return 2;}if(d==512){sink512<<<dim3(m,h),512,0,s.raw>>>((uint16_t*)o.data,(float*)lse.data,(float*)sink.data,m,h);check(mcGetLastError());}check(mcEventRecord(b,s.raw));check(mcEventSynchronize(b));float t;check(mcEventElapsedTime(&t,a,b));printf(" ms=%.4f\n",t);}
 std::vector<uint16_t> host(o.elements);check(mcMemcpy(host.data(),o.data,o.bytes,mcMemcpyDeviceToHost)); std::vector<float> logz(size_t(m)*h);check(mcMemcpy(logz.data(),lse.data,lse.bytes,mcMemcpyDeviceToHost));
 for(int row=0;row<m;row++){int count=0,len=std::min(128,row+1);for(int k=row-len+1;k<=row;k++)count+=(k/128)%2;
 for(int head=0;head<h;head++){float z=logz[head*m+row];if(!std::isfinite(z)||std::abs(z-std::log(float(len)))>1e-4){printf("LSE mismatch row=%d got=%f expected=%f\n",row,z,std::log(float(len)));return 3;}
 for(int col=0;col<d;col++){uint32_t bits=uint32_t(host[(size_t(row)*h+head)*d+col])<<16;float v;std::memcpy(&v,&bits,4);if(!std::isfinite(v)||std::abs(v-float(count)/(len+(d==512?std::exp(bias[head]):0.f)))>0.004){printf("window mismatch row=%d got=%f expected=%f\n",row,v,float(count)/(len+(d==512?std::exp(bias[head]):0.f)));return 3;}}}}
 puts("causal-window output, per-head sink (D512), and LSE checked");for(auto t:{Q,K,O,L})release_tensor(t);check(mcEventDestroy(a));check(mcEventDestroy(b));
}
