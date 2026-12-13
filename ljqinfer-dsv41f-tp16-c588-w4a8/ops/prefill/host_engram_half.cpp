// Optional host-only backend: c++ -O3 -shared -fPIC ops/prefill/host_engram_half.cpp -o build/libengram_half14.so
#include <cstdint>
#include <cstring>
#include <cmath>
extern "C" int gather_half(const int8_t*w,const void*sc,const int64_t*id,uint16_t*out,int64_t rows,int count,int side,int u8){
 if(side<0||side>1||count<0)return -1;
 float lut[256];if(u8)for(int i=0;i<256;i++)lut[i]=i==255?NAN:std::ldexp(1.f,i-127);
 for(int i=0;i<count;i++){auto n=id[i];if(n<0||n>=rows)return -2;
 for(int g=0;g<4;g++){auto ix=n*8+side*4+g;float s=u8?lut[((const uint8_t*)sc)[ix]]:((const float*)sc)[ix];
 for(int j=0;j<32;j++){float x=w[ix*32+j]*s;uint32_t b;memcpy(&b,&x,4);out[i*128+g*32+j]=std::isnan(x)?0xffff:((b+0x7fff+((b>>16)&1))>>16);}}}return 0;}
