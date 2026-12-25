// Optional host-only backend: c++ -O3 -shared -fPIC ops/prefill/host_engram_half.cpp -o build/libengram_half14.so
#include <cstdint>
#include <cstring>
#include <cmath>
#include <mutex>

static inline uint16_t f32_to_bf16(float x){
 if(std::isnan(x))return 0x7fc0;
 uint32_t b;memcpy(&b,&x,4);
 return (uint16_t)((b+0x7fffu+((b>>16)&1u))>>16);
}

static inline void init_e8m0_lut(float lut[256]){
 for(int i=0;i<256;i++)lut[i]=i==255?NAN:std::ldexp(1.f,i-127);
}

static inline void init_e4m3fn_lut(float lut[256]){
 for(int i=0;i<256;i++){
  int s=(i>>7)&1,e=(i>>3)&0xf,m=i&7;
  float v;
  if(e==15&&m==7)v=NAN;
  else if(e==0)v=std::ldexp((float)m,-9);
  else v=std::ldexp(1.f+m*0.125f,e-7);
  lut[i]=s?-v:v;
 }
}

struct Fp8Tables {
 float wlut[256];
 uint16_t bf16_2d[256][256];
 Fp8Tables() {
  float slut[256];
  init_e8m0_lut(slut);
  init_e4m3fn_lut(wlut);
  for(int sc=0;sc<256;sc++){
   float s=slut[sc];
   for(int w=0;w<256;w++){
    bf16_2d[sc][w]=f32_to_bf16(wlut[w]*s);
   }
  }
 }
};

static const Fp8Tables& fp8_tables() {
 static const Fp8Tables tbl;
 return tbl;
}

extern "C" int gather_half(const int8_t*w,const void*sc,const int64_t*id,uint16_t*out,int64_t rows,int count,int side,int u8){
 if(side<0||side>1||count<0)return -1;
 float lut[256];if(u8)init_e8m0_lut(lut);
 for(int i=0;i<count;i++){auto n=id[i];if(n<0||n>=rows)return -2;
 for(int g=0;g<4;g++){auto ix=n*8+side*4+g;float s=u8?lut[((const uint8_t*)sc)[ix]]:((const float*)sc)[ix];
 for(int j=0;j<32;j++){float x=w[ix*32+j]*s;uint32_t b;memcpy(&b,&x,4);out[i*128+g*32+j]=std::isnan(x)?0xffff:((b+0x7fff+((b>>16)&1))>>16);}}}return 0;
}

extern "C" int gather_half_fp8(const uint8_t*w,const void*sc,const int64_t*id,uint16_t*out,int64_t rows,int count,int side,int u8){
 if(side<0||side>1||count<0)return -1;
 const auto& tbl=fp8_tables();
 if(u8){
  const uint8_t* scu=(const uint8_t*)sc;
  for(int i=0;i<count;i++){
   auto n=id[i];if(n<0||n>=rows)return -2;
   uint16_t* dst=out+(size_t)i*128;
   for(int g=0;g<4;g++){
    auto ix=n*8+side*4+g;
    const uint16_t* row=tbl.bf16_2d[scu[ix]];
    const uint8_t* src=w+(size_t)ix*32;
    uint16_t* dg=dst+g*32;
    for(int j=0;j<32;j++)dg[j]=row[src[j]];
   }
  }
  return 0;
 }
 const float* scf=(const float*)sc;
 for(int i=0;i<count;i++){
  auto n=id[i];if(n<0||n>=rows)return -2;
  uint16_t* dst=out+(size_t)i*128;
  for(int g=0;g<4;g++){
   auto ix=n*8+side*4+g;
   float s=scf[ix];
   const uint8_t* src=w+(size_t)ix*32;
   uint16_t* dg=dst+g*32;
   for(int j=0;j<32;j++)dg[j]=f32_to_bf16(tbl.wlut[src[j]]*s);
  }
 }
 return 0;
}
