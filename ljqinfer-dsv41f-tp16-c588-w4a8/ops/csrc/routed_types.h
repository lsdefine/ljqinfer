#pragma once
using U = unsigned short;
using I4 = int __attribute__((ext_vector_type(4)));
using Q = unsigned;
using Q2 = Q __attribute__((ext_vector_type(2)));
using U8 = U __attribute__((ext_vector_type(8)));
using C8 = signed char __attribute__((ext_vector_type(8)));
using U4 = U __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float fb(U h){return __uint_as_float((unsigned)h<<16);}
__device__ __forceinline__ U bf(float f){unsigned u=__float_as_uint(f);return (U)((u+0x7fffu+((u>>16)&1u))>>16);}
