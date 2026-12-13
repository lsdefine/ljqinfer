// One 64-lane wave reduces two output channels directly from checkpoint bytes.
// W[rows/2,K] (signed int4 low/high), X[K] int8, output[rows] int32.
__global__ void routed_dot(const unsigned char* w,const signed char* x,int* y,int K) {
 int lane=threadIdx.x%64, p=blockIdx.x*4+threadIdx.x/64;
 int a=0,b=0;
 for(int k=lane;k<K;k+=64){unsigned z=w[p*K+k];int v=x[k];
   a+=((int)(z&7)-(int)(z&8))*v; b+=((int)((z>>4)&7)-(int)((z>>4)&8))*v;}
 for(int s=32;s;s/=2){a+=__shfl_down_sync(~0ULL,a,s,64);b+=__shfl_down_sync(~0ULL,b,s,64);}
 if(!lane){y[2*p]=a;y[2*p+1]=b;}
}

// One workgroup per packed output pair. Each lane reads 4 consecutive bytes;
// split K across four waves; lane zero combines the four partials on-chip.
__global__ void routed_dot4(const unsigned* w,const unsigned* x,int* y,int K){
 int t=threadIdx.x, p=blockIdx.x, a=0,b=0;
 x += blockIdx.y*(K/4); y += blockIdx.y*(2*gridDim.x);
 for(int k=t;k<K/4;k+=256){unsigned z=w[p*(K/4)+k],v=x[k];
 #pragma unroll
 for(int j=0;j<4;j++){int u=(signed char)(v>>(8*j));unsigned q=z>>(8*j);
 a+=((int)(q&7)-(int)(q&8))*u;b+=((int)((q>>4)&7)-(int)((q>>4)&8))*u;}}
 for(int s=32;s;s/=2){a+=__shfl_down_sync(~0ULL,a,s,64);b+=__shfl_down_sync(~0ULL,b,s,64);}
 __shared__ int aa[4],bb[4];if(!(t%64)){aa[t/64]=a;bb[t/64]=b;}__syncthreads();
 if(!t){y[2*p]=aa[0]+aa[1]+aa[2]+aa[3];y[2*p+1]=bb[0]+bb[1]+bb[2]+bb[3];}
}
