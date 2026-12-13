#include <mcr/mc_runtime.h>
using I4=int __attribute__((ext_vector_type(4)));
using U2=unsigned int __attribute__((ext_vector_type(2)));
using W4=unsigned short __attribute__((ext_vector_type(4)));

namespace {
__global__ void count(const long long* id,int* cnt,int rows,int e){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<rows && (unsigned long long)id[i]<(unsigned)e)atomicAdd(cnt+id[i],1);
}
__global__ void prefix(const int* cnt,int* base,int e){
  __shared__ int s[512];
  int t=threadIdx.x;
  s[t]=t<e?cnt[t]:0;
  __syncthreads();
  for(int d=1;d<512;d<<=1){
    int v=t>=d?s[t-d]:0;
    __syncthreads();
    if(t>=d)s[t]+=v;
    __syncthreads();
  }
  if(t<e)base[t]=t?s[t-1]:0;
}
__global__ void scatter(const long long* id,const int* base,int* cur,int* order,int rows,int e){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<rows){
    unsigned long long x=(unsigned long long)id[i];
    if(x<(unsigned)e)order[base[x]+atomicAdd(cur+x,1)]=i;
  }
}

__device__ __forceinline__ float fb(unsigned short b){return __uint_as_float((unsigned)b<<16);}

// Vectorized quantize for k=5120: single-pass U2 (4x BF16) read + coalesced uint32 (4x int8) store
__global__ void quantize_vec5120(const unsigned short* x,signed char* q,float* ts){
  int row=blockIdx.x,t=threadIdx.x;
  const U2* xrow=(const U2*)(x+(long long)row*5120);
  unsigned* qrow=(unsigned*)(q+(long long)row*5120);
  float vals[20];
  float mx=0.f;
  #pragma unroll
  for(int i=0;i<5;i++){
    U2 p=xrow[t+i*256];
    float f0=fb(p[0]&0xFFFFu),f1=fb(p[0]>>16),f2=fb(p[1]&0xFFFFu),f3=fb(p[1]>>16);
    vals[4*i+0]=f0;vals[4*i+1]=f1;vals[4*i+2]=f2;vals[4*i+3]=f3;
    mx=fmaxf(mx,fmaxf(fmaxf(fabsf(f0),fabsf(f1)),fmaxf(fabsf(f2),fabsf(f3))));
  }
  for(int d=32;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0ULL,mx,d,64));
  __shared__ float v[4];
  if(!(t&63))v[t>>6]=mx;
  __syncthreads();
  mx=fmaxf(fmaxf(v[0],v[1]),fmaxf(v[2],v[3]))*(1.f/127.f);
  if(!t)ts[row]=mx;
  float denom=mx?mx:1.f;
  #pragma unroll
  for(int i=0;i<5;i++){
    unsigned b0=(unsigned)(unsigned char)(signed char)rintf(fminf(127.f,fmaxf(-127.f,vals[4*i+0]/denom)));
    unsigned b1=(unsigned)(unsigned char)(signed char)rintf(fminf(127.f,fmaxf(-127.f,vals[4*i+1]/denom)));
    unsigned b2=(unsigned)(unsigned char)(signed char)rintf(fminf(127.f,fmaxf(-127.f,vals[4*i+2]/denom)));
    unsigned b3=(unsigned)(unsigned char)(signed char)rintf(fminf(127.f,fmaxf(-127.f,vals[4*i+3]/denom)));
    qrow[t+i*256]=b0|(b1<<8)|(b2<<16)|(b3<<24);
  }
}

// Vectorized gather_q for 5120B row: 320 threads x 1 int4 (16B) coalesced copy, grid-stride over active rows
__global__ void gather_q_vec5120(const int* base,const int* cnt,const int* order,const unsigned* src,unsigned* dst,int lanes,int e){
  int active=base[e-1]+cnt[e-1];
  int t=threadIdx.x;
  for(int row=blockIdx.x;row<active;row+=gridDim.x){
    int sr=order[row]/lanes;
    const I4* sp=(const I4*)(src+(long long)sr*1280);
    I4* dp=(I4*)(dst+(long long)row*1280);
    dp[t]=sp[t];
  }
}

// Vectorized fused SwiGLU + int8 quantize for 1152 elems (EP8xTP2): 128 threads (2 wave64s), 288 U2 loads
__global__ void fused_vec1152(const int* base,const int* cnt,const int* order,const unsigned short* h,const float* p,signed char* q,float* sc,int e,float limit){
  __shared__ float wm[2];
  int tid=threadIdx.x;
  int active=base[e-1]+cnt[e-1];
  for(int row=blockIdx.x;row<active;row+=gridDim.x){
    float value[12];
    float mx=0.f;
    float prob=p[order[row]];
    const U2* hg=(const U2*)(h+(long long)row*2304);
    const U2* hu=(const U2*)(h+(long long)row*2304+1152);
    #pragma unroll
    for(int i=0;i<3;i++){
      int idx=tid+128*i;
      if(idx<288){
        U2 pg=hg[idx],pu=hu[idx];
        unsigned short gs[4]={(unsigned short)(pg[0]&0xFFFFu),(unsigned short)(pg[0]>>16),(unsigned short)(pg[1]&0xFFFFu),(unsigned short)(pg[1]>>16)};
        unsigned short us[4]={(unsigned short)(pu[0]&0xFFFFu),(unsigned short)(pu[0]>>16),(unsigned short)(pu[1]&0xFFFFu),(unsigned short)(pu[1]>>16)};
        #pragma unroll
        for(int c=0;c<4;c++){
          float g=fb(gs[c]);
          float s=(g<-85.f)?0.f:(g*(1.f/(1.f+expf(-g))));
          float u=fminf(fmaxf(fb(us[c]),-limit),limit);
          unsigned v=__float_as_uint(s*u*prob);
          float fv=fb((v+32767+((v>>16)&1))>>16);
          value[4*i+c]=fv;
          mx=fmaxf(mx,fabsf(fv));
        }
      }
    }
    for(int d=32;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0ULL,mx,d,64));
    if(!(tid&63))wm[tid>>6]=mx;
    __syncthreads();
    mx=fmaxf(wm[0],wm[1])*(1.f/127.f);
    if(!tid)sc[row]=mx;
    float denom=mx?mx:1.f;
    unsigned* qrow=(unsigned*)(q+(long long)row*1152);
    #pragma unroll
    for(int i=0;i<3;i++){
      int idx=tid+128*i;
      if(idx<288){
        unsigned b0=(unsigned)(unsigned char)(signed char)rintf(fminf(127.f,fmaxf(-127.f,value[4*i+0]/denom)));
        unsigned b1=(unsigned)(unsigned char)(signed char)rintf(fminf(127.f,fmaxf(-127.f,value[4*i+1]/denom)));
        unsigned b2=(unsigned)(unsigned char)(signed char)rintf(fminf(127.f,fmaxf(-127.f,value[4*i+2]/denom)));
        unsigned b3=(unsigned)(unsigned char)(signed char)rintf(fminf(127.f,fmaxf(-127.f,value[4*i+3]/denom)));
        qrow[idx]=b0|(b1<<8)|(b2<<16)|(b3<<24);
      }
    }
    __syncthreads();
  }
}

// Zero-multiply 8x int4->int8 SWAR unpack using hardware __byte_perm
__device__ __forceinline__ void unpack_pair_nomul(unsigned p,unsigned& out0,unsigned& out1){
  unsigned e=p&0x0F0F0F0Fu;
  unsigned o=(p>>4)&0x0F0F0F0Fu;
  unsigned se=e&0x08080808u;
  unsigned so=o&0x08080808u;
  e|=((se<<1)-(se>>3))<<4;
  o|=((so<<1)-(so>>3))<<4;
  out0=__byte_perm(e,o,0x5140u);
  out1=__byte_perm(e,o,0x7362u);
}

// Compact-tiled 64x128 (WM=4) / 16x128 (WM=1) W4A8 grouped GEMM:
// - 2x wider N-tile (Cols=128, WN=2 per wave) halves activation HBM/LDS traffic and block count
// - Single-buf 4KB bank-swizzled LDS + __launch_bounds__(256,6) maximizes wave occupancy on C588
// - Shared-memory compact tile prefix eliminates empty-expert dead tiles with zero workspace change
// - Zero-multiply __byte_perm INT4 unpack + hoisted K-loop pointers
template<int WM,int MinBlks=6>
__global__ void __launch_bounds__(256)
dot_fast(
    const int* base,const int* cnt,const int* order,const unsigned* q,
    const unsigned short* weight,const float* sc,const float* ts,void* y,
    int e,int lanes,int k,int n,int owner_rows=0)
{
  constexpr int Rows=WM*16;
  constexpr int WN=2;
  constexpr int Cols=128;

  __shared__ int t_off[385];
  __shared__ unsigned tileq[Rows][16];
  int tid=threadIdx.x;
  if(e<=64){
    int c=(tid<e)?((cnt[tid]+Rows-1)/Rows):0;
    if(tid<64){
      int v=c;
      #pragma unroll
      for(int d=1;d<64;d<<=1){
        int up=__shfl_up_sync(~0ULL,v,d,64);
        if(tid>=d)v+=up;
      }
      if(tid<e)t_off[tid+1]=v;
      if(tid==0)t_off[0]=0;
    }
  }else{
    if(tid==0){
      int acc_t=0;
      t_off[0]=0;
      for(int ex=0;ex<e;ex++){
        acc_t+=(cnt[ex]+Rows-1)/Rows;
        t_off[ex+1]=acc_t;
      }
    }
  }
  __syncthreads();

  int ntiles=t_off[e];
  if(blockIdx.y>=ntiles)return;

  int wn_id=tid>>6;
  int l=tid&63;
  int r=l&15;
  int g=l>>4;
  int wave_col0=blockIdx.x*Cols+wn_id*32;
  if(wave_col0>=n)return;
  bool full_wn=(wave_col0+32<=n);

  int k_steps=k>>6;
  int k_words=k>>2;
  long long w_stride_k=(long long)n*16;

  int rr_q=tid>>2;
  int v_q=tid&3;
  int xor_q=rr_q&15;
  int c_lds0=(4*v_q+0)^xor_q;
  int c_lds1=(4*v_q+1)^xor_q;
  int c_lds2=(4*v_q+2)^xor_q;
  int c_lds3=(4*v_q+3)^xor_q;

  for(int tidx=blockIdx.y;tidx<ntiles;tidx+=gridDim.y){
    int lo=0,hi=e;
    while(lo+1<hi){
      int mid=(lo+hi)>>1;
      if(t_off[mid]<=tidx)lo=mid;else hi=mid;
    }
    int first=(tidx-t_off[lo])*Rows;
    int remain=cnt[lo]-first;
    int row_base=base[lo]+first;

    int slot[WM];
    I4 acc[WN][WM];
    #pragma unroll
    for(int wn=0;wn<WN;wn++)
      #pragma unroll
      for(int m=0;m<WM;m++)acc[wn][m]={0,0,0,0};
    #pragma unroll
    for(int m=0;m<WM;m++)
      slot[m]=(r+16*m<remain)?order[row_base+r+16*m]:0;

#if defined(EP16_ORDINAL)
    const unsigned short* w_ptr0=weight+(long long)lo*((long long)k*n/4)+(long long)wave_col0*16+l*4;
#elif defined(EP16_VECTOR_PACK)
    const unsigned short* w_ptr0=weight+(long long)lo*((long long)k*n/4)+(long long)(wave_col0+r)*16+g*4;
#else
    const unsigned short* w_ptr0=weight+(long long)lo*((long long)k*n/4)+(long long)(wave_col0+r)*16+g;
#endif
    const unsigned short* w_ptr1=w_ptr0+256;
    const unsigned* q_thr=q+(long long)(row_base+rr_q)*k_words+4*v_q;
    bool ok_q=(rr_q<remain);

    if(full_wn){
      for(int j=0;j<k_steps;j++){
        if constexpr(WM==4){
          I4 words=ok_q?*(const I4*)q_thr:I4{0,0,0,0};
          q_thr+=16;
          tileq[rr_q][c_lds0]=words[0];
          tileq[rr_q][c_lds1]=words[1];
          tileq[rr_q][c_lds2]=words[2];
          tileq[rr_q][c_lds3]=words[3];
        }else{
          if(tid<Rows*4){
            I4 words=ok_q?*(const I4*)q_thr:I4{0,0,0,0};
            q_thr+=16;
            tileq[rr_q][c_lds0]=words[0];
            tileq[rr_q][c_lds1]=words[1];
            tileq[rr_q][c_lds2]=words[2];
            tileq[rr_q][c_lds3]=words[3];
          }
        }
#if defined(EP16_ORDINAL) || defined(EP16_VECTOR_PACK)
        U2 wp0=*(const U2*)w_ptr0;
        U2 wp1=*(const U2*)w_ptr1;
#else
        U2 wp0={(unsigned)w_ptr0[0]|((unsigned)w_ptr0[4]<<16),(unsigned)w_ptr0[8]|((unsigned)w_ptr0[12]<<16)};
        U2 wp1={(unsigned)w_ptr1[0]|((unsigned)w_ptr1[4]<<16),(unsigned)w_ptr1[8]|((unsigned)w_ptr1[12]<<16)};
#endif
        w_ptr0+=w_stride_k;
        w_ptr1+=w_stride_k;
        __syncthreads();

        unsigned w4_0[4],w4_1[4];
        unpack_pair_nomul(wp0[0],w4_0[0],w4_0[1]);
        unpack_pair_nomul(wp0[1],w4_0[2],w4_0[3]);
        unpack_pair_nomul(wp1[0],w4_1[0],w4_1[1]);
        unpack_pair_nomul(wp1[1],w4_1[2],w4_1[3]);

        #pragma unroll
        for(int z=0;z<4;z++){
          int cl=(g+z*4)^r;
          #pragma unroll
          for(int m=0;m<WM;m++){
            int a=(int)tileq[r+16*m][cl];
            acc[0][m]=__builtin_mxc_mma_16x16x16i8((int)w4_0[z],a,acc[0][m]);
            acc[1][m]=__builtin_mxc_mma_16x16x16i8((int)w4_1[z],a,acc[1][m]);
          }
        }
        __syncthreads();
      }
    }else{
      for(int j=0;j<k_steps;j++){
        if(tid<Rows*4){
          I4 words=ok_q?*(const I4*)q_thr:I4{0,0,0,0};
          q_thr+=16;
          tileq[rr_q][c_lds0]=words[0];
          tileq[rr_q][c_lds1]=words[1];
          tileq[rr_q][c_lds2]=words[2];
          tileq[rr_q][c_lds3]=words[3];
        }
#if defined(EP16_ORDINAL) || defined(EP16_VECTOR_PACK)
        U2 wp0=*(const U2*)w_ptr0;
#else
        U2 wp0={(unsigned)w_ptr0[0]|((unsigned)w_ptr0[4]<<16),(unsigned)w_ptr0[8]|((unsigned)w_ptr0[12]<<16)};
#endif
        w_ptr0+=w_stride_k;
        __syncthreads();

        unsigned w4_0[4];
        unpack_pair_nomul(wp0[0],w4_0[0],w4_0[1]);
        unpack_pair_nomul(wp0[1],w4_0[2],w4_0[3]);

        #pragma unroll
        for(int z=0;z<4;z++){
          int cl=(g+z*4)^r;
          #pragma unroll
          for(int m=0;m<WM;m++){
            int a=(int)tileq[r+16*m][cl];
            acc[0][m]=__builtin_mxc_mma_16x16x16i8((int)w4_0[z],a,acc[0][m]);
          }
        }
        __syncthreads();
      }
    }

    #pragma unroll
    for(int wn=0;wn<WN;wn++){
      int col_w=wave_col0+wn*16;
      if(col_w>=n)continue;
      float sc4[4];
      #pragma unroll
      for(int i=0;i<4;i++)sc4[i]=sc[lo*n+col_w+4*g+i];
      #pragma unroll
      for(int m=0;m<WM;m++){
        int rr=r+16*m;
        if(rr<remain){
          float t_sc=ts[lanes==6?(slot[m]/6):(row_base+rr)];
          #pragma unroll
          for(int i=0;i<4;i++){
            int ch=col_w+4*g+i;
            float f=(float)(_Float16)((acc[wn][m][i]*sc4[i])*t_sc);
            unsigned v=__float_as_uint(f);
            unsigned short bf=(v+32767+((v>>16)&1))>>16;
            if(lanes==6)((unsigned short*)y)[(long long)(row_base+rr)*n+ch]=bf;
            else atomicAdd(((float*)y)+(long long)((lo/48)*owner_rows+slot[m]/6)*n+ch,__uint_as_float((unsigned)bf<<16));
          }
        }
      }
    }
    __syncthreads();
  }
}

__global__ void clear_counts(int* hist,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)hist[i]=0;}
} // namespace

// HP bank [E,Kpad/64,N,32 bytes]. Exact-rank scratch supplied by the lane.
extern "C" int ep16_routed(const unsigned short*x,const long long*id,const float*p,const unsigned short*w13,const float*s13,const unsigned short*w2,const float*s2,int*hist,int*order,signed char*q,float*scale,unsigned short*h,unsigned short*act,unsigned short*down,float*out,unsigned*sorted,int m,int e,float limit,const float* silu,mcStream_t st){
  bool owners=e<0;if(owners)e=-e;
  if(m<1||m>12288||e<1||e>384||!(limit>0))return -1;
  const int rows=6*m;int *base=hist+e,*cur=base+e;
  clear_counts<<<(3*e+255)/256,256,0,st>>>(hist,3*e);
  count<<<(rows+255)/256,256,0,st>>>(id,hist,rows,e);
  prefix<<<1,512,0,st>>>(hist,base,e);
  scatter<<<(rows+255)/256,256,0,st>>>(id,base,cur,order,rows,e);

  quantize_vec5120<<<m,256,0,st>>>(x,q,scale);
  gather_q_vec5120<<<(rows<2048?rows:2048),320,0,st>>>(base,hist,order,(unsigned*)q,sorted,6,e);

  if(m>=1024){
    int gy=(rows+2047)/2048+e;if(gy<64)gy=64;
    dot_fast<4><<<dim3(18,gy),256,0,st>>>(base,hist,order,sorted,w13,s13,scale,h,e,6,5120,2304);
  }else{
    int gy=(rows+255)/256+e;if(gy<32)gy=32;
    dot_fast<1><<<dim3(18,gy),256,0,st>>>(base,hist,order,sorted,w13,s13,scale,h,e,6,5120,2304);
  }

  fused_vec1152<<<(rows<2048?rows:2048),128,0,st>>>(base,hist,order,h,p,(signed char*)sorted,scale,e,limit);
  if(auto err=mcMemsetAsync(out,0,(size_t)m*5120*4*(owners?e/48:1),st))return err;

  if(m>=1024){
    int gy=(rows+2047)/2048+e;if(gy<64)gy=64;
    dot_fast<4><<<dim3(40,gy),256,0,st>>>(base,hist,order,sorted,w2,s2,scale,out,e,1,1152,5120,owners?m:0);
  }else{
    int gy=(rows+255)/256+e;if(gy<32)gy=32;
    dot_fast<1><<<dim3(40,gy),256,0,st>>>(base,hist,order,sorted,w2,s2,scale,out,e,1,1152,5120,owners?m:0);
  }
  return mcGetLastError();
}
