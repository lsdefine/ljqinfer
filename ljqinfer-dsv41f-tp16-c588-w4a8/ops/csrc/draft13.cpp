#include "ops.h"
#include <cmath>
namespace {
using U=unsigned short;using L=int64_t;using F=float;using S=mcStream_t;
__device__ F cv(U x){return __uint_as_float(unsigned(x)<<16);}
__device__ U bf(F x){unsigned a=__float_as_uint(x);return (a+32767+((a>>16)&1))>>16;}
__device__ bool live(const L*r,int b,int B,int slots){const L*t=r+b*8;if(!t[4]||t[5]||t[0]<0||t[0]>=slots||t[1]<0||t[1]>INT64_MAX-16||t[2]<1||t[2]>6)return false;for(int i=0;i<B;++i)if(i!=b&&r[i*8+4]&&r[i*8]==t[0])return false;return true;}
__global__ void prepare(const L*r,const F*inv,F*sf,F*df,F*pre,L*ids,int B,int slots){int row=blockIdx.x,b=row/6,q=row%6,d=threadIdx.x;bool ok=live(r,b,B,slots);if(d<32){F a=inv[d]*(ok?F(r[b*8+1]+q+1):0),z=inv[d]*(ok?F(r[b*8+1]+r[b*8+2]+q+1):0);sf[row*64+2*d]=cosf(a);sf[row*64+2*d+1]=sinf(a);df[row*64+2*d]=cosf(z);df[row*64+2*d+1]=sinf(z);}if(d<4)pre[row*4+d]=ok&&q<5&&d==0;if(!d)ids[row]=ok?(q?128799:r[b*8+3]):-1;}
__global__ void seed(const U*k,const L*r,U*h,int B,int slots,int ring,int pad){int row=blockIdx.x,b=row/6,q=row%6;if(!live(r,b,B,slots)||q>=r[b*8+2])return;L off=(r[b*8]*(ring+pad)+pad+(r[b*8+1]+q+1)%ring)*512;for(int d=threadIdx.x;d<512;d+=256)h[off+d]=k[row*512+d];}
template<int V> __global__ void lookup(const L*ids,const U*w,U*y,int rank,int step,int mode){int row=blockIdx.x,b=mode?row:row/6,q=mode?0:row%6,d=mode?256:5120;L id=ids[b*6+(mode?step:0)];if(!mode&&q)id=id<0?-1:128799;id-=rank*V;bool ok=id>=0&&id<V&&(mode||q<5);for(int i=threadIdx.x;i<(mode?d:4*d);i+=256)y[L(row)*(mode?d:4*d)+i]=ok?w[id*d+i%d]:0;}
template<int V> __global__ void bias(const F*l,const F*m,F*out,int step){int b=blockIdx.x;for(int d=threadIdx.x;d<V;d+=256){int off=(b*6+step)*V+d;out[off]=l[off]+m[b*V+d];}}
__global__ void chain(const L*g,L*ids,const L*r,int B,int step,int slots){int b=blockIdx.x;ids[b*6+step+1]=live(r,b,B,slots)?g[b*6+step]:-1;}
__global__ void hcp(const U*x,F*h,F*stats,F eps){int row=blockIdx.x,t=threadIdx.x;__shared__ F z[256];F sum=0;for(int i=t;i<20480;i+=256){F v=cv(x[row*20480+i]);h[row*20480+i]=v;sum+=v*v;}z[t]=sum;__syncthreads();for(int n=128;n;n/=2){if(t<n)z[t]+=z[t+n];__syncthreads();}if(!t)stats[row]=rsqrtf(z[0]/20480+eps);}
__global__ void hce(const U*x,const U*r,const F*p,const F*c,U*y){int row=blockIdx.x;for(int d=threadIdx.x+blockIdx.y*256;d<5120;d+=2048){F a[4];for(int s=0;s<4;++s)a[s]=cv(r[(row*4+s)*5120+d]);for(int g=0;g<4;++g){F v=0;for(int s=0;s<4;++s)v+=a[s]*c[row*16+s*4+g];y[(row*4+g)*5120+d]=bf(v+cv(x[row*5120+d])*p[row*4+g]);}}}
}
extern "C" int dec_ds_prepare(S s,const L*r,const F*inv,F*sf,F*df,F*pre,L*ids,int b,int slots){if(b<1||b>32||!r||!inv||!sf||!df||!pre||!ids||slots<b)return -1;prepare<<<b*6,32,0,s>>>(r,inv,sf,df,pre,ids,b,slots);return mcGetLastError();}
extern "C" int dec_ds_seed(S s,const U*k,const L*r,U*h,int b,int slots,int ring,int pad){if(b<1||b>32||!k||!r||!h||slots<b||ring<128||pad<0)return -1;seed<<<b*6,256,0,s>>>(k,r,h,b,slots,ring,pad);return mcGetLastError();}
extern "C" int dec_ds_lookup(S s,const L*ids,const U*w,U*y,int b,int rank,int step,int mode){if(b<1||b>32||!ids||!w||!y||rank<0||rank>=8||step<0||step>=6||mode<0||mode>1)return -1;lookup<16160><<<mode?b:b*6,256,0,s>>>(ids,w,y,rank,step,mode);return mcGetLastError();}
extern "C" int dec_ds_lookup_tp16(S s,const L*ids,const U*w,U*y,int b,int rank,int step,int mode){if(b<1||b>32||!ids||!w||!y||rank<0||rank>=16||step<0||step>=6||mode<0||mode>1)return -1;lookup<8080><<<mode?b:b*6,256,0,s>>>(ids,w,y,rank,step,mode);return mcGetLastError();}
extern "C" int dec_ds_bias(S s,const F*l,const F*m,F*out,int b,int step){if(b<1||b>32||!l||!m||!out||step<0||step>=6)return -1;bias<16160><<<b,256,0,s>>>(l,m,out,step);return mcGetLastError();}
extern "C" int dec_ds_bias_tp16(S s,const F*l,const F*m,F*out,int b,int step){if(b<1||b>32||!l||!m||!out||step<0||step>=6)return -1;bias<8080><<<b,256,0,s>>>(l,m,out,step);return mcGetLastError();}
extern "C" int dec_ds_chain(S s,const L*g,L*ids,const L*r,int b,int step,int slots){if(b<1||b>32||!g||!ids||!r||slots<b||step<0||step>=5)return -1;chain<<<b,1,0,s>>>(g,ids,r,b,step,slots);return mcGetLastError();}
extern "C" int dec_hc_prepare(S s,const U*x,F*h,F*stats,int b,F eps){if(b<1||b>32||!x||!h||!stats||eps<=0)return -1;hcp<<<b*6,256,0,s>>>(x,h,stats,eps);return mcGetLastError();}
extern "C" int dec_hc_expand(S s,const U*x,const U*r,const F*p,const F*c,U*y,int b){if(b<1||b>32||!x||!r||!p||!c||!y||false)return -1;hce<<<dim3(b*6,8),256,0,s>>>(x,r,p,c,y);return mcGetLastError();}

namespace {
__global__ void route(const F*x,const F*b,L*id,F*p,F temp,F scale){int r=blockIdx.x;__shared__ F orig[128],v[128];for(int d=threadIdx.x;d<128;d+=256){F z=x[r*128+d]/temp;orig[d]=sqrtf(fmaxf(z,0)+log1pf(expf(-fabsf(z))));v[d]=orig[d]+b[d];}__syncthreads();if(!threadIdx.x){F total=0;for(int j=0;j<3;++j){int win=0;for(int d=1;d<128;++d)if(v[d]>v[win])win=d;id[r*3+j]=win;p[r*3+j]=orig[win];total+=orig[win];v[win]=-INFINITY;}for(int j=0;j<3;++j)p[r*3+j]=p[r*3+j]/(total+1e-20f)*scale;}}
__global__ void disperse(const U*x,const L*ids,const F*p,U*y,F*sp,L*inv,L*ends,int pairs){int j=blockIdx.x,d=threadIdx.x;L e=ids[j];int dst=0;for(int k=0;k<pairs;++k)dst+=ids[k]<e||(ids[k]==e&&k<j);if(!d){sp[dst]=p[j];inv[j]=dst;}for(int c=d;c<5120;c+=256)y[dst*5120+c]=x[j/3*5120+c];if(!j)for(int c=d;c<128;c+=256){int end=0;for(int k=0;k<pairs;++k)end+=ids[k]<=c;ends[c]=end;}}
__global__ void combine(const U*x,const L*inv,F*y){int r=blockIdx.x;L idx[3];for(int j=0;j<3;++j){L v=inv[r*3+j];int k=j;while(k&&idx[k-1]>v){idx[k]=idx[k-1];--k;}idx[k]=v;}for(int d=threadIdx.x;d<5120;d+=256){F a=0;for(int j=0;j<3;++j)a+=cv(x[idx[j]*5120+d]);y[r*5120+d]=a;}}
__global__ void da(const U*x,const F*p,U*y){int r=blockIdx.x;for(int d=threadIdx.x;d<288;d+=256){F g=fminf(cv(x[r*576+d]),10),u=fminf(10,fmaxf(-10,cv(x[r*576+288+d])));y[r*288+d]=bf(g/(1+expf(-g))*u*p[r]);}}
__global__ void da16(const U*x,const F*p,U*y){int r=blockIdx.x;for(int d=threadIdx.x;d<144;d+=256){F g=fminf(cv(x[r*288+d]),10),u=fminf(10,fmaxf(-10,cv(x[r*288+144+d])));y[r*144+d]=bf(g/(1+expf(-g))*u*p[r]);}}
__global__ void fp8(U*x){int d=threadIdx.x,i=blockIdx.x/14*512+blockIdx.x%14*32;__shared__ F a[32];F v=cv(x[i+d]);a[d]=fabsf(v);__syncthreads();for(int k=16;k;k/=2){if(d<k)a[d]=fmaxf(a[d],a[d+k]);__syncthreads();}F sc=exp2f(ceilf(log2f(fmaxf(a[0],.0001f)/448))),u=fabsf(v)/sc,step=exp2f(fmaxf(-6,floorf(log2f(u)))-3);x[i+d]=bf(copysignf(fminf(448,rintf(u/step)*step)*sc,v));}
__global__ void attd(const U*q,const U*k,const U*h,const L*r,const F*s,U*y,int B,int slots,int ring,int pad){int row=blockIdx.x,d=threadIdx.x,b=row/48,qq=row/8%6;F v=0,w=0,m=s[row%8],den=1;__shared__ F a[256];if(qq<5&&live(r,b,B,slots)){L end=r[b*8+1]+r[b*8+2]+1,slot=r[b*8];for(int j=end<128?128-end:0;j<133;j++){const U*key=j<128?h+(slot*(ring+pad)+pad+(end-128+j)%ring)*512:k+(b*6+j-128)*512;F v0=cv(key[d]),v1=cv(key[d+256]);a[d]=cv(q[row*512+d])*v0+cv(q[row*512+d+256])*v1;__syncthreads();for(int i=128;i;i>>=1){if(d<i)a[d]+=a[d+i];__syncthreads();}F score=a[0]*.044194173824f,n=fmaxf(m,score),e=expf(m-n),u=expf(score-n);v=v*e+u*v0;w=w*e+u*v1;den=den*e+u;m=n;__syncthreads();}}y[row*512+d]=bf(v/den);y[row*512+d+256]=bf(w/den);}
__global__ void attd16(const U*q,const U*k,const U*h,const L*r,const F*s,U*y,int B,int slots,int ring,int pad){int row=blockIdx.x,d=threadIdx.x,b=row/24,qq=row/4%6;F v=0,w=0,m=s[row%4],den=1;__shared__ F scores[133];if(qq<5&&live(r,b,B,slots)){L end=r[b*8+1]+r[b*8+2]+1,slot=r[b*8];int start=end<128?128-end:0,l=d%64;for(int j=start+d/64;j<133;j+=4){const U*key=j<128?h+(slot*(ring+pad)+pad+(end-128+j)%ring)*512:k+(b*6+j-128)*512;F a[4];for(int t=0;t<4;t++){int n=l+t*64;a[t]=cv(q[row*512+n])*cv(key[n])+cv(q[row*512+n+256])*cv(key[n+256]);}F v=(a[0]+a[2])+(a[1]+a[3]);for(int t=32;t;t>>=1)v+=__shfl_down_sync(~0ULL,v,t,64);if(!l)scores[j]=v*.044194173824f;}__syncthreads();for(int j=start;j<133;j++){const U*key=j<128?h+(slot*(ring+pad)+pad+(end-128+j)%ring)*512:k+(b*6+j-128)*512;F v0=cv(key[d]),v1=cv(key[d+256]);F score=scores[j],n=fmaxf(m,score),e=expf(m-n),u=expf(score-n);v=v*e+u*v0;w=w*e+u*v1;den=den*e+u;m=n;}}y[row*512+d]=bf(v/den);y[row*512+d+256]=bf(w/den);}
using V8=U __attribute__((ext_vector_type(8)));
__global__ void seg(const U*q,const U*k,const U*h,const L*r,const F*s,F*tmp,int B,int slots,int ring,int pad){int row=blockIdx.x,b=row/24,t=threadIdx.x,l=t%64,g=t/64,sp=blockIdx.y;L end=r[b*8+1]+r[b*8+2]+1,slot=r[b*8];int lo=max(sp*17,int((end<128?128-end:0))),hi=min(133,(sp+1)*17);bool on=row/4%6<5&&live(r,b,B,slots);F m=sp==0?s[row%4]:-INFINITY,den=sp==0?1:0;__shared__ F scores[17];V8 qs=((const V8*)(q+row*512))[l];if(on)for(int j=lo+g;j<hi;j+=4){const U*key=j<128?h+(slot*(ring+pad)+pad+(end-128+j)%ring)*512:k+(b*6+j-128)*512;V8 ks=((const V8*)key)[l];F v=0;for(int z=0;z<8;z++)v+=cv(qs[z])*cv(ks[z]);for(int d=32;d;d>>=1)v+=__shfl_down_sync(~0ULL,v,d,64);if(!l)scores[j-sp*17]=v*.044194173824f;}__syncthreads();F v=0,w=0;if(on)for(int j=lo;j<hi;j++){const U*key=j<128?h+(slot*(ring+pad)+pad+(end-128+j)%ring)*512:k+(b*6+j-128)*512;F n=fmaxf(m,scores[j-sp*17]),e=expf(m-n),u=expf(scores[j-sp*17]-n);den=den*e+u;v=v*e+u*cv(key[t]);w=w*e+u*cv(key[t+256]);m=n;}F*o=tmp+(row*8+sp)*514;o[t]=v;o[t+256]=w;if(!t){o[512]=m;o[513]=den;}}
__global__ void join(const F*z,U*y){int row=blockIdx.x,t=threadIdx.x;z+=row*8*514;F m=z[512],den=0,v=0,w=0;for(int i=1;i<8;i++)m=fmaxf(m,z[514*i+512]);for(int i=0;i<8;i++){F e=expf(z[514*i+512]-m);v+=e*z[i*514+t];w+=e*z[i*514+256+t];den+=e*z[i*514+513];}y[row*512+t]=bf(v/den);y[row*512+256+t]=bf(w/den);}
template<int V> __global__ void localbest(const F*x,F*p,int rank,int step){int b=blockIdx.x,t=threadIdx.x,lane=t&63,w=t>>6;const F*row=x+(b*6+step)*V;F best=-INFINITY;int idx=0;bool has=false,bad=false;for(int i=t;i<V;i+=256){F v=row[i];if(isnan(v))bad=true;else if(!has||v>best||(v==best&&i<idx)){best=v;idx=i;has=true;}}for(int d=32;d;d>>=1){F ov=__shfl_down_sync(~0ULL,best,d,64);int oi=__shfl_down_sync(~0ULL,idx,d,64);int oh=__shfl_down_sync(~0ULL,(int)has,d,64);int ob=__shfl_down_sync(~0ULL,(int)bad,d,64);bad|=(ob!=0);if(oh&&(!has||ov>best||(ov==best&&oi<idx))){best=ov;idx=oi;has=true;}}__shared__ F sb[4];__shared__ int si[4],sh[4],sn[4];if(!lane){sb[w]=best;si[w]=idx;sh[w]=(int)has;sn[w]=(int)bad;}__syncthreads();if(!t){F fb=-INFINITY;int fi=0;bool fh=false,fn=false;for(int k=0;k<4;k++){fn|=(sn[k]!=0);if(sh[k]&&(!fh||sb[k]>fb||(sb[k]==fb&&si[k]<fi))){fb=sb[k];fi=si[k];fh=true;}}p[b*2]=fn?NAN:fb;p[b*2+1]=(F)(rank*V+fi);}}
template<int V,int W> __global__ void globalbest(const F*x,L*y,int B,int step){int b=blockIdx.x;F best=-INFINITY;L win=-1;bool bad=false;for(int r=0;r<W;r++){F v=x[(r*B+b)*2],id=x[(r*B+b)*2+1];bad|=isnan(v)||!(id>=r*V&&id<(r+1)*V&&truncf(id)==id);if(win<0||v>best){best=v;win=id;}}for(int j=0;j<6;j++)y[b*6+j]=j==step&&!bad?win:-1;}
}
extern "C" int dec_ds_route(S s,const F*x,const F*bias,L*id,F*p,int b,F temp,F scale){if(b<1||temp<=0)return -1;route<<<b*6,256,0,s>>>(x,bias,id,p,temp,scale);return mcGetLastError();}
extern "C" int dec_ds_dispatch(S s,const U*x,const L*id,const F*p,U*y,F*sp,L*inv,L*ends,int b){if(b<1)return -1;disperse<<<b*18,256,0,s>>>(x,id,p,y,sp,inv,ends,b*18);return mcGetLastError();}
extern "C" int dec_ds_combine(S s,const U*x,const L*inv,F*y,int b){if(b<1)return -1;combine<<<b*6,256,0,s>>>(x,inv,y);return mcGetLastError();}
extern "C" int dec_ds_routed_act(S s,const U*x,const F*p,U*y,int b){if(b<1)return -1;da<<<b*18,256,0,s>>>(x,p,y);return mcGetLastError();}
extern "C" int dec_ds_kv_fp8(S s,U*x,int b){if(!x||b<1)return -1;fp8<<<b*6*14,32,0,s>>>(x);return mcGetLastError();}
extern "C" int dec_ds_attention(S s,const U*q,const U*k,const U*h,const L*r,const F*si,U*y,int b,int slots,int ring,int pad){if(b<1||ring<128)return -1;attd<<<b*48,256,0,s>>>(q,k,h,r,si,y,b,slots,ring,pad);return mcGetLastError();}
using Gather=int(*)(const void*,void*,size_t,int,void*,S);
extern "C" int dec_draft_greedy_tp8(S s,const F*x,F*tmp,F*p,F*all,L*y,void*c,Gather gather,int b,int rank,int world,int step){if(!x||!tmp||!p||!all||!y||!c||!gather||b<1||b>32||world!=8||rank<0||rank>=8||step<0||step>=5)return -1;localbest<16160><<<b,256,0,s>>>(x,p,rank,step);int rc=mcGetLastError();if(rc)return rc;rc=gather(p,all,b*2,7,c,s);if(rc)return rc;globalbest<16160,8><<<b,1,0,s>>>(all,y,b,step);return mcGetLastError();}
extern "C" int dec_draft_greedy_tp16(S s,const F*x,F*tmp,F*p,F*all,L*y,void*c,Gather gather,int b,int rank,int world,int step){if(!x||!tmp||!p||!all||!y||!c||!gather||b<1||b>32||world!=16||rank<0||rank>=16||step<0||step>=5)return -1;localbest<8080><<<b,256,0,s>>>(x,p,rank,step);int rc=mcGetLastError();if(rc)return rc;rc=gather(p,all,b*2,7,c,s);if(rc)return rc;globalbest<8080,16><<<b,1,0,s>>>(all,y,b,step);return mcGetLastError();}

extern "C" int dec_ds_attention_tp16(S s,const U*q,const U*k,const U*h,const L*r,const F*si,U*y,int b,int slots,int ring,int pad){if(b<1||ring<128)return -1;attd16<<<b*24,256,0,s>>>(q,k,h,r,si,y,b,slots,ring,pad);return mcGetLastError();}
extern "C" int dec_ds_routed_act_tp16(S s,const U*x,const F*p,U*y,int b){if(b<1)return -1;da16<<<b*18,256,0,s>>>(x,p,y);return mcGetLastError();}

extern "C" int flash(S s,const U*q,const U*k,const U*h,const L*r,const F*si,U*y,F*tmp,int b,int slots,int ring,int pad){seg<<<dim3(24*b,8),256,0,s>>>(q,k,h,r,si,tmp,b,slots,ring,pad);join<<<24*b,256,0,s>>>(tmp,y);return mcGetLastError();}

// === CUT D11: local markov lookup + fused bias_greedy_chain ===
namespace cut_d11 {
using U=unsigned short;using L=int64_t;using F=float;using S=mcStream_t;
__device__ bool live_d11(const L*r,int b,int B,int slots){
    const L*t=r+b*8;
    if(!t[4]||t[5]||t[0]<0||t[0]>=slots||t[1]<0||t[1]>INT64_MAX-16||t[2]<1||t[2]>6)return false;
    for(int i=0;i<B;++i)if(i!=b&&r[i*8+4]&&r[i*8]==t[0])return false;
    return true;
}
__global__ void lookup_full(const L* __restrict__ ids,const U* __restrict__ w,U* __restrict__ y,int step){
    int b=blockIdx.x;
    L id=ids[b*6+step];
    bool ok=(id>=0 && id<129280);
    int i=threadIdx.x;
    y[L(b)*256+i]=ok?w[id*256+i]:0;
}
template<int V> __global__ void bias_localbest(const F* __restrict__ logits,const F* __restrict__ mbias,F* __restrict__ p,int rank,int step){
    int b=blockIdx.x,t=threadIdx.x,lane=t&63,w=t>>6;
    const F* lrow=logits+(b*6+step)*V;
    const F* mrow=mbias+b*V;
    F best=-INFINITY;int idx=0;bool has=false,bad=false;
    for(int i=t;i<V;i+=256){
        F v=lrow[i]+mrow[i];
        if(isnan(v))bad=true;
        else if(!has||v>best||(v==best&&i<idx)){best=v;idx=i;has=true;}
    }
    for(int d=32;d;d>>=1){
        F ov=__shfl_down_sync(~0ULL,best,d,64);
        int oi=__shfl_down_sync(~0ULL,idx,d,64);
        int oh=__shfl_down_sync(~0ULL,(int)has,d,64);
        int ob=__shfl_down_sync(~0ULL,(int)bad,d,64);
        bad|=(ob!=0);
        if(oh&&(!has||ov>best||(ov==best&&oi<idx))){best=ov;idx=oi;has=true;}
    }
    __shared__ F sb[4];__shared__ int si[4],sh[4],sn[4];
    if(!lane){sb[w]=best;si[w]=idx;sh[w]=(int)has;sn[w]=(int)bad;}
    __syncthreads();
    if(!t){
        F fb=-INFINITY;int fi=0;bool fh=false,fn=false;
        for(int k=0;k<4;k++){
            fn|=(sn[k]!=0);
            if(sh[k]&&(!fh||sb[k]>fb||(sb[k]==fb&&si[k]<fi))){fb=sb[k];fi=si[k];fh=true;}
        }
        if (!b) for (int j = gridDim.x; j < 4; ++j) p[j*2] = p[j*2+1] = 0;
        p[b*2]=fn?NAN:fb;
        p[b*2+1]=(F)(rank*V+fi);
    }
}
template<int V,int W> __global__ void globalbest_chain(const F* __restrict__ x,L* __restrict__ y,L* __restrict__ ids,const L* __restrict__ res,int B,int step,int slots,int stride){
    int b=blockIdx.x;
    F best=-INFINITY;L win=-1;bool bad=false;
    for(int r=0;r<W;r++){
        F v=x[(r*stride+b)*2],id=x[(r*stride+b)*2+1];
        bad|=isnan(v)||!(id>=r*V&&id<(r+1)*V&&truncf(id)==id);
        if(win<0||v>best){best=v;win=(L)id;}
    }
    L out_tok=!bad?win:-1;
    for(int j=0;j<6;j++) y[b*6+j]=(j==step)?out_tok:-1;
    ids[b*6+step+1]=live_d11(res,b,B,slots)?out_tok:-1;
}
} // namespace cut_d11

extern "C" int dec_ds_gather_u16(S s,const U*src,U*dst,size_t count_u16,void*c,Gather gather){
    if(!src||!dst||!c||!gather||count_u16==0||(count_u16&1))return -1;
    return gather(src,dst,count_u16/2,7,c,s);
}
extern "C" int dec_ds_lookup_full(S s,const L*ids,const U*w,U*y,int b,int step){
    if(b<1||b>32||!ids||!w||!y||step<0||step>=6)return -1;
    cut_d11::lookup_full<<<b,256,0,s>>>(ids,w,y,step);
    return mcGetLastError();
}
extern "C" int dec_draft_bias_greedy_frame_tp16(S s,const F*logits,const F*mbias,F*p,F*all,L*greedy_ids,L*ids,const L*res,void*c,Gather gather,int b,int rank,int world,int step,int slots){
    if(!logits||!mbias||!p||!all||!greedy_ids||!ids||!res||!c||!gather||b<1||b>32||world!=16||rank<0||rank>=16||step<0||step>=5)return -1;
    cut_d11::bias_localbest<8080><<<b,256,0,s>>>(logits,mbias,p,rank,step);
    int rc=mcGetLastError();if(rc)return rc;
    // Minimum 32-byte MCCL frame per rank. Only b pairs participate in argmax.
    const int stride = b < 4 ? 4 : b;
    rc=gather(p,all,stride*2,7,c,s);if(rc)return rc;
    cut_d11::globalbest_chain<8080,16><<<b,1,0,s>>>(all,greedy_ids,ids,res,b,step,slots,stride);
    return mcGetLastError();
}

// Adjacent DSpark residual and next pre-norm. Both intermediate BF16
// roundings and the 256-lane RMS reduction order are part of the contract.
namespace {
__global__ void expand_norm(const U* x, const U* residual, const F* post, const F* comb,
                            U* next, const F* pre, const F* weight, U* out, F eps) {
    const int row = blockIdx.x, t = threadIdx.x;
    __shared__ F buf[256];
    F vals[20], sum = 0;
    #pragma unroll 4
    for (int i = 0; i < 20; ++i) {
        int d = t + i*256, offset = row*20480 + d;
        F a[4], acc = 0, delta = cv(x[row*5120+d]);
        #pragma unroll
        for (int s = 0; s < 4; ++s) a[s] = cv(residual[offset+s*5120]);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            F v = 0;
            #pragma unroll
            for (int s = 0; s < 4; ++s) v += a[s]*comb[row*16+s*4+g];
            U h = bf(v + delta*post[row*4+g]);
            next[offset+g*5120] = h;
            acc += cv(h)*pre[row*4+g];
        }
        vals[i] = cv(bf(acc));
        sum += vals[i]*vals[i];
    }
    buf[t] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (t < stride) buf[t] += buf[t+stride];
        __syncthreads();
    }
    F scale = rsqrtf(buf[0]/5120 + eps);
    #pragma unroll
    for (int i = 0; i < 20; ++i) {
        int d = t + i*256;
        out[row*5120+d] = bf(vals[i]*scale*weight[d]);
    }
}
}
extern "C" int dec_ds_expand_norm(S stream, const U* x, const U* residual, const F* post,
    const F* comb, U* next, const F* pre, const F* weight, U* out, int b, F eps) {
    if (b < 1 || b > 32 || !x || !residual || !post || !comb || !next || !pre || !weight || !out) return -1;
    expand_norm<<<6*b,256,0,stream>>>(x,residual,post,comb,next,pre,weight,out,eps);
    return mcGetLastError();
}
