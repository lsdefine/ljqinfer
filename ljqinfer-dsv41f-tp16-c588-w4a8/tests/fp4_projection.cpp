// Isolated projection benchmark. Reuse the production signed-INT4 core verbatim.
#include "../ops/csrc/r23_ordinal.cpp"
using Float4 = float __attribute__((ext_vector_type(4)));
using B4 = int __attribute__((ext_vector_type(2)));
using Word64 = unsigned long long;

// E2M1 * 2. No rounding. Byte-wise two's complement including negative zero.
__device__ inline Q twice(Q h) {
    Q mag = __builtin_mxc_byte_perm(0x0c080604u,0x03020100u,h & 0x07070707u);
    Q neg = (h>>3) & 0x01010101u;
    return ((mag ^ (neg * 0x7fu)) + neg) ^ (neg << 7);
}

__device__ inline B4 twice_bf(Q h) {
    Q lo = __builtin_mxc_byte_perm(0x4000c080u,0x40008000u,h & 0x07070707u);
    Q hi = __builtin_mxc_byte_perm(0x41414040u,0x40403f00u,h & 0x07070707u);
    hi |= (h<<4) & 0x80808080u;
    return __builtin_bit_cast(B4, Q2{__byte_perm(lo,hi,0x5140u),__byte_perm(lo,hi,0x7362u)});
}

template<int Mode,int K,int N,int S,int T>
__device__ inline void fp_project(const void* x, const Word64* w, const unsigned char* sc,
                                  int col,int wave,int lane,Float4 (&acc)[T]) {
    int g=lane/16;
    struct Tile { Word64 v[T]; Q scale[2][T]; I4 x[Mode>=2?2:1]; };
    auto load = [&](int j){
        Tile t;
        if constexpr(Mode==3){
            static_assert(T%2==0);
            #pragma unroll
            for (int i=0;i<T/2;i++) {
                int pair=j*(N/2)+col/2+i*16;
                using W2=Word64 __attribute__((ext_vector_type(2)));
                W2 v=((const W2*)w)[pair*4+lane];
                t.v[2*i]=v[0]; t.v[2*i+1]=v[1];
                Q s=((const U*)sc)[pair+lane%16];
                t.scale[0][2*i]=s;
                t.scale[0][2*i+1]=s>>8;
            }
        } else {
            #pragma unroll
            for (int n=0;n<T;n++) {
                t.v[n]=w[(j*N+col+n*16)*4+lane];
                #pragma unroll
                for(int r=0;r<2;r++) t.scale[r][n]=*(const Q*)(sc+(2*j+r)*N+col+n*16+4*g);
            }
        }
        #pragma unroll
        for(int i=0;i<(Mode>=2?2:1);i++) t.x[i]=((const I4*)x)[(j*4+g)*(Mode>=2?2:1)+i];
        return t;
    };
    auto consume = [&](const Tile& t,int j){
        #pragma unroll
        for(int r=0;r<2;r++) {
            #pragma unroll
            for(int n=0;n<T;n++) {
                Q bits=Q(t.v[n]>>(32*r));
                Float4 dot={};
                if constexpr(Mode==3) {
                    Q exp=112u+((t.scale[0][n]>>(4*r))&15u);
                    dot=__builtin_mxc_mma_16x16x16f16(scaled_half(bits,exp),t.x[r].xy,acc[n]);
                    acc[n]=__builtin_mxc_mma_16x16x16f16(scaled_half(bits>>4,exp),t.x[r].zw,dot);
                    continue;
                } else if constexpr(Mode==2) {
                    B4 a=t.x[r].xy, b=t.x[r].zw;
                    dot=__builtin_mxc_mma_16x16x16bf16(twice_bf(bits),a,dot);
                    dot=__builtin_mxc_mma_16x16x16bf16(twice_bf(bits>>4),b,dot);
                } else {
                    I4 sum={};
                    sum=__builtin_mxc_mma_16x16x16i8(twice(bits),t.x[0][2*r],sum);
                    sum=__builtin_mxc_mma_16x16x16i8(twice(bits>>4),t.x[0][2*r+1],sum);
                    dot=__builtin_convertvector(sum,Float4);
                }
                #pragma unroll
                for(int v=0;v<4;v++) {
                    float scale=__uint_as_float(((t.scale[r][n]>>(8*v))&255u)<<23);
                    acc[n][v]=fmaf(dot[v],scale,acc[n][v]);
                }
            }
        }
    };
    Tile t=load(wave);
    for(int j=wave+S;j<K/64;j+=S){Tile next=load(j);consume(t,j-S);t=next;}
    consume(t,wave+((K/64-1-wave)/S)*S);
}

// One routed row per task with FP32 stores. W4 and scaled half use the same split.
template<int Mode,int K,int N,int S,int T>
__global__ __launch_bounds__(64*S) void gemv(const char* x, const char* w,const char* sc,
                                             float* y, int start){
    int task=blockIdx.y, e=(start+task)%48;
    int lane=threadIdx.x%64, wave=threadIdx.x/64;
    int col=blockIdx.x*T*16;
    w+=e*N*K/2;
    x+=task*K*(Mode>=2?2:1);
    Float4 acc[T]={};
    if constexpr(Mode==0){
        I4 dot[T]={};
        if constexpr(K==5120){
            static_assert(T==2);
            project<K,S,1,true>((const Q*)x,(const U*)w,col/2,wave,lane,dot,dot+1);
        }else project<K,S,T,false>((const Q*)x,(const U*)w,col,wave,lane,dot);
        #pragma unroll
        for(int n=0;n<T;n++) acc[n]=__builtin_convertvector(dot[n],Float4);
    } else {
        fp_project<Mode,K,N,S,T>(x,(const Word64*)w,(const unsigned char*)sc+e*N*(K/(Mode==3?64:32)),col,wave,lane,acc);
    }
    if constexpr(S>1){
        __shared__ Float4 tmp[T][S*64];
        #pragma unroll
        for(int n=0;n<T;n++) tmp[n][threadIdx.x]=acc[n];
        __syncthreads();
        if(wave) return;
        #pragma unroll
        for(int n=0;n<T;n++) for(int j=1;j<S;j++) acc[n]+=tmp[n][j*64+lane];
    }
    if(lane%16==0){
        #pragma unroll
        for(int n=0;n<T;n++) {
            int c=col+16*n+4*(lane/16);
            if constexpr(Mode==0 && K==5120) c=col/2+1152*n+4*(lane/16);
            if constexpr(Mode==0) acc[n]*=*(const Float4*)((const float*)sc+e*N+c);
            else acc[n]*=0.5f;
            *(Float4*)(y+task*N+c)=acc[n];
        }
    }
}

#define CHECK(expr) do { int code=(expr); if(code) return __LINE__*10000+code; }while(0)
extern "C" int bench(int mode,int k,int tasks,int repeat,const char* hx,const char* hw,
                     const char* hs,float* hy,float* us){
    if(mode<0||mode>3||tasks<1||tasks>48||repeat<1||(k!=5120&&k!=1152)) return -1;
    const int n=k==5120?2304:5120;
    char *x,*w,*s;float* y;
    int xb=tasks*k*(mode>=2?2:1), wb=k*n/2, sb=mode?n*(k/(mode==3?64:32)):n*4, yb=n*tasks*4;
    CHECK(mcMalloc((void**)&x,xb)); CHECK(mcMalloc((void**)&w,48*wb));
    CHECK(mcMalloc((void**)&s,48*sb)); CHECK(mcMalloc((void**)&y,yb));
    CHECK(mcMemcpy(x,hx,xb,mcMemcpyHostToDevice));
    CHECK(mcMemcpy(w,hw,wb,mcMemcpyHostToDevice)); CHECK(mcMemcpy(s,hs,sb,mcMemcpyHostToDevice));
    for(int i=1;i<48;i++){
        CHECK(mcMemcpy(w+i*wb,w,wb,mcMemcpyDeviceToDevice));
        CHECK(mcMemcpy(s+i*sb,s,sb,mcMemcpyDeviceToDevice));
    }
    mcEvent_t a,b;CHECK(mcEventCreate(&a)); CHECK(mcEventCreate(&b));
    auto launch=[&](int i){
#define GO(M,K,N,S,T) gemv<M,K,N,S,T><<<dim3(N/(16*T),tasks),64*S>>>(x,w,s,y,(i*tasks)%48)
#define BOTH(M) do { \
    if(k==5120){ \
        if(tasks<=2){GO(M,5120,2304,8,2);}else{GO(M,5120,2304,4,2);} \
    }else if(tasks<=2){GO(M,1152,5120,3,2);}else{GO(M,1152,5120,2,2);} \
}while(0)
        if(!mode){BOTH(0);}
        else if(mode==1){BOTH(1);}
        else if(mode==2){BOTH(2);}
        else{BOTH(3);}
#undef BOTH
#undef GO
    };
    for(int i=0;i<10;i++) launch(i);
    CHECK(mcGetLastError()); CHECK(mcDeviceSynchronize());
    for(int j=0;j<repeat;j++){
        CHECK(mcEventRecord(a,0));
        for(int i=0;i<48;i++)launch(i);
        CHECK(mcEventRecord(b,0));CHECK(mcEventSynchronize(b));
        CHECK(mcEventElapsedTime(us+j,a,b));us[j]*=1000.f/48;
    }
    CHECK(mcMemcpy(hy,y,yb,mcMemcpyDeviceToHost));
    CHECK(mcEventDestroy(a));CHECK(mcEventDestroy(b));
    CHECK(mcFree(x));CHECK(mcFree(w));CHECK(mcFree(s));CHECK(mcFree(y));return 0;
}