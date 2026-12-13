// C588 wave64 MMA. `base` is row zero of the expert prefix table made by
// route384; `order` maps sorted dispatch rows to original (token, top6) slots.
// Expert e starts at tile floor(base[e]/16)+e. One extra tile per expert
// bounds padding even for empty or very skewed buckets; no D2H launch plan.
using accumulator4 = int __attribute__((ext_vector_type(4)));
template<int N,int K,bool Up>
__global__ void grouped_dot(const char* slab,const int* base,const int* counts,
                            const int* order,const unsigned* x,int* y){
    int tile=blockIdx.y, lo=0, hi=384;
    while(lo+1<hi){int mid=(lo+hi)/2;if(base[mid]/16+mid<=tile)lo=mid;else hi=mid;}
    int first=16*(tile-base[lo]/16-lo), remain=counts[lo]-first;
    if(remain<=0)return;
    int lane=threadIdx.x%64, row=lane%16, col=blockIdx.x*64+(threadIdx.x/64)*16+row;
    if(col-row>=N)return; // entire wave outside N
    int slot=row<remain?order[base[lo]+first+row]:0;
    const unsigned* a=reinterpret_cast<const unsigned*>(slab+(long long)lo*stride+(Up?0:737280))+(col/2)*(K/4);
    const unsigned* b=x+(Up?slot/6:slot)*(K/4);
    accumulator4 c={0,0,0,0};
    if constexpr(Up){
        using u4=unsigned __attribute__((ext_vector_type(4)));
        for(int k=4*(lane/16);k<K/4;k+=16){
            u4 av=*reinterpret_cast<const u4*>(a+k),bv=*reinterpret_cast<const u4*>(b+k);
            #pragma unroll
            for(int j=0;j<4;j++){unsigned v=(av[j]>>(4*(col%2)))&0x0f0f0f0fu;v|=(v&0x08080808u)*30u;c=__builtin_mxc_mma_16x16x16i8((int)v,(int)bv[j],c);}
        }
    }else{
    for(int k=lane/16;k<K/4;k+=4){
        unsigned v=(a[k]>>(4*(col%2)))&0x0f0f0f0fu;
        // Separate bytes: expand sign bit to the high nibble, without borrowing across lanes.
        v|=(v&0x08080808u)*30u;
        c=__builtin_mxc_mma_16x16x16i8((int)v,(int)b[k],c);
    }
    }
    if(row<remain){int n=col-row+4*(lane/16);for(int j=0;j<4;j++)y[slot*N+n+j]=c[j];}
}
extern "C" int grouped_up(char* slab,int* ids,int* base,int* counts,int* order,unsigned*x,float*scale,float*prob,int*dot,float*h,float*mx,int m,S st){
    grouped_dot<288,5120,true><<<dim3(5,(6*m+15)/16+384),256,0,st>>>(slab,base,counts,order,x,dot);
    slot_gate<<<6*m,256,0,st>>>(slab,ids,stride,dot,scale,prob,h,mx,144);return mcGetLastError();
}
extern "C" int grouped_down(char* slab,int* base,int* counts,int* order,float*h,float*mx,signed char*q,float*sc,int*dot,int m,S st){
    gate_quant<<<6*m,256,0,st>>>(h,mx,q,sc,144);
    grouped_dot<5120,144,false><<<dim3(80,(6*m+15)/16+384),256,0,st>>>(slab,base,counts,order,(unsigned*)q,dot);
    return mcGetLastError();
}
