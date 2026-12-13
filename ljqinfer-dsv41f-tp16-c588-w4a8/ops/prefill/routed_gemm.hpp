// Preparation, not the serving path. Rank owns N output channels (TP column).
__global__ void expand(const unsigned char* packed,signed char* w,int N,int K){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=N*K/2)return;
 unsigned z=packed[t];int i=t/K*2*K+t%K;
 w[i]=(z&15)^8; w[i]-=8;w[i+K]=(z>>4)^8;w[i+K]-=8;
}
inline mcblasStatus_t routed_gemm(mcblasHandle_t h,const signed char* w,const signed char* x,int* y,int M,int N,int K){
 int one=1,zero=0;return mcblasGemmEx(h,MCBLAS_OP_T,MCBLAS_OP_N,N,M,K,&one,w,MACA_R_8I,K,x,MACA_R_8I,K,&zero,y,MACA_R_32I,N,MCBLAS_COMPUTE_32I,MCBLAS_GEMM_DEFAULT);
}
