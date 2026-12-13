#include <mcr/mc_runtime.h>
#include <cstdint>
#include <mctlassEx/mctlassEx.h>
#include <cstdio>
#include <initializer_list>
#define TRY(x) do{auto e=(x);if(e){printf("line %d status %d\n",__LINE__,int(e));return 1;}}while(0)
int main(){mctlassExHandle_t h;TRY(mctlassExHandleCreate(&h));for(int m:{8192,12288})for(int down:{0,1})for(int packed:{0,1}){
 int k=down?2304:5120,n=down?5120:4608,rows=m*6; mctlassExDesc_t d; TRY(mctlassExCreateDesc(&d));mctlassExMatrixLayout_t A,B,C;
 TRY(mctlassExMatrixLayoutCreate(&A,MCTLASS_EX_DATATYPE_INT8,down?rows:m,k,k));TRY(mctlassExMatrixLayoutCreate(&B,packed?MCTLASS_EX_DATATYPE_INT4:MCTLASS_EX_DATATYPE_INT8,n,k,k));TRY(mctlassExMatrixLayoutCreate(&C,MCTLASS_EX_DATATYPE_BF16,rows,n,n));
 auto order=MCTLASS_EX_ORDER_ROW_MAJOR;for(auto L:{A,B,C})TRY(mctlassExMatrixLayoutSetAttribute(L,MCTLASS_EX_MATRIX_LAYOUT_ORDER,&order,sizeof(order)));
 auto ep=MCTLASS_EX_EPILOGUE_TYPE_AvBv; TRY(mctlassExDescSetAttribute(d,MCTLASS_EX_DESC_EPILOGUE_TYPE,&ep,sizeof(ep)));
 auto alg=MCTLASS_EX_FUSE_MOE_ALGO_DEFAULT;int tile=-1;auto st=mctlassExFuseMoeGemmGetBlocksizeM(h,d,A,B,C,down?1:6,&alg,&tile);
 printf("M=%d op=W%s K=%d N=%d A8 B%d Cbf16 planner_status=%d tile=%d\n",m,down?"2":"13",k,n,packed?4:8,int(st),tile);
 for(auto L:{A,B,C})TRY(mctlassExMatrixLayoutDestroy(L));TRY(mctlassExDestroyDesc(d));}TRY(mctlassExHandleDestroy(h));}
