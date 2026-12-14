#include <cutlass/gemm/device/gemm_splitk_parallel.h>
using namespace cutlass;
template<int M,int N,int W>
int run(const double *a,const double *b,double *c,int m,int n,int k,int split,void *ws,size_t capacity,cudaStream_t stream){
    using Op=gemm::device::GemmSplitKParallel<double,layout::ColumnMajor,double,layout::RowMajor,
        double,layout::RowMajor,double,arch::OpClassSimt,arch::Sm80,gemm::GemmShape<M,N,8>,
        gemm::GemmShape<W,32,8>,gemm::GemmShape<1,1,1>>;
    typename Op::Arguments args({m,n,k},{a,m},{b,n},{c,n},{c,n},{1.,0.},split);
    if(Op::get_workspace_size(args)>capacity)return -1;
    Op op;
    return int(op(args,ws,stream));
}
extern "C" int compute(int mode,const double *a,const double *b,double *c,int m,int n,int k,int split,void *ws,size_t capacity,cudaStream_t stream){
    if(mode==0)return run<64,64,32>(a,b,c,m,n,k,split,ws,capacity,stream);
    if(mode==1)return run<32,64,16>(a,b,c,m,n,k,split,ws,capacity,stream);
    return run<64,32,16>(a,b,c,m,n,k,split,ws,capacity,stream);
}
