"""Pointwise FP64 GGA contractions for four independent probe perturbations."""
from cpks_gpu import cp
import numpy as np

_kernel=cp.RawKernel(r'''
extern "C" __global__ void point_gga(
 const double* __restrict__ rho,const double* __restrict__ d1,
 const double* __restrict__ d2,const double* __restrict__ w,
 const double* __restrict__ fw,const double* __restrict__ xc,
 double* __restrict__ f,double* __restrict__ energy,double* __restrict__ cube,
 int n,int pitch){
 int t=blockIdx.x*blockDim.x+threadIdx.x;
 if(t>=n)return;
 double wt=w[t];
 const double rs=xc[pitch+t],ss=xc[2*pitch+t],rrr=xc[3*pitch+t],
 rrs=xc[4*pitch+t],rss=xc[5*pitch+t],sss=xc[6*pitch+t],
 rrrr=xc[7*pitch+t],rrrs=xc[8*pitch+t],rrss=xc[9*pitch+t],
 rsss=xc[10*pitch+t],ssss=xc[11*pitch+t];
 double a[4],b[4],dg[4][3],q[4];
 #pragma unroll
 for(int i=0;i<4;i++){
    const int offset=4*i*n+t;
    double x=d1[offset],y=0,c=0;
    #pragma unroll
    for(int l=0;l<3;l++){
        double v=d1[offset+(l+1)*n];
        dg[i][l]=v;
        y+=2*v*rho[(l+1)*n+t];
        c+=v*v;
    }
    a[i]=x;b[i]=y;q[i]=rs*x+ss*y;
    double vr=.5*(rrr*x*x+2*rrs*x*y+rss*y*y)+rs*c;
    double vs=.5*(rrs*x*x+2*rss*x*y+sss*y*y)+ss*c;
    double e=(rrrr*x*x*x*x+4*rrrs*x*x*x*y+6*rrss*x*x*y*y+
              4*rsss*x*y*y*y+ssss*y*y*y*y)/24;
    e=(e+.5*c*(rrs*x*x+2*rss*x*y+sss*y*y+ss*c))*wt;
    #pragma unroll
    for(int l=0;l<4;l++){
        double z=wt*(l==0?vr:2*(rho[l*n+t]*vs+dg[i][l-1]*q[i]));
        double h=0;
        #pragma unroll
        for(int j=0;j<4;j++)h+=fw[(4*l+j)*n+t]*d2[offset+j*n];
        e+=(z+.5*h)*d2[offset+l*n];
        f[offset+l*n]=z+h;
    }
    energy[i*n+t]=e;
 }
 double dots[4][4];
 #pragma unroll
 for(int i=0;i<4;i++){
    #pragma unroll
    for(int j=0;j<4;j++){
        double s=0;
        #pragma unroll
        for(int l=0;l<3;l++)s+=dg[i][l]*dg[j][l];
        dots[i][j]=s;
    }
 }
 #pragma unroll
 for(int i=0;i<4;i++){
    #pragma unroll
    for(int j=0;j<4;j++){
        double aa=a[i]*a[j],bb=b[i]*b[j],ab=a[i]*b[j]+a[j]*b[i];
        double r=rrr*aa+rrs*ab+rss*bb;
        double s=rrs*aa+rss*ab+sss*bb;
        #pragma unroll
        for(int k=0;k<4;k++)
            cube[(i*16+j*4+k)*n+t]=wt*(r*a[k]+s*b[k]+2*(
                dots[i][j]*q[k]+dots[j][k]*q[i]+dots[k][i]*q[j]));
    }
 }
}
''','point_gga')

def pointwise(rho,d1,d2,w,fw,xc):
    n=len(w)
    assert rho.shape==(4,n) and d1.shape==d2.shape==fw.shape==(4,4,n)
    assert xc.shape==(12,n) and xc.strides[1]==8
    assert all(x.dtype==cp.float64 for x in (rho,d1,d2,w,fw,xc))
    f=cp.empty((4,4,n))
    e=cp.empty((4,n))
    cube=cp.empty((4,4,4,n))
    args=tuple(cp.ascontiguousarray(x) for x in (rho,d1,d2,w,fw))
    _kernel(((n+127)//128,),(128,),(*args,xc,f,e,cube,np.int32(n),np.int32(xc.strides[0]//8)))
    return f,e.sum(axis=-1),cube.sum(axis=-1)
