"""Adapt the Libxc 7.0.0 unpolarized kernel for direct evaluation on CPU."""
from pathlib import Path
import subprocess,re,os
os.chdir(Path(__file__).resolve().parent)
src=Path('hyb_gga_xc_wb97.c').read_text()
body=src.split('func_lxc_unpol(',1)[1].split('{',1)[1].split('\n}',1)[0]
body=re.sub(r'  if\(out->.*\n    out->.*?\+= (\w+);','',body)
body=re.sub(r'  assert.*\n  params = .*;', '  params = &par;',body)
body=body.replace('p->zeta_threshold','1.e-14').replace('p->dens_threshold','1.e-14').replace('p->cam_omega','0.25')
out=src[:src.index('#define')]+'''
// Adapted for closed-shell wB97X-D3. Output is functional derivatives, orders 2 to 4.
#include <math.h>
#define M_CBRT2 cbrt(2.)
#define M_CBRT3 cbrt(3.)
#define M_CBRT4 cbrt(4.)
#define POW_1_3 cbrt
#define POW_3_2(x) ((x)*sqrt(x))
#define my_piecewise3(c,a,b) ((c)?(a):(b))
typedef struct {double c_x[5],c_ss[5],c_ab[5];} gga_xc_wb97_params;
static gga_xc_wb97_params par={{.804272,.698900,.508940,-3.744903,10.060790},
{1.,-4.868902,21.295726,-36.020866,19.177018},
{1.,2.433266,-15.446008,17.644390,-8.879494}};
void eval4(int n,double *r,double *s,double *y){
#pragma omp parallel for
for(int i=0;i<n;i++){
double *rho=r+i,*sigma=s+i;
if(*rho<1.e-14)continue;
'''+body+'\n'
for i,t in enumerate(re.findall(r'out->.*?\+= (\w+);',src.split('func_lxc_unpol(',1)[1].split('\n}',1)[0])[3:]):
    out+=f'y[{i}*n+i]={t};\n'
out+='}}\n'
wide=out[out.index('void eval4'):].replace('eval4(','eval4wide(').replace('  double t','  long double t').replace('double *rho=r+i,*sigma=s+i;', 'long double rr=r[i],ss=s[i],*rho=&rr,*sigma=&ss;')
wide=re.sub(r'\b(sqrt|exp|log|pow|erf)\(',r'\1l(',wide)
Path('lxc.c').write_text(out+wide)
subprocess.run('gcc -shared -fPIC -O3 -fopenmp lxc.c -lm -o lxc.so'.split(),check=True)
