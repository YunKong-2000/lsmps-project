"""SVD versus truncated matrix-free pressure projections, identical dam predictors."""
from pathlib import Path
import subprocess,argparse,tempfile
import scipy.linalg as la
import numpy as np
from pressure_events import load
from projection_spectrum import mul
from dam_reference import save


def analyze(root,out,exe):
    states,h=load(root)
    rows=[]
    for time in (.40,.425,.45,.5,.55,.6):
        f=states[np.argmin(abs(states['t']-time))]
        n=len(f['xp']);nt=n+len(f['q'])
        u=np.r_[f['up'],f['vp']]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'C.bin'
            subprocess.run([exe,'cases',str(h),root/'pressure_steps.bin',str(f['step']),path],check=True)
            with path.open('rb') as stream:
                raw=np.fromfile(stream,np.float64,nt*2*n).reshape(2*n,nt).T
                active=np.linalg.norm(raw,axis=1)>1.e-14
                assert np.all(active[:n]==(f['fs']==0))
                matrix=raw[active]
                L,s,R=la.svd(matrix,full_matrices=False)
                use=s>max(matrix.shape)*np.finfo(float).eps*s[0]
                z=mul(R[use],u)
                exact=u-mul(R[use].T,z)
                press=np.zeros(nt)
                press[active]=-1000*h/f['dt']*mul(L[:,use],z/s[use])
                bnorm=la.norm(mul(matrix,u))
                common=dict(step=f['step'],t=f['t'],rank=sum(use),rows=len(matrix),cond=s[0]/s[use][-1])
                for limit in (0,64,192,4096):
                    if limit==0:vel=exact;p=press[:n];iterations=0;line=1.
                    else:
                        v=np.fromfile(stream,np.float64,2*nt+n+4)
                        vel=np.r_[v[:n],v[nt:nt+n]];p=v[2*nt:2*nt+n]
                        residual,tol,line,iterations=v[-4:]
                        assert abs(la.norm(mul(matrix,vel))-residual)<1.e-8
                    rows.append(dict(**common,method='SVD' if not limit else f'CG{limit}',iterations=iterations,
                          line=line,energy_ratio=(la.norm(vel)/la.norm(u))**2,
                          orth_error=abs(np.sum(vel*(u-vel)))/la.norm(u)**2,
                          constraint_ratio=la.norm(mul(matrix,vel))/bnorm,
                          velocity_rel=la.norm(vel-exact)/la.norm(u),
                          multiplier_rel=la.norm(p-press[:n])/la.norm(press[:n]),
                          peak_abs_multiplier_kpa=max(abs(p))/1000))
        print(time,len(matrix),sum(use),s[0]/s[use][-1],flush=True)
    save(rows,out/'cloud.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--exe',type=Path,default=Path('build/mac/adjoint_cloud'))
    a=p.parse_args()
    analyze(a.root,a.out,a.exe)
