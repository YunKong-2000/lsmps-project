"""Compare the auxiliary solve to independent SciPy assembly and replay close pairs."""
import argparse
from pathlib import Path
import io
import subprocess
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import spsolve
from cloud_quality import data
from dam_reference import read,save
from impact_metrics import volume


def graph(x):
    i,j=cKDTree(x).query_pairs(2.1,output_type='ndarray').T
    i,j=np.r_[i,j],np.r_[j,i]
    d=x[j]-x[i]
    r=np.linalg.norm(d,axis=1)
    w=np.maximum(0,1-r/2.1)**2
    return i,j,d,r,w,np.bincount(i,weights=w,minlength=len(x))


def potential(exe,out):
    # Full lattice, translated with CFL=.04. Use the same known boundary
    # for all tests. No walls, no time integration, no production limiter.
    m=32
    regular=np.indices((m,m)).reshape(2,-1).T.astype(float)
    fs=((regular==0)|(regular==m-1)).any(axis=1)
    _,_,_,r,w,n=graph(regular)
    n0=n.max()
    a,b=np.mgrid[-2:3,-2:3]
    r2=a*a+b*b
    m2=np.sum(r2*np.maximum(0,1-np.sqrt(r2)/2.1)**2)
    rows=[]
    for name in ('regular','local','expansion','compression'):
        x=regular.copy()
        if name=='local':
            u,v=(x/(m-1)).T
            x[:,0]+=.8*np.sin(4*np.pi*u)*np.sin(np.pi*v)**2
        if name=='expansion':x*=1.04
        if name=='compression':x*=.96
        i,j,d,r,w,n=graph(x)
        sub=(np.bincount(i,weights=fs[j]*w,minlength=len(x))>0)&~fs
        source=1.-n/n0
        source[sub]=np.maximum(0,source[sub])
        source[fs]=np.maximum(0,1.-n[fs]/(.9*n0))
        A=(diags(n/.9)-csr_matrix((w,(i,j)),shape=(len(x),len(x))))*(4./m2)
        for gamma in (0.,.02,.04):
            phi=spsolve(A,-gamma*source)
            inc=-2/n0*w*(phi[j]-phi[i])/(r*r)
            ref=np.column_stack([np.bincount(i,weights=v*inc,minlength=len(x)) for v in d.T])
            f=io.StringIO()
            print(len(x),gamma,file=f)
            np.savetxt(f,np.c_[x,fs],fmt=['%.17g','%.17g','%d'])
            test=subprocess.run([exe,'cases','potential'],input=f.getvalue(),text=True,capture_output=True,check=True)
            delta=np.loadtxt(io.StringIO(test.stdout))
            err=np.max(abs(ref-delta))
            np.testing.assert_allclose(delta,ref,atol=1.e-7,rtol=1.e-5)
            inner=(regular.min(axis=1)>=4)&(regular.max(axis=1)<m-4)
            def rms(v):return np.mean((v[inner]/n0-1)**2)**.5
            rows.append(dict(case=name,gamma=gamma,max_error=err,max_proposal_h=np.linalg.norm(delta,axis=1).max(),
                             density_rms_before=rms(n),density_rms_after=rms(graph(x+delta)[-1]),
                             center_change_pct=100*(volume(x+delta,1.,1.5)[0]/volume(x,1.,1.5)[0]-1)))
    save(rows,out/'potential.csv')
    for r in rows:
        if r['gamma']==.04:print(r)


def pairs(exe,root,out):
    info=read(root/'trajectory.csv')
    f=io.StringIO()
    inputs={}
    for rec in info[(info['step']>=902)&(info['step']<=925)]:
        step=int(rec['step'])
        _,a=data(root/f'dynamic/fields/step_{step:08d}.vtp')
        print(step,rec['dt'],file=f)
        q=np.array([a[k] for k in ('pre_shift_x','pre_shift_y','pre_shift_u','pre_shift_v','surface','splash_size')]).T
        np.savetxt(f,q,fmt=['%.17g']*4+['%d']*2)
        inputs[step]=rec
    assert len(inputs)==24
    text=subprocess.run([exe,'cases','pair'],input=f.getvalue(),text=True,capture_output=True,check=True).stdout
    rows=[]
    for line in text.splitlines():
        k,tag,post,mi,mj,slides,minimum=line.split()
        prev=inputs[int(k)]
        if tag=='base':assert abs(float(post)-prev['after'])<1.e-11
        rows.append(dict(step=k,tag=tag,pre=prev['before'],after=float(post),base=prev['after'],
                         delta_h=float(post)-prev['after'],move_i=mi,move_j=mj,slide_proposals=slides,cloud_min=minimum))
    save(rows,out/'pair_replay.csv')
    for t in sorted(set(r['tag'] for r in rows)):
        subset=[r for r in rows if r['tag']==t]
        print(t,len(subset),np.mean([r['delta_h'] for r in subset]),subset[-1]['after'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--exe',type=Path,default=Path('build/mac/shift_replay'))
    parser.add_argument('--dense',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    potential(args.exe,args.out)
    if args.dense:pairs(args.exe,args.dense,args.out)
