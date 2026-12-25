"""Check local observation rank on two archived, unmodified states in FP64."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from cloud_quality import data
from dam_reference import read, save


def snapshot(folder,particle):
    x,v=data(folder/'last_accepted.vtp')
    np.testing.assert_array_equal(v['id'],np.arange(len(x)))
    w=read(folder/'walls.csv')
    assert len(x)==4608
    return x/.00625,np.c_[w['x'],w['y']]/.00625,np.c_[w['nx'],w['ny']],particle


def audit(data_in,shift,model):
    x,w,n,i=data_in
    x=x.copy()
    # A tiny coherent translation of the isolated group relative to the wall.
    # This is a frozen sensitivity study, not a replay of the time integrator.
    if i==190:
        x[[190,765,958,1054],1]+=shift
    elif i==1246:
        x[956,1]-=shift
    dx=x-x[i]
    dw=w-x[i]
    r=np.linalg.norm(dx,axis=1)
    s=np.linalg.norm(dw,axis=1)
    d=cKDTree(x).query(w)[0]
    a=np.clip(3.-2*d,0,1)
    factor=a*a*(3-2*a) if model=='continuous' else (d<1.15).astype(float)
    F=(r>0)&(r<3.8)
    W=(factor>0)&(s<3.8)
    u,t=dx[F].T
    B=np.c_[u,t,u*u,u*t,t*t]*(1-r[F,None]/3.8)
    u,t=dw[W].T
    p,q=n[W].T
    wall=np.c_[p,q,2*u*p,t*p+u*q,2*t*q]*(1-s[W,None]/3.8)*np.sqrt(factor[W,None])
    M=np.vstack((B,wall))
    sv=np.linalg.svd(M,compute_uv=False)
    return dict(id=i,perturbation_h=shift,model=model,fluid=int(sum(F)),wall=int(sum(W)),
                wall_rank=np.linalg.matrix_rank(wall),rank=np.linalg.matrix_rank(M),
                min_sv=sv[-1] if len(sv)==5 else 0.,distance_956=r[956],
                distance_5056=d[5056-len(x)],weight_5056=factor[5056-len(x)])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,help='local results/series directory')
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    results=[]
    for folder,i,ds in [('82cb995-refine/h625',190,[0.,1.e-5]),
                        ('801fc7d/gap',1246,[0.,1.e-4,.001])]:
        data_in=snapshot(args.root/folder/'dynamic',i)
        for step in ds:
            for model in ('binary','continuous'):
                row=audit(data_in,step,model)
                results.append(row)
                print(i,step,model,*[round(row[k],9) for k in
                      ['fluid','wall','wall_rank','rank','min_sv','distance_956','weight_5056']])
    save(results,args.out)
