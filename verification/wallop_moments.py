"""Independent SVD, graph-row and single-Neumann-observation checks on the recorded geometry."""
from pathlib import Path
import argparse
import numpy as np
from scipy.spatial import cKDTree
from pressure_events import load
from dam_reference import read,save

EVENTS=[(1495,359,7642),(1906,235,7521),(1907,235,7521),(2389,836,7698)]

def coefficients(B,w,n,method):
    # All five columns refer to a relative, dimensionless basis.
    if method=='graph':
        lap=4*w/np.sum(w[:n]*(B[:n,2]+B[:n,4]))
        for axis in (0,1):
            normal=B[n:,axis]
            den=sum(w[n:]*normal**2)
            k=n+np.flatnonzero(normal)
            if den:lap[k]*=-sum(w[:n]*B[:n,axis])*B[k,axis]/den
        return lap,None,None
    full=method=='quadratic'
    X=B if full else np.c_[B[:,:2],B[:,2]+B[:,4]]
    a=np.sqrt(w)
    fit=np.linalg.pinv(X*a[:,None],rcond=1.e-12)*a
    return (2*(fit[2]+fit[4]) if full else 4*fit[2]),fit,X


def examine(frames,wall,h,k,i,point):
    f=frames[k-int(frames[0]['step'])]
    xy=np.c_[f['xp'],f['yp']]
    where=np.c_[wall['x'],wall['y']]
    wet=cKDTree(xy[f['spray']==0]).query(where)[0]<1.15*h
    target=np.flatnonzero(wall['point']==point).item()
    result=[]
    for R in (3.1,3.8):
        fluid=np.flatnonzero((np.linalg.norm(xy-xy[i],axis=1)<R*h)&(np.arange(len(xy))!=i)&(f['spray']==0))
        n=len(fluid)
        ids=np.flatnonzero((np.linalg.norm(where-xy[i],axis=1)<R*h)&(wet|(np.arange(len(wet))==target)))
        pos=n+np.flatnonzero(ids==target).item()
        x,y=((np.vstack([xy[fluid],where[ids]])-xy[i])/h).T
        B=np.c_[x,y,x*x,x*y,y*y]
        nx,ny=wall['nx'][ids],wall['ny'][ids]
        B[n:]=np.c_[nx,ny,2*x[n:]*nx,y[n:]*nx+x[n:]*ny,2*y[n:]*ny]
        w=(1-np.hypot(x,y)/R)**2
        if pos>=len(w):raise ValueError('target outside support')
        data=np.r_[f['p'][fluid]-f['p'][i],f['q'][ids]]
        for method in ('quadratic','radial','graph'):
            dry=w.copy();dry[pos]=0
            l0,fit0,X=coefficients(B,dry,n,method)
            l,fit,_=coefficients(B,w,n,method)
            row=dict(step=k,id=i,wall=point,active=int(wet[target]),method=method,range_h=R,
                     distance_h=np.hypot(x[pos],y[pos]),kernel=w[pos],Q_pa=data[pos],
                     coefficient=l[pos]/sum(l[:n]),target_term_pa=l[pos]*data[pos]/sum(l[:n]))
            for key,v in [('off',l0),('on',l)]:
                diag=sum(v[:n])
                row[key+'_diag']=diag
                row[key+'_ratio']=diag/sum(abs(v[:n]))
                row[key+'_pressure_pa']=f['p'][i]+(np.sum(v*data)-h*h*1000/f['dt']*f['div'][i])/diag
                row[key+'_flux_pa']=np.sum(v[n:]*data[n:])/diag
            chosen=l if wet[target] else l0
            moment=np.sum(B*chosen[:,None],axis=0)
            row.update(affine_error=np.linalg.norm(moment[:2]),isotropic_error=abs(moment[2]+moment[4]-4),
                       deviator_error=abs(moment[2]-moment[4]),xy_error=abs(moment[3]))
            if fit is not None:
                sv=np.linalg.svd(X*np.sqrt(w)[:,None],compute_uv=False)
                row['condition']=sv[0]/sv[-1]
                row['bias']=R*np.linalg.norm(fit[:2,:n].sum(axis=1))
                if np.linalg.matrix_rank(X*np.sqrt(dry)[:,None])==X.shape[1]:
                    b=X[pos]
                    corr=np.linalg.solve(X.T@(X*dry[:,None]),b)
                    lev=w[pos]*np.sum(b*corr)
                    residual=data[pos]-np.sum(b*(fit0@data))
                    update=w[pos]*corr*residual/(1+lev)
                    exact=(fit-fit0)@data
                    np.testing.assert_allclose(update,exact,rtol=1.e-8,atol=1.e-6)
                    row.update(leverage=lev,innovation_pa=residual,
                               lap_change_pa=np.sum((l-l0)*data),update_error=max(abs(update-exact)))
                assert max(row['affine_error'],row['isotropic_error'])<1.e-9
            result.append(row)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    a,h=load(args.root)
    assert h==.005
    walls=read(args.root/'walls.csv')
    rows=[]
    for incident in EVENTS:rows.extend(examine(a,walls,h,*incident))
    save(rows,args.out/'moments.csv')
    for r in rows:print(*(r[k] for k in ['step','method','range_h']),*[round(r.get(k,np.nan),5) for k in
        ('kernel','coefficient','target_term_pa','condition','bias','off_ratio','on_ratio','affine_error','isotropic_error','deviator_error','xy_error')])
