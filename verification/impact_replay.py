"""Independent dense-local / sparse-global replay of the FIRST dam instability.

Use snapshots with --field-period well below the smallest dt up to step 100,
no velocity filter, pair dissipation or density control. Before first contact
u* is recoverable from (x* - x_old)/dt. This diagnostic intentionally refuses
to silently extend those assumptions beyond the first unchanged geometry.
"""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from cloud_quality import data


def replay(folder, step, diagnostic=None):
    settings=json.loads((folder/'config.json').read_text())
    h=settings['dp_m']
    rho=settings['rho_kg_m3']
    t=np.genfromtxt(folder/'steps.csv',names=True,delimiter=',')[step-1]
    assert t['step']==step and not t['predictor_clipped'] and not t['expanded']
    dt=t['dt']
    old,_=data(folder/('fields/step_%08d.vtp'%(step-1) if step>1 else 'initial.vtp'))
    x,info=data(folder/('pressure/step_%08d.vtp'%step))
    if step>1:
        _,prior=data(folder/('pressure/step_%08d.vtp'%(step-1)))
    else: prior=info
    u=(x-old)/dt
    n=len(x)
    w=np.genfromtxt(folder/'walls.csv',delimiter=',',names=True)
    walls=np.c_[w['x'],w['y']]
    normals=np.c_[w['nx'],w['ny']]
    wet=cKDTree(x).query(walls)[0]<1.15*h
    walls=walls[wet]
    normals=normals[wet]
    points=np.vstack((x,walls))
    tree=cKDTree(points)
    nw=len(walls)
    # Wall trace and interval limiter applied to each component in the solver.
    traces=[]
    for i in range(n,n+nw):
        j=np.array([k for k in tree.query_ball_point(points[i],3.1*h) if k<n])
        X,Y=((x[j]-points[i])/h).T
        B=np.c_[np.ones(len(j)),X,Y]
        scale=(1-np.hypot(X,Y)/3.1)
        assert np.linalg.matrix_rank(B)==3
        limits=np.array([k for k in tree.query_ball_point(points[i],3.8*h) if k<n])
        traces.append((j,np.linalg.pinv(scale[:,None]*B)[0]*scale,limits))

    def extend(field):
        vv=np.empty((nw,2))
        for i,(j,coef,limits) in enumerate(traces):
            samples=field[limits]
            vv[i]=np.clip(coef@field[j],np.minimum(0,samples.min(0)),np.maximum(0,samples.max(0)))
        return np.vstack((field,vv))

    # Rows in G and L multiply pressure differences and h*Neumann flux.
    # D uses the actual value observations, with a different moment matrix.
    def stencil(i,rad,flux=True,linear=False):
        j=np.array([k for k in tree.query_ball_point(x[i],rad*h) if k!=i])
        X,Y=((points[j]-x[i])/h).T
        B=np.c_[X,Y,X*X,X*Y,Y*Y]
        mask=j>=n
        if flux:
            a,b=normals[j[mask]-n].T
            B[mask]=np.c_[a,b,2*a*X[mask],a*Y[mask]+b*X[mask],2*b*Y[mask]]
        if linear:B=B[:,:2]
        weight=1-np.hypot(X,Y)/rad
        op=np.linalg.pinv(weight[:,None]*B)*weight
        block=op[:2] if linear else np.vstack((op[:2],2*(op[2]+op[4])))
        center=-block[:,~mask if flux else np.ones(len(j),bool)].sum(1)
        return np.r_[i,j],np.column_stack((center,block))

    def matrices(rad,flux=True,linear=False):
        rows=[];cols=[];vals=[]
        for i in range(n):
            j,block=stencil(i,rad,flux,linear)
            rows.extend([i]*len(j));cols.extend(j);vals.extend(block.T)
        return [coo_matrix((a,(rows,cols)),shape=(n,n+nw)).tocsr() for a in np.array(vals).T]
    dx,dy,_=matrices(3.1,False)
    gx,gy,L=matrices(3.1)
    sx,sy=matrices(3.8,True,True)
    def div(v):
        ve=extend(v)
        return (dx@ve[:,0]+dy@ve[:,1])/h
    def project(mask,field,quadratic_surface=False):
        active=~mask
        mat=-L[:,:n][active][:,active]
        lu=splu(mat.tocsc())
        def apply(v):
            q=h*rho/dt*(extend(v)[n:]*normals).sum(1)
            rhs=-h*h*rho/dt*div(v)+L[:,n:]@q
            p=np.zeros(n)
            p[active]=lu.solve(rhs[active])
            vals=np.r_[p,q]
            grad=np.c_[gx@vals,gy@vals]
            if not quadratic_surface:
                grad[mask]=np.c_[sx@vals,sy@vals][mask]
            return p,v-dt/(rho*h)*grad
        p,y=apply(field)
        return p,y,apply

    mask=info['surface']>0
    p,corrected,apply=project(mask,u)
    resid=div(corrected)
    error=np.max(abs(p-info['p_pa']))
    # Independent direct solve and QR/SVD reconstruction vs iterative projection.
    assert error<.001,(step,error)
    print("replay error",step,error,abs(resid[~mask]-info["div_corrected"][~mask]).max(),flush=True)
    np.testing.assert_allclose(resid[~mask],info['div_corrected'][~mask],atol=1.e-5)
    if diagnostic is not None:
        return diagnostic(step,dt,h,rho,u,mask,dx,dy,gx,gy,L,sx,sy,normals,traces,extend,div,p,corrected)
    target=np.argmax(np.where(mask,0,abs(resid)))
    report=dict(step=step,time=t['t'],p_diff_max=error,div_peak_id=target,
                div_before=div(u)[target],div_after=resid[target],p=p[target],
                peak_div=np.max(abs(resid[~mask])))
    # Same pressure, different boundary velocity gradient. This is a local
    # sensitivity test; it makes no prediction about a subsequent moving step.
    p_alt,v_alt,_=project(mask,u,quadratic_surface=True)
    np.testing.assert_allclose(p_alt,p)
    report.update(quadratic_surface_peak=np.max(abs(div(v_alt)[~mask])),
                  quadratic_surface_at_target=div(v_alt)[target])
    # Same predictor and velocities; switching labels changes both the
    # pressure rows and the choice of pressure gradient on those particles.
    oldmask=prior['surface']>0
    if np.any(mask!=oldmask):
        p2,y2,_=project(oldmask,u)
        common=~mask & ~oldmask
        report.update(flip_ids=' '.join(str(i) for i in np.flatnonzero(mask!=oldmask)),
                      held_peak_div=np.max(abs(div(y2)[~oldmask])),held_p=p2[target],
                      held_pmin=p2.min(),peak_du=np.linalg.norm(corrected-y2,axis=1).max())
        report.update(common_peak=np.max(abs(resid[common])),
                      held_common_peak=np.max(abs(div(y2)[common])),
                      common_rms=np.mean(resid[common]**2)**.5,
                      held_common_rms=np.mean(div(y2)[common]**2)**.5)
        for idx in np.flatnonzero(mask!=oldmask):
            mixed=mask.copy()
            mixed[idx]=oldmask[idx]
            p3,y3,_=project(mixed,u)
            report[f'hold_{idx}_common_rms']=np.mean(div(y3)[common]**2)**.5
            report[f'hold_{idx}_pmin']=p3.min()
    # Finite-horizon, frozen-cloud tangent response around u*. No advection.
    # Each application recenters the perturbation at the same background.
    for i in (46,94,143):
        gains=[]
        for direction in (0,1):
            v=np.zeros_like(u)
            v[i,direction]=1
            for _ in range(5):
                v=(apply(u+1e-7*v)[1]-corrected)/1e-7
            gains.append(np.linalg.norm(v))
        report[f'gain5_{i}']=max(gains)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    args=p.parse_args()
    records=[replay(args.directory,k) for k in (1,29,60,78,95,96,98,99)]
    with (args.directory/'replay.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in records for k in row)))
        writer.writeheader()
        writer.writerows(records)
    for row in records:print(row)
