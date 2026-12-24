"""Exact algebraic budget of the old LSMPS projection on raw dam snapshots."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from impact_replay import replay


def lattice_symbols():
    """Dimensionless interior symbols on the infinite square lattice, ky=0."""
    a,b=np.mgrid[-3:4,-3:4]
    r=np.hypot(a,b)
    use=(r>0)&(r<3.1)
    x,y=a[use],b[use]
    w=1-r[use]/3.1
    fit=np.linalg.pinv(w[:,None]*np.c_[x,y,x*x,x*y,y*y])*w
    for cells in (64,16,8,4,3,2):
        phase=np.exp(2j*np.pi*x/cells)-1
        gx,gy,xx,_,yy=np.sum(fit*phase,axis=1)
        lap=2*(xx+yy)
        dg=gx**2+gy**2
        print(f'period={cells} h, L={lap.real:.7g}, DG={dg.real:.7g}, '
              f'longitudinal gain={abs(1-dg/lap):.7g}')
    assert abs(dg)<1.e-24 and abs(lap)>.1


def repair(C,velocity,h,n):
    """Explicit SciPy normal matrix for a frozen cloud, 16 CR iterations."""
    A=C@C.T
    r=C@velocity
    initial=np.sum(r*r)
    z=np.zeros_like(r)
    p=w=0.
    previous=None
    for _ in range(16):
        if np.sum(r*r)<=max(1.e-26*n,1.e-12*initial):
            break
        q=A@r
        value=np.sum(r*q)
        beta=value/previous if previous is not None else 0.
        p,w=r+beta*p,q+beta*w
        alpha=value/(np.sum(w*w))
        z+=alpha*p
        r-=alpha*w
        previous=value
    out=velocity-C.T@z
    scale=np.sqrt(n)*h
    assert np.linalg.norm(out)<=np.linalg.norm(velocity)+1.e-10
    return out,np.sqrt(initial)/scale,np.linalg.norm(C@out)/scale


def operators(step,dt,h,rho,u,mask,dx,dy,gx,gy,L,sx,sy,normals,traces,extend,div,p,corrected):
    n=len(mask)
    active=~mask
    rows=np.flatnonzero(active)
    def stack(v):
        return v.T.ravel()
    def vectors(x):
        return x.reshape(2,n).T
    def rms(x):
        return np.linalg.norm(x)/np.sqrt(x.size)
    # Linear extension E with the wall limiter temporarily removed. Compute
    # the exact remainder from the nonlinear limiter on both velocity fields.
    values=[];indices=[];ptr=[0]
    for j,coefs,_ in traces:
        indices.extend(j);values.extend(coefs);ptr.append(len(values))
    E=sp.vstack([sp.eye(n),sp.csr_matrix((values,indices,ptr),shape=(len(traces),n))],format='csr')
    Dall=sp.hstack([dx@E,dy@E],format='csr')
    D=Dall[active]
    high=sp.diags(active.astype(float))
    low=sp.diags(mask.astype(float))
    grad=sp.vstack([high@gx+low@sx,high@gy+low@sy],format='csr')
    G=grad[:,rows]
    Gw=grad[:,n:]
    Lp=L[active][:,rows]
    Lw=L[active][:,n:]
    q=(extend(u)[n:]*normals).sum(axis=1)
    phi=p[active]*dt/(h*rho)
    b=h*div(u)[active]
    before=stack(u)
    after=stack(corrected)
    free_defect=(Lp-D@G)@phi/h
    wall_defect=(Lw-D@Gw)@q/h
    clip=(div(corrected)[active]-D@after/h)-(div(u)[active]-D@before/h)
    linear_residual=(b-Lp@phi-Lw@q)/h
    actual=div(corrected)[active]
    identity=actual-free_defect-wall_defect-clip-linear_residual
    assert np.max(np.abs(identity)) < 1.e-8
    assert np.max(abs(after-(before-G@phi-Gw@q))) < 1.e-10
    # Exact DG with the same fixed wall flux and a linear divergence.
    y=before-Gw@q
    product=(D@G).tocsc()
    direct=splu(product)
    exact=direct.solve(D@y)
    dg=y-G@exact
    # Minimal velocity repair on the same D. This is not a pressure solve.
    dd=splu((D@D.T).tocsc())
    orth=after-D.T@dd.solve(D@after)
    # Compare finite perturbations in the same velocity norm, without
    # changing the active set. Input wall flux held fixed for both tests.
    test=np.zeros((n*2,6))
    test[[46,94,143,n+46,n+94,n+143],np.arange(6)]=1.
    dg_test=test-G@direct.solve(D@test)
    ortho_test=test-D.T@dd.solve(D@test)
    wall=sp.hstack([sp.diags(axis)@E[n:] for axis in normals.T])
    C=sp.vstack([Dall,.25*wall],format='csr')
    fixed,initial,final=repair(C,after,h,n)
    # Response to the same perturbations at frozen q on the old projection.
    old_test=test-G@splu(Lp.tocsc()).solve(D@test)
    return dict(step=step,id=int(rows[np.argmax(abs(actual))]),rms_before=rms(b)/h,
                rms_after=rms(actual),max_after=np.max(abs(actual)),
                rel_operator=sp.linalg.norm(Lp-product)/sp.linalg.norm(Lp),
                interior_rms=rms(free_defect),wall_rms=rms(wall_defect),limiter_rms=rms(clip),
                ppe_rms=rms(linear_residual),budget_error=max(abs(identity)),
                raw_dg_linear_rms=rms(D@dg)/h,raw_dg_clipped_rms=rms(div(vectors(dg))[active]),
                raw_dg_delta_u=max(np.linalg.norm(vectors(dg-before),axis=1)),
                raw_dg_pmax=np.max(abs(exact))*h*rho/dt,
                raw_dg_gain=max(np.linalg.norm(dg_test,axis=0)),
                min_repair_rms=rms(D@orth)/h,min_repair_clipped_rms=rms(div(vectors(orth))[active]),
                min_repair_delta_u=max(np.linalg.norm(vectors(orth-after),axis=1)),
                min_repair_gain=max(np.linalg.norm(ortho_test,axis=0)),
                old_gain=max(np.linalg.norm(old_test,axis=0)),
                linear_before=initial,linear_after=final,
                repair_max_dv=max(np.linalg.norm(vectors(fixed-after),axis=1)),
                repair_div_rms=rms(div(vectors(fixed))[active]))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('snapshots',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--compatible',type=Path,help='matching dynamic directory, first step only')
    args=parser.parse_args()
    lattice_symbols()
    if (args.snapshots/'stabilization.json').exists():
        import json
        cfg=json.loads((args.snapshots/'stabilization.json').read_text())
        assert cfg['projection']=='standard' and cfg['impact_limiter']
        assert cfg['filter']==cfg['pair_viscosity']==cfg['volume_gain']==cfg['reentry']==0
    rows=[replay(args.snapshots,i,diagnostic=operators) for i in (1,29,60,78,95,96,98,99)]
    if args.compatible:
        first=np.genfromtxt(args.compatible/'steps.csv',delimiter=',',names=True,max_rows=1)
        for name in ('linear_before','linear_after','repair_max_dv','repair_div_rms'):
            np.testing.assert_allclose(rows[0][name],first[name],rtol=1.e-5,atol=1.e-9)
    with args.output.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for row in rows: print(*(f'{v:.4g}' for v in row.values()))
