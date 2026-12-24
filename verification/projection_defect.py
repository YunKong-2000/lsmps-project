"""Exact algebraic budget of the old LSMPS projection on raw dam snapshots."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from impact_replay import replay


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
    D=sp.hstack([dx@E,dy@E],format='csr')[active]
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
                min_repair_gain=max(np.linalg.norm(ortho_test,axis=0)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('snapshots',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    rows=[replay(args.snapshots,i,diagnostic=operators) for i in (1,29,60,78,95,96,98,99)]
    with args.output.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for row in rows: print(*(f'{v:.4g}' for v in row.values()))
