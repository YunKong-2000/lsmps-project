"""Build frozen projection matrices from the actual C++ graph and independent dense factorizations."""
import argparse,subprocess,tempfile
from pathlib import Path
import numpy as np
import scipy.linalg as la
from dam_reference import save

def acquire(exe,side,jitter):
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'factors.bin'
        subprocess.run([exe,'cases',str(side),str(jitter),path],check=True)
        with path.open('rb') as f:
            n,nw,m=map(int,np.fromfile(f,np.int32,3))
            def arr(*shape):
                return np.fromfile(f,np.float64,int(np.prod(shape))).reshape(shape)
            xy=arr(2,n)
            ids=arr(m).astype(int)
            A=arr(m,m);G=arr(2*n,m);H=arr(2*n,nw);W=arr(m,nw)
            cols=arr(2*n,n+nw+2*m).T
            C=cols[:n+nw]
            edge=cols[n+nw:n+nw+m];affine=cols[n+nw+m:]
            actions=arr(3,8,2*n)
            assert not f.read(1)
    return xy,ids,A,G,H,W,C,edge,affine,actions


def mul(a,b):
    # Use BLAS directly on macOS. Also check matrix entries and residuals.
    if b.ndim==1:
        return la.blas.zgemv(1.,a,b) if np.iscomplexobj(b) else la.blas.dgemv(1.,a,b)
    return la.blas.dgemm(1.,a,b)

def analyze(exe,out,side,jitter):
    xy,ids,A,G,H,W,C,edge,affine,tests=acquire(exe,side,jitter)
    n=side**2
    I=np.eye(2*n)
    N=C[n:]/.25
    D=C[ids]
    B=D-mul(W,N)
    M=np.vstack([D,C[n:]])
    M=M[np.linalg.norm(M,axis=1)>1.e-14]
    C=C[np.linalg.norm(C,axis=1)>1.e-14]
    left,s,right=la.svd(M,full_matrices=False)
    keep=s>s[0]*max(M.shape)*np.finfo(float).eps
    V=right[keep]
    P=I-mul(V.T,V)
    # Optional full surface-divergence repair is a distinct space.
    Q=la.null_space(C)
    R=mul(Q,Q.T)
    base=dict(side=side,jitter=jitter,points=n,rank=int(sum(keep)),constraints=M.shape[0],
              repair_rank=2*n-Q.shape[1],smin=min(s[keep]),smax=max(s),cond_C=max(s)/min(s[keep]))
    path=out/f'n{side}_j{jitter:g}'
    path.mkdir(exist_ok=True)
    u=tests[:,0].T
    gravity=np.r_[np.zeros(n),-np.ones(n)]
    h=1/side
    hydro=(1-h*.5-xy[1,ids])/h
    # Pressure and wall reactions for unit gravitational acceleration and dt=1.
    mult=mul(left[:,keep],mul(V,gravity)/s[keep])
    exact=-mult[:len(ids)]
    edge_error=la.norm(mul(P,gravity))/la.norm(gravity)
    row=dict(**base,adjoint_rel=la.norm(mul(P,P)-P)/la.norm(P),
             divergence_rel=la.norm(mul(M,P))/la.norm(M),gravity_retained=edge_error,
             adjoint_hydro_p_error=la.norm(exact-hydro)/la.norm(hydro),
             raw_adjoint_gradient_error=la.norm(-mul(D.T,hydro)-gravity)/la.norm(gravity),
             max_energy_gain=la.eigvalsh(mul(P.T,P),subset_by_index=[2*n-1,2*n-1])[0],
             cg4096_relative=la.norm(mul(P,u)-tests[:,7].T)/la.norm(u))
    assert row['adjoint_rel']<1.e-10 and row['divergence_rel']<1.e-10
    # The best admissible wall reaction for hydrostatic pressure.
    wall=M[len(ids):]
    diff=gravity+mul(D.T,hydro)
    reactions=la.lstsq(wall.T,diff)[0]
    row['best_boundary_rel']=la.norm(diff-mul(wall.T,reactions))/la.norm(gravity)
    row['pressure_nullity']=len(M)-int(sum(keep))
    # A positive diagonal, A=-L_f. No nonlinear wall trace or collision in this experiment.
    F=I-mul(H,N)
    records=[];eig=[];powers=[];add=[]
    for j,name in enumerate(['independent','edge','affine']):
        S=(B,edge,affine)[j]
        K=F+mul(G,la.solve(A,S))
        truth=tests[:,j+1].T
        err=la.norm(mul(K,u)-truth)/la.norm(u)
        assert err<1.e-6,(side,jitter,name,err)
        repaired=tests[:,j+4]
        add.append(dict(side=side,jitter=jitter,mode=name,relative_action_error=err,
                  additivity16=la.norm(repaired[2]-repaired[0]-repaired[1])/la.norm(u[:,2]),
                  exact_repair_vs_16=la.norm(mul(R,truth)-repaired.T)/la.norm(u)))
        for repair in [False,True]:
            T=mul(R,K) if repair else K
            # The nonzero spectrum of R K is that of Q^T K Q.
            if repair:
                e,Lvec=la.eig(mul(mul(Q.T,K),Q))
                lead=mul(Q,Lvec[:,np.argmax(abs(e))])
                e=np.r_[e,np.zeros(2*n-len(e))]
            else:
                e,Lvec=la.eig(K)
                lead=Lvec[:,np.argmax(abs(e))]
            k=int(np.argmax(abs(e)))
            ld=e[k]
            lead_res=la.norm(mul(T,lead)-ld*lead)/la.norm(lead)
            assert lead_res<1.e-6
            gram=mul(T.T,T)
            vals,vec=la.eigh(gram,subset_by_index=[2*n-1,2*n-1])
            sv=np.sqrt(vals)
            w=vec[:,0]
            assert abs(la.norm(mul(T,w))-sv[0])<1.e-8
            assert la.norm(mul(gram,w)-vals[0]*w)<1.e-7
            defect=la.norm(mul(T,T)-T)/la.norm(T)
            normal=la.norm(mul(T.T,T)-mul(T,T.T))/la.norm(T)**2
            atwall=(xy[0]<2*h)|(xy[0]>1-2*h)|(xy[1]<2*h)
            wallfrac=np.sum(abs(lead.reshape(2,n)[:,atwall])**2)/np.sum(abs(lead)**2)
            tag=name+('_exact_repair' if repair else '')
            records.append(dict(**base,operator=tag,rho=abs(ld),real=ld.real,imag=ld.imag,
               eigen_residual=lead_res,unstable=int(sum(abs(e)>1+1.e-7)),unit=int(sum(abs(e-1)<1.e-7)),
               sigma=sv[0],energy_gain=sv[0]**2,idempotence=defect,non_normality=normal,
               wall_energy=wallfrac,wall_share=atwall.mean(),
               gravity_retained=la.norm(mul(T,gravity))/la.norm(gravity)))
            for val in e:eig.append(dict(operator=tag,real=val.real,imag=val.imag))
            if side in (12,16,32):
                np.savez(path/(tag+'.npz'),xy=xy,lead=lead,worst=w)
            y=np.column_stack([w,u[:,0]/la.norm(u[:,0]),lead.real/la.norm(lead.real)])
            if side<=16:
                mat=np.eye(2*n)
                for step in (1,2,4,8,16,32,64):
                    mat=T.copy() if step==1 else mul(mat,mat)
                    powers.append(dict(operator=tag,step=step,norm=la.svdvals(mat)[0]))
            for step in range(1,181):
                y=mul(T,y)
                if step in (1,2,4,8,16,32,64,90,180):
                    powers.append(dict(operator=tag,step=step,one_step_singular=la.norm(y[:,0]),
                                       seed=la.norm(y[:,1]),leading_real=la.norm(y[:,2])))
            print(side,tag,round(abs(ld),6),round(sv[0],5),round(wallfrac,4),flush=True)
    save(records,path/'spectrum.csv');save(eig,path/'eigenvalues.csv')
    save(add,path/'check.csv');save(powers,path/'powers.csv');save([row],path/'orthogonal.csv')
    return records,row,add


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--exe',type=Path,default=Path('build/mac/projection_matrix'))
    p.add_argument('--sizes',type=int,nargs='+',default=[8,12,16,24,32])
    p.add_argument('--jitter',type=float,default=0.)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    spectra=[];orth=[];checks=[]
    for side in args.sizes:
        records,row,add=analyze(args.exe,args.out,side,args.jitter)
        spectra.extend(records);orth.append(row);checks.extend(add)
        save(spectra,args.out/'spectrum.csv');save(orth,args.out/'orthogonal.csv');save(checks,args.out/'check.csv')
