"""Separate pressure/repair mismatch from nonorthogonality of exact frozen projections."""
from pathlib import Path
import argparse
import numpy as np
from scipy import linalg as la
from projection_spectrum import acquire,mul
from dam_reference import save


def study(exe,side):
    xy,ids,A,G,H,W,C,edge,affine,_=acquire(exe,side,0.)
    n=side**2
    I=np.eye(2*n)
    N=C[n:]/.25
    D=C[ids]
    wall=mul(W,N)
    F=I-mul(H,N)
    Q=la.null_space(C)
    result=[]
    for name,B in [('independent',D-wall),('edge',edge),('affine',affine)]:
        K=F+mul(G,la.solve(A,B))
        # Use the actual PPE divergence instead of the legacy rows in
        # this counterfactual matrix only. The free and normal rows stay fixed.
        alt=C.copy()
        alt[ids]=B+wall
        for kind,Z in [('legacy',Q),('matched',la.null_space(alt))]:
            ZtK=mul(Z.T,K)
            restricted=mul(ZtK,Z)
            nonzero=la.eigvals(restricted)
            T=mul(Z,ZtK)
            gram=mul(ZtK,ZtK.T)
            sigma=np.sqrt(la.eigvalsh(gram,subset_by_index=[len(gram)-1,len(gram)-1])[0])
            diff=la.norm(mul(T,T)-T)/la.norm(T)
            res=la.norm(mul(K,Z)-Z)/la.norm(Z)
            if kind=='matched':assert diff<1.e-9 and res<1.e-9
            result.append(dict(side=side,mode=name,repair=kind,rho=max(abs(nonzero)),sigma=sigma,
                               idempotence=diff,null_error=res,null_dim=Z.shape[1],
                               unstable=sum(abs(nonzero)>1+1.e-7)))
            print(side,name,kind,result[-1]['rho'],sigma,diff,flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--exe',type=Path,default=Path('build/mac/projection_matrix'))
    args=p.parse_args()
    rows=[]
    for n in (12,16,32):
        rows.extend(study(args.exe,n))
        save(rows,args.out/'matched.csv')
