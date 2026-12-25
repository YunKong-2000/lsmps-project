"""Run known test velocities and right eigenvectors through the actual iterative code."""
from pathlib import Path
import argparse,subprocess
import numpy as np
from dam_reference import save
from pressure_report import table

def run(root,exe):
    tests=[]
    ids=np.arange(32**2)
    seed=np.r_[np.sin(7.12*ids+.17),np.cos(3.71*ids+.31)]
    for mode,name in enumerate(['independent','edge','affine']):
        for repair in [0,16]:
            path=root/'spectra'/'n32_j0'/(name+('_exact_repair' if repair else '')+'.npz')
            fields=np.load(path)
            for source,q in [('seed',seed),('lead',fields['lead'].real),('worst',fields['worst'])]:
                tests.append((f'{name}_{repair}_{source}',mode,repair,0,q))
    for repair in [0,16]:
        tests.append((f'adjoint_{repair}_seed',0,repair,64,seed))
        tests.append((f'adjoint_{repair}_worst',0,repair,64,
                      np.load(root/'spectra/n32_j0/edge_exact_repair.npz')['worst']))
    tasks=''.join(f'{tag} {mode} {repair} {cg} '+' '.join(map(str,q))+'\n' for tag,mode,repair,cg,q in tests)
    with (root/'iterations.csv').open('w') as stream:
        subprocess.run([exe,'cases'],input=tasks,text=True,stdout=stream,check=True)
    rows=table(root/'iterations.csv')
    summary=[]
    for name,*_ in tests:
        r=[v for v in rows if v['name']==name]
        assert len(r)==180
        factors=np.array([float(v['gain']) for v in r])
        summary.append(dict(name=name,first=factors[0],gain180=np.prod(factors),
             max_growth=max(np.cumprod(factors)),late_gain=np.exp(np.log(factors[-40:]).mean()),
             max_step=factors.max(),max_pressure_gain=max(float(v['pressure_gain']) for v in r),
             max_repair_gain=max(float(v['repair_gain']) for v in r)))
    save(summary,root/'iteration_summary.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--exe',type=Path,default=Path('build/mac/iterate_projection'))
    a=p.parse_args()
    run(a.root,a.exe)
