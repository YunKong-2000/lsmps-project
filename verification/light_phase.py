"""Check sensitivity to sampling phase on a flat pool without time integration."""
from pathlib import Path
import argparse
import numpy as np
from light_scan import BINS,ANGLES,clearance,filtered
from dam_reference import save


def samples():
    # Infinite straight wall x=0, line y=0 ends at x=0. The finite patch extends
    # beyond the tested support on the liquid side of the contact line.
    grid=np.mgrid[0:9,0:8].reshape(2,-1).T
    water=grid*[1,-1]+[.5,0]
    wall=np.c_[np.zeros(16),np.arange(-10,6)]
    selected=grid.max(axis=1)<=3
    # Rotate the complete geometry to vary the angle relative to screen bins.
    for phase in np.arange(20)/20:
        patch=np.vstack([water,wall+[0,phase]])
        rel=patch[None,:,:]-water[selected,None,:]
        i,j=np.nonzero((np.linalg.norm(rel,axis=2)<3.1)&(np.linalg.norm(rel,axis=2)>1.e-8))
        for angle in np.arange(20)*.59:
            c=np.cos(np.deg2rad(angle));s=np.sin(np.deg2rad(angle))
            yield phase,angle,grid[selected],i,rel[i,j]@np.array([[c,s],[-s,c]])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    groups=list(samples())
    n=sum(len(a[2]) for a in groups)
    idx=np.concatenate([k*len(z[2])+z[3] for k,z in enumerate(groups)])
    dr=np.vstack([z[4] for z in groups])
    g=np.vstack([z[2] for z in groups])
    expected=g[:,1]==0
    contact=expected&(g[:,0]==0)
    rows=[]
    for b in BINS:
        _,dist=next(clearance(n,idx,dr,b,[2.1]))
        _,count=next(filtered(dist,.5,[15]))
        for cut in ANGLES:
            surface=count*360>cut*b
            rows.append(dict(bins=b,angle=cut,contact_missed=sum(contact&~surface),contact_total=sum(contact),
                             other_missed=sum(expected&~contact&~surface),interior_fp=sum(~expected&surface),
                             min_contact_angle=min(count[contact])*360/b,max_contact_angle=max(count[contact])*360/b))
    save(rows,args.output)


if __name__=='__main__':main()
