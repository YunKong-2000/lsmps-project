"""Independent ray-to-point distance implementation of Shibata (2015) §3.4.1."""
from pathlib import Path
import argparse
import numpy as np
from surface_scan import samples, edges, patch
from dam_reference import save

RANGES=(1.8,2.1,2.5,3.1)
RADII=(.40,.45,.50,.55,.60)
BINS=(32,64,128,360)
GAPS=(5,10,15,20,25,30)
ANGLES=tuple(range(30,91,5))


def clearance(n,i,dr,bins,ranges):
    """Minimum perpendicular distance to a forward occluder per ray.
    Accumulate by increasing range. This uses no atan2, asin or interval endpoints.
    """
    a=(np.arange(bins)+.5)*2*np.pi/bins
    c,s=np.cos(a),np.sin(a)
    dist=np.linalg.norm(dr,axis=1)
    result=np.full((n,bins),np.inf)
    prev=0
    for radius in ranges:
        rows=np.flatnonzero((dist>=prev)&(dist<radius))
        for k in range(0,len(rows),4096):
            j=rows[k:k+4096]
            x,y=dr[j,0,None],dr[j,1,None]
            side=np.abs(x*s-y*c)
            side[x*c+y*s < -1.e-12]=np.inf
            np.minimum.at(result,i[j],side)
        yield radius,result
        prev=radius


def filtered(clear,radius,gaps):
    lit=clear>radius+1.e-12
    n,bins=lit.shape
    # Place a dark sample first so the first and last rays are adjacent.
    start=np.argmin(lit,axis=1)
    roll=lit[np.arange(n)[:,None],(start[:,None]+np.arange(bins))%bins]
    changes=np.diff(roll.astype(np.int8),axis=1,prepend=np.int8(0),append=np.int8(0))
    row,lo=np.where(changes==1)
    width=np.where(changes==-1)[1]-lo
    for gap in gaps:
        ok=width*360>=gap*bins
        yield gap,np.bincount(row[ok],weights=width[ok],minlength=n).astype(int)


def replay(x,w,s):
    bins=s['light_bins']
    r=s['scan_radius_over_dp']
    _,dist=next(clearance(len(x),*edges(x,w),bins,[r]))
    return next(filtered(dist,s['light_radius_over_dp'],[s['light_gap_deg']]))[1]


def sweep(out):
    train,test=[samples(seeds) for seeds in (range(5),range(10,20))]
    nt,ne=len(train[0]),len(test[0])
    x,w,t=patch('dam',0)
    a,d=edges(x,w)
    i=np.r_[train[3],test[3]+nt,a+nt+ne]
    dr=np.vstack([train[4],test[4],d])
    n=nt+ne+len(t)
    rows=[]
    for b in BINS:
        for r,dist in clearance(n,i,dr,b,RANGES):
            for radius in RADII:
                for gap,y in filtered(dist,radius,GAPS):
                    for angle in ANGLES:
                        pred=y*360>angle*b
                        row=dict(bins=b,range_h=r,radius_h=radius,gap=gap,angle=angle,
                                 regular_errors=int(np.sum(pred[nt+ne:]!=t)))
                        for prefix,actual,flag in [('train',train,pred[:nt]),('test',test,pred[nt:nt+ne])]:
                            truth,kind,contact=actual[:3]
                            fp=np.sum(flag&~truth);fn=np.sum(~flag&truth)
                            row[prefix+'_fp']=fp
                            row[prefix+'_fn']=fn
                            row[prefix+'_miss_contact']=np.sum(contact&~flag)
                            row[prefix+'_error']=.5*(fp/np.sum(~truth)+fn/np.sum(truth))
                        rows.append(row)
        print(b,'directions complete',flush=True)
    save(rows,out)
    for b in BINS:
        pool=[r for r in rows if r['bins']==b]
        print('best',min(pool,key=lambda r:r['train_error']))
        print('reference geometry',min((r for r in pool if r['range_h']==2.1 and r['radius_h']==.5 and
             r['gap']==15),key=lambda r:r['train_error']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    sweep(p.parse_args().output)
