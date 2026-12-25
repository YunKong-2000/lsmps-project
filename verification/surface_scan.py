"""Sweep three geometric tests and a count threshold with identical wall/fluid treatment.
Coordinates are in units of h. Labeled patches do not use any solver labels.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from dam_reference import read,save

RADII=(1.55,1.60,1.65,1.70,1.75,1.8,1.9,2.1,2.3,2.5,2.8,3.1)
THRESHOLDS={'count':(.60,.65,.70,.75,.80,.85,.90,.95),
            'cone':(30,35,40,45,50,55,60,65,70),
            'sector':(40,42,44,46,48,50,52,54,56,58,60),
            'disk':(1,2,3,4,5,6,7,8)}
theta=np.arange(32)*np.pi/16
DIRECTIONS=np.c_[np.cos(theta),np.sin(theta)]


def edges(x,other):
    allpoints=np.vstack([x,other])
    pairs=cKDTree(x).sparse_distance_matrix(cKDTree(allpoints),3.8,output_type='coo_matrix')
    sel=pairs.data>1.e-10
    return pairs.row[sel],allpoints[pairs.col[sel]]-x[pairs.row[sel]]


def features(n,i,dr,r):
    d=np.linalg.norm(dr,axis=1)
    use=(d<r)&(d>1.e-10)
    i,dr,d=i[use],dr[use],d[use]
    nx=-np.bincount(i,dr[:,0]/d,minlength=n)
    ny=-np.bincount(i,dr[:,1]/d,minlength=n)
    norm=np.hypot(nx,ny)
    xx,yy=np.mgrid[-4:5,-4:5]
    n0=np.sum(xx**2+yy**2<r*r)-1
    count=np.bincount(i,minlength=n)
    alpha=(nx[i]*dr[:,0]+ny[i]*dr[:,1])/(np.maximum(norm[i],1.e-10)*d)
    maximum=np.full(n,-1.)
    np.maximum.at(maximum,i,alpha)
    maximum[(norm<=1.e-10)&(count!=0)]=1.
    # A bit remains open if no neighbor covers the tangent disk center.
    closed=np.zeros(n,dtype=np.uint32)
    mincos=np.ones(n)
    for k,(a,b) in enumerate(DIRECTIONS):
        dot=dr[:,0]*a+dr[:,1]*b
        best=np.full(n,-1.)
        np.maximum.at(best,i,(dot+1.e-12*r)/d)
        mincos=np.minimum(mincos,best)
        hit=r*dot>=d*d-1.e-12*r*r
        closed[i[hit]]|=np.uint32(1<<k)
    bits=~closed
    runs=np.zeros(n,dtype=int)
    for length in range(1,33):
        runs[bits!=0]=length
        bits&=(bits>>1)|(bits<<31)
        if not np.any(bits):break
    return count/n0,maximum,runs,mincos


def labels(features,method,value):
    count,cosine,runs,mincos=features
    if method=='sector':return mincos<np.cos(np.deg2rad(value))
    if method=='count':return count<value
    if method=='cone':return cosine<np.cos(np.deg2rad(value))
    return runs>=value


def patch(kind,seed):
    rng=np.random.default_rng(seed)
    nx=24
    ny=2 if kind=='sheet' else 12
    i,j=np.meshgrid(np.arange(nx),np.arange(ny))
    i,j=i.ravel(),j.ravel()
    x=np.c_[i+.5,j+.5]
    wall=np.empty((0,2))
    if kind in ('pool','wall_gap','dam'):
        wall=np.array([(a+.5,0) for a in range(nx+(8 if kind=='dam' else 0))]+
                      [(0,b+.5) for b in range(17)]+
                      ([] if kind=='dam' else [(nx,b+.5) for b in range(17)]))
        truth=(j==ny-1)|((kind=='dam')&(i==nx-1))
        if kind=='wall_gap':
            # A corner locally stretched away from a solid, no physical air hole.
            x+=.73*np.exp(-x/2.)
    elif kind=='circle':
        layers=[np.zeros((1,2))]
        for radius in range(1,10):
            a=2*np.pi*np.arange(6*radius)/(6*radius)+rng.random()
            layers.append(radius*np.c_[np.cos(a),np.sin(a)])
        x=np.vstack(layers)
        truth=np.zeros(len(x),bool);truth[-54:]=True
    else:
        truth=(j==ny-1)|(j==0)|(i==nx-1)|(i==0)
        a=rng.uniform(0,np.pi)
        x=x@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    if seed!=0:
        x+=rng.uniform(-.15,.15,size=x.shape)
    return x,wall,truth


def samples(seedset):
    off=0
    indices=[];coords=[];truth=[];case=[];contacts=[]
    for kind in ('pool','dam','wall_gap','free','circle','sheet'):
        for seed in seedset:
            x,w,actual=patch(kind,seed)
            i,dr=edges(x,w)
            indices.append(i+off);coords.append(dr);off+=len(x)
            truth.extend(actual);case.extend([kind]*len(x))
            contacts.extend(actual&(cKDTree(w).query(x)[0]<.8) if len(w) else np.zeros(len(x),bool))
    return np.array(truth),np.array(case),np.array(contacts),np.concatenate(indices),np.vstack(coords)


def observed(folder):
    # All neighbors of points inside 3h are present in this 10h audit crop.
    # This is a diagnostic region, never a solver intervention or ground truth.
    import json
    cfg=json.loads((folder/'config.json').read_text())
    h=cfg['dp_m']; width=cfg['geometry']['width_m']
    w=read(folder/'walls.csv')
    wall=np.c_[(w['x']-width)/h,w['y']/h]
    wall=wall[(wall[:,0]>=-7)&(wall[:,1]<=7)]
    a=read(folder/'corner.csv')
    a=a[(a['t']>=.45)&(a['t']<=.575)&(a['splash']==0)]
    off=0;indices=[];coords=[];step=[]
    for rows in np.split(a,np.flatnonzero(np.diff(a['step']))+1):
        x=np.c_[-rows['dx_h'],rows['y_h']]
        sel=(x[:,0]>=-3)&(x[:,1]<=3)
        i,dr=edges(x[sel],np.vstack([x[~sel],wall]))
        indices.append(i+off);coords.append(dr);off+=sum(sel)
        step.extend(rows['step'][sel])
    return np.array(step),np.concatenate(indices),np.vstack(coords)


def sweep(root):
    grids=[samples(seeds) for seeds in (range(5),range(10,20))]
    if root is not None:
        step,i,dr=observed(root)
    output=[]
    for r in RADII:
        sets=[(t,k,c,features(len(t),m,v,r)) for t,k,c,m,v in grids]
        if root:obs=features(len(step),i,dr,r)
        ideal,wall,true=patch('dam',0)
        exact=features(len(ideal),*edges(ideal,wall),r)
        for method,choices in THRESHOLDS.items():
            for value in choices:
                tag=labels(exact,method,value)
                row=dict(method=method,radius=r,threshold=value,dam_contact_missed=int(sum(~tag[[23,264]])),
                         dam_initial_fn=int(sum(true&~tag)),dam_initial_fp=int(sum(~true&tag)))
                for prefix,(t,k,c,f) in zip(('train','test'),sets):
                    pred=labels(f,method,value)
                    fp=np.sum(pred&~t);fn=np.sum(~pred&t)
                    row.update({prefix+'_fp':fp,prefix+'_fn':fn,prefix+'_n_positive':int(t.sum()),
                                prefix+'_n_negative':int(sum(~t)),prefix+'_fpr':fp/sum(~t),
                                prefix+'_fnr':fn/sum(t),prefix+'_balanced_error':.5*(fp/sum(~t)+fn/sum(t))})
                    if prefix=='test':
                        row['contact_n']=int(c.sum())
                        row['contact_missed']=int(np.sum(c&~pred))
                        for kind in np.unique(k):
                            sel=k==kind
                            row[kind+'_error']=np.mean(t[sel]!=pred[sel])
                if root:
                    hit=labels(obs,method,value)
                    row['corner_tagged_fraction']=hit.mean()
                    row['corner_step_fraction']=len(np.unique(step[hit]))/len(np.unique(step))
                output.append(row)
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--archive',type=Path)
    args=p.parse_args()
    rows=sweep(args.archive)
    save(rows,args.output)
    for method in THRESHOLDS:
        for x in sorted([r for r in rows if r['method']==method],key=lambda r:r['train_balanced_error'])[:4]:
            print(method,*[round(float(x[k]),5) for k in ('radius','threshold','train_balanced_error','test_fpr','test_fnr','test_balanced_error')],
                  x.get('corner_step_fraction',''))
