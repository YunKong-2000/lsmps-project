"""Geometric diagnostics from pressure.pvd, independent of the solver's ARC mask."""
import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.sparse.csgraph import connected_components


def data(path):
    piece = ET.parse(path).find('PolyData/Piece')
    xy = np.fromstring(piece.find('Points/DataArray').text, sep=' ').reshape(-1, 3)[:, :2]
    return xy, {a.get('Name'): np.fromstring(a.text, sep=' ') for a in piece.findall('PointData/DataArray')}


def quality(xy, surface, box=None, scale=5):
    # Grid spacing is 0.2 dp. Close holes, then measure distance to exterior
    # air. This is a sensitivity monitor, NOT a ground-truth surface.
    xy = np.asarray(xy)
    start = xy.min(axis=0)-4 if box is None else np.zeros(2)
    size = xy.max(axis=0)-start+4
    if box is not None:
        size[0]=box
    ij=np.rint((xy-start)*scale).astype(int)
    shape=np.ceil(size*scale).astype(int)+1
    if shape.prod()>10_000_000 or ij.min()<0 or np.any(ij>=shape):
        raise ValueError('outside diagnostic grid')
    occupied=np.zeros(shape, bool)
    occupied[tuple(ij.T)] = True
    distance=distance_transform_edt(~occupied)/scale
    # Mirror the diagnostic image across walls; never use wall gaps as exterior.
    disks=distance<=1.15
    if box is not None:
        disks[0,:]=disks[-1,:]=True
        disks[:,0]=True
    depth=distance_transform_edt(binary_fill_holes(disks))[tuple(ij.T)]/scale
    deep=depth>2.2
    bottom=(xy[:,1]<1.5) if box is not None else np.zeros(len(xy),bool)
    tree=cKDTree(xy)
    near=tree.query(xy,k=2)[0][:,1]
    graph=tree.sparse_distance_matrix(tree,1.6,output_type='coo_matrix')
    _,label=connected_components(graph,directed=False)
    groups=np.bincount(label)
    # Directional imbalance: condition of the uncorrected local second moment.
    i,j=tree.query_pairs(1.6,output_type='ndarray').T
    i,j=np.r_[i,j],np.r_[j,i]
    x,y=(xy[j]-xy[i]).T
    def acc(v):return np.bincount(i,v,minlength=len(xy))
    trace=acc(x*x+y*y)
    anisotropy=np.hypot(acc(x*x-y*y),acc(2*x*y))/np.maximum(trace,1.e-16)
    return dict(n=len(xy), surface=int(surface.sum()), deep=int(deep.sum()),
                deep_tags=int(np.sum(deep & surface)), bottom_deep_tags=int(np.sum(bottom&deep&surface)),
                nearest_median=np.median(near), close_fraction=np.mean(near<.65),
                interior_stripes=np.mean(anisotropy[deep]>.8) if deep.any() else np.nan,
                isolated=int(np.sum(groups[groups<=4])), components=len(groups))


def audit(directory, every=1):
    cfg=json.loads((directory/'config.json').read_text())
    h=cfg['dp_m']
    box=cfg['geometry'].get('width_m') if cfg['case']=='dam_break' else None
    rows=[]
    frames=ET.parse(directory/'pressure.pvd').findall('Collection/DataSet')
    for f in frames[::every]:
        xy,a=data(directory/f.get('file'))
        metrics=quality(xy/h,a['surface']>0,None if box is None else box/h)
        rows.append(dict(t=float(f.get('timestep')),**metrics))
    with (directory/'quality.csv').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',nargs='+',type=Path)
    parser.add_argument('--every',type=int,default=1)
    args=parser.parse_args()
    for path in args.directory:
        samples=audit(path,args.every)
        print(path)
        for t in ([.2,.4,.6,1.,1.5] if 'dam_break' in str(path) else [1.,1.5,2.,2.5,3.]):
            row=min(samples,key=lambda s:abs(s['t']-t))
            print(' '.join(f'{k}={row[k]:.4g}' for k in
                 ('t','surface','deep_tags','bottom_deep_tags','close_fraction','interior_stripes','isolated')))
