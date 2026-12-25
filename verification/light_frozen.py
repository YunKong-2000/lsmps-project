"""Frozen pressure-cloud comparison and ParaView spacing diagnostics. No solver feedback."""
import argparse
import json
import numpy as np
from pathlib import Path
from xml.etree import ElementTree as ET
from scipy.ndimage import binary_fill_holes,distance_transform_edt
from scipy.spatial import cKDTree
from cloud_quality import data
from light_scan import clearance,filtered
from light_study import frames
from dam_reference import read,save,signal
from corner_diagnosis import corner_log
from surface_scan import edges


def depth(x,width,scale=5):
    # Independent exterior air connectivity. Seal the box only in this diagnostic.
    ij=np.rint(x*scale).astype(int)
    shape=(int(np.ceil(width*scale))+1,int(np.ceil((x[:,1].max()+4)*scale))+1)
    occ=np.zeros(shape,bool)
    occ[tuple(ij.T)]=True
    d=distance_transform_edt(~occ)/scale
    occ=d<=1.15
    occ[0,:]=occ[-1,:]=occ[:,0]=True
    return distance_transform_edt(binary_fill_holes(occ))[tuple(ij.T)]/scale


def frozen(root):
    cfg=json.loads((root/'config.json').read_text())
    h=cfg['dp_m']
    w=read(root/'walls.csv')
    w=np.c_[w['x'],w['y']]/h
    rows=[]
    for t,file in frames(root,'pressure'):
        if not .44999<=t<=.601:continue
        x,a=data(file)
        keep=a['splash_size']==0
        x=x[keep]/h
        corner=(x[:,0]>=1.61/h-3)&(x[:,1]<=3)
        d=depth(x,1.61/h)
        _,dist=next(clearance(len(x),*edges(x,w),360,[2.1]))
        _,lit=next(filtered(dist,.5,[15]))
        control=a['surface'][keep]>0
        for cut in [None,30,35,40,45,50,55,60,65,70]:
            fs=control if cut is None else lit>cut
            row=dict(t=t,detector='verified' if cut is None else f'g{cut}',n=len(x),total=sum(fs),
                     corner=sum(fs&corner),near_air=sum(d<=1.55),near_air_unmarked=sum((d<=1.55)&~fs),
                     deep_count=sum(d>2.2),removed=sum(control&~fs),added=sum(~control&fs))
            for limit in (1.8,2.2,2.6):
                row[f'deep_{int(limit*10)}']=sum(fs&(d>limit))
            rows.append(row)
    return rows


def add_array(parent,name,values,kind='Float64'):
    v=ET.SubElement(parent,'DataArray',{'type':kind,'Name':name,'format':'ascii'})
    v.text=' '.join(map(str,values))


def spacing(root):
    h=json.loads((root/'config.json').read_text())['dp_m']
    directory=root/'spacing'
    directory.mkdir(exist_ok=True)
    pvd=ET.Element('VTKFile',type='Collection',version='0.1',byte_order='LittleEndian')
    collection=ET.SubElement(pvd,'Collection')
    for t,file in frames(root,'particles'):
        if t<.34999:continue
        x,a=data(file)
        active=np.flatnonzero(a['splash_size']==0)
        pre=np.c_[a['pre_shift_x'],a['pre_shift_y']]
        u=np.c_[a['pre_shift_u'],a['pre_shift_v']]
        d,idx=cKDTree(pre[active]).query(pre[active],k=2)
        j=active[idx[:,1]]
        same=np.linalg.norm(x[j]-x[active],axis=1)/h
        nearest=cKDTree(x[active]).query(x[active],k=2)[0][:,1]/h
        tree=ET.parse(file)
        point=tree.find('PolyData/Piece/PointData')
        point.set('Scalars','nearest_h')
        ids=np.full(len(x),-1,dtype=int)
        ids[active]=a['id'][j].astype(int)
        add_array(point,'pre_neighbor_id',ids,'Int64')
        for name,y in [('nearest_h',nearest),('pre_nearest_h',d[:,1]/h),
                       ('pair_opening_h',same-d[:,1]/h),
                       ('velocity_jump_ms',np.linalg.norm(u[j]-u[active],axis=1)),
                       ('shift_h',np.linalg.norm(x[active]-pre[active],axis=1)/h)]:
            vals=np.full(len(x),np.nan)
            vals[active]=y
            add_array(point,name,vals)
        tree.write(directory/file.name,encoding='utf-8',xml_declaration=True)
        ET.SubElement(collection,'DataSet',timestep=str(t),group='',part='0',file='spacing/'+file.name)
    ET.ElementTree(pvd).write(root/'spacing.pvd',encoding='utf-8',xml_declaration=True)


def peaks(root):
    t,_,_,p=signal(root)
    valid=p[0][1]&(t>=.35)&(t<=.60)
    if not valid.any():return []
    step=int(np.argmax(np.where(valid,p[0][0],-np.inf)))+1
    rows=corner_log(root,t,p)
    return [dict(tag=root.parent.name,peak_step=step,complete_window=int(t[-1]>=.6),
                 wet_count=bin(r['wet_bits']).count('1'),**r) for r in rows if abs(r['step']-step)<=2]


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch',type=Path)
    parser.add_argument('--tags',nargs='+')
    parser.add_argument('--spacing',action='store_true')
    args=parser.parse_args()
    ref=args.batch/'verified'/'dynamic'
    if (ref/'summary.json').exists():
        rows=frozen(ref)
        if rows:save(rows,args.batch/'frozen.csv')
    peak=[]
    for tag in args.tags or ['verified','paper','g55','g30']:
        root=args.batch/tag/'dynamic'
        if not (root/'steps.csv').exists():continue
        peak+=peaks(root)
        if args.spacing:spacing(root)
    if peak:save(peak,args.batch/'peaks.csv')
