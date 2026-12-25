"""ParaView every accepted predictor inside the instrumented corner; no temporal interpolation."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from dam_reference import read, signal, save


def array(parent,typ,name,values,components=1):
    node=ET.SubElement(parent,'DataArray',type=typ,Name=name,format='ascii',NumberOfComponents=str(components))
    node.text=' '.join(map(str,np.asarray(values).ravel()))


def export(root,folder,start,end):
    cfg=json.loads((root/'config.json').read_text())
    folder.mkdir(exist_ok=True,parents=True)
    directory=folder/'points'
    directory.mkdir(exist_ok=True)
    h=cfg['dp_m']
    width=cfg['geometry']['width_m']
    t,_,_,probes=signal(root)
    p1,ok=probes[0]
    raw=read(root/'corner.csv')
    frames=ET.Element('VTKFile',type='Collection',version='0.1',byte_order='LittleEndian')
    collection=ET.SubElement(frames,'Collection')
    cut=np.r_[0,np.flatnonzero(np.diff(raw['step']))+1,len(raw)]
    contributions=[]
    for a,b in zip(cut,cut[1:]):
        f=raw[a:b]
        k=int(f['step'][0])-1
        if not start<=t[k]<=end:continue
        assert abs(t[k]-f['t'][0])<1.e-10
        d=f['dx_h']
        y=f['y_h']
        w=np.maximum(0,1-d/3)*np.maximum(0,1-abs(y-.003/h)/(.0021/h+1.5))*(f['splash']==0)
        c=np.zeros(len(f))
        if ok[k]:
            c=w*(w@(d*d)-d*(w@d))/(w.sum()*(w@(d*d))-(w@d)**2)
            np.testing.assert_allclose(c@f['p'],p1[k],atol=1.e-5,rtol=1.e-8)
        for i in np.flatnonzero(w>0):
            contributions.append(dict(step=k+1,time=t[k],id=int(f['id'][i]),valid=int(ok[k]),
                       p_pa=f['p'][i],weight=c[i] if ok[k] else None,
                       contribution_pa=c[i]*f['p'][i] if ok[k] else None,
                       wall_pa=p1[k] if ok[k] else None))
        n=len(f)
        vtk=ET.Element('VTKFile',type='PolyData',version='0.1',byte_order='LittleEndian')
        piece=ET.SubElement(ET.SubElement(vtk,'PolyData'),'Piece',NumberOfPoints=str(n),NumberOfVerts=str(n),
                            NumberOfLines='0',NumberOfStrips='0',NumberOfPolys='0')
        point=ET.SubElement(piece,'PointData',Scalars='corner_enclosed')
        for key,title in [('step','step'),('id','id'),('fs','surface'),('old_fs','old_surface'),
                          ('splash','splash_size'),('enclosed','corner_enclosed'),('mode','stencil_mode')]:
            array(point,'Int32',title,f[key].astype(int))
        for key in ['p','div_star','div_pressure','div_after','dx_h','y_h','u_star','v_star']:
            array(point,'Float64',key if key!='p' else 'p_pa',f[key])
        classes=np.where(f['splash']>0,4,np.where(f['enclosed']>0,np.where(f['fs']>0,2,3),f['fs']))
        array(point,'Int32','corner_class',classes.astype(int))
        array(point,'Int32','P1_valid',np.full(n,int(ok[k])))
        array(point,'Float64','P1_weight',c)
        array(point,'Float64','P1_contribution_pa',c*f['p'])
        array(ET.SubElement(piece,'Points'),'Float64','xyz',np.c_[width-d*h,y*h,np.zeros(n)],3)
        verts=ET.SubElement(piece,'Verts')
        array(verts,'Int32','connectivity',np.arange(n))
        array(verts,'Int32','offsets',np.arange(1,n+1))
        name='points/%06d.vtp'%(k+1)
        ET.ElementTree(vtk).write(folder/name,encoding='utf-8',xml_declaration=True)
        ET.SubElement(collection,'DataSet',timestep=str(t[k]),group='',part='0',file=name)
    if not len(collection):raise ValueError('empty window')
    ET.ElementTree(frames).write(folder/'corner.pvd',encoding='utf-8',xml_declaration=True)
    if contributions:save(contributions,folder/'P1_weights.csv')
    print(folder,len(collection),collection[0].get('timestep'),collection[-1].get('timestep'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dynamic',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--start',type=float,default=.40)
    p.add_argument('--end',type=float,default=.60)
    args=p.parse_args()
    export(args.dynamic,args.output,args.start,args.end)
