"""Standalone frozen-field consistency and step subdivision checks."""
import argparse
import json
import subprocess
from io import StringIO
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from cloud_quality import data
from dam_reference import save
from remap_study import invariants

names=['taylor','none','momentum','kinetic','mechanical']


def field(x):
    # Smooth, divergence-free, zero on the bed and on the two vertical walls.
    a=np.pi*x[:,0]/1.61
    b=np.pi*x[:,1]/.60
    return np.c_[np.sin(a)**2*np.sin(2*b),-(.60/1.61)*np.sin(2*a)*np.sin(b)**2]


def run(root,exe,time):
    cfg=json.loads((root/'config.json').read_text())
    items=ET.parse(root/'particles.pvd').findall('Collection/DataSet')
    item=min(items,key=lambda d:abs(float(d.get('timestep'))-time))
    t=float(item.get('timestep'))
    assert abs(t-time)<.001
    h=cfg['dp_m']
    x,f=data(root/item.get('file'))
    u=field(x)
    m=cfg['rho_kg_m3']*f['area']
    init=invariants(x,u,m)
    text=StringIO()
    np.savetxt(text,np.c_[f['id'],x,u,f['surface'],f['splash_size']],fmt='%d %.17g %.17g %.17g %.17g %d %d')
    result=subprocess.run([str(exe.resolve()),'cases',str(h)],input=text.getvalue(),text=True,
                          stdout=subprocess.PIPE,check=True)
    blocks=np.loadtxt(StringIO(result.stdout)).reshape(-1,len(x),9)
    reference=None
    rows=[]
    for a in blocks:
        policy,tau,count,j,skip=a[0,:5]
        key=names[int(policy)]
        assert not skip
        if j==1:
            previous=x
            path=0.
        pts,v=a[:,5:7],a[:,7:]
        if reference is None:reference=pts
        if count==1:np.testing.assert_array_equal(reference,pts)
        path+=np.mean(np.linalg.norm(pts-previous,axis=1))/h
        previous=pts
        if j!=count:continue
        error=v-field(pts)
        diff=invariants(pts,v,m)-init
        if key in ('kinetic','mechanical'):
            assert np.linalg.norm(diff[:3])<1.e-9
            assert abs(diff[3]+(diff[4] if key=='mechanical' else 0))<1.e-9
        rows.append(dict(t=t,policy=key,tau=tau,steps=int(count),path_h=path,
                    rms_velocity=np.sqrt(np.mean(np.sum(error**2,axis=1))),
                    position_error_h=np.sqrt(np.mean(np.sum((pts-reference)**2,axis=1)))/h,
                    dp=np.linalg.norm(diff[:2]),dl=diff[2],dk=diff[3],de=diff[3]+diff[4]))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dynamic',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--exe',type=Path,default=Path('build/mac/remap_replay'))
    args=parser.parse_args()
    records=[r for time in (.35,.50) for r in run(args.dynamic,args.exe,time)]
    save(records,args.output)
    for r in records:
        print(r['policy'],r['tau'],r['steps'],*(f"{r[k]:.4g}" for k in ('path_h','rms_velocity','position_error_h','de')))
