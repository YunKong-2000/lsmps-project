"""Rebuild rejected predictor geometry and rank from the last accepted VTK."""
import argparse
import csv
from pathlib import Path
import io
import json
import re
import subprocess
import numpy as np
from cloud_quality import data
from dam_reference import save
from light_scan import replay


def analyze(root,exe):
    cfg=json.loads((root/'config.json').read_text())
    s=cfg['spatial']
    if s['surface_mode']!='shibata':return []
    failed=json.loads((root/'failed_step.json').read_text())
    with (root/'attempts.csv').open() as f:
        attempts=[r for r in csv.DictReader(f) if int(r['step'])==failed['step'] and
                  re.fullmatch(r'local fit at particle (\d+), reason 2',r['reason'])]
    if not attempts:return []
    x,a=data(root/'last_accepted.vtp')
    np.testing.assert_array_equal(a['id'],np.arange(len(x)))
    f=io.StringIO()
    np.savetxt(f,np.c_[x,a['u'],a['v']],fmt='%.17g')
    tag=root.parent.name
    rows=[];neighbors=[];seen=set()
    for trial in attempts:
        i=int(trial['reason'].split()[4].rstrip(','))
        for dt in [0.,float(trial['dt'])]:
            if (i,dt) in seen:continue
            seen.add((i,dt))
            cmd=[exe,'cases',cfg['dp_m'],dt,i,s['scan_radius_over_dp'],s['light_radius_over_dp'],
                 s['light_bins'],s['light_gap_deg'],s['light_angle_deg']]
            out=subprocess.run(list(map(str,cmd)),input=f.getvalue(),capture_output=True,text=True,check=True)
            header,values=out.stdout.split('\n',1)
            lit,fs,spray,px,py=map(float,header.split())
            m=np.loadtxt(io.StringIO(values),ndmin=2)
            check=replay(np.zeros((1,2)),m[:,2:4],s)[0]
            assert lit==check
            xh,yh=m[:,2:4].T
            distance=np.hypot(xh,yh)
            within=distance<s['scan_radius_over_dp']
            ray=(np.arange(s['light_bins'])+.5)*360/s['light_bins']
            center=np.degrees(np.arctan2(yh[within],xh[within]))
            half=np.degrees(np.arcsin(np.minimum(1.,s['light_radius_over_dp']/distance[within])))
            dark=np.flatnonzero((np.abs((ray-center[:,None]+180)%360-180)<=half[:,None]+1.e-10).any(axis=0))
            widths=np.diff(np.r_[dark,dark[:1]+len(ray)])-1 if len(dark) else np.array([len(ray)])
            assert sum(widths[widths*360>=len(ray)*s['light_gap_deg']])==lit
            use=m[:,4]>0
            fluid=m[:,1]==0
            matrix=m[use,5:]
            r=dict(tag=tag,step=trial['step'],id=i,time=failed['time'],dt=dt,x=px,y=py,
                   stored_fs=int(a['surface'][i]),replay_fs=int(fs),splash=int(spray),
                   raw_runs_bins=" ".join(map(str,widths[widths>0])),
                   bins_lit=int(lit),angle_deg=lit*360/s['light_bins'],threshold=s['light_angle_deg'],
                   fluid=int(sum(use&fluid)),wall=int(sum(use&~fluid)),
                   rank=np.linalg.matrix_rank(matrix) if len(matrix) else 0,
                   nearest_h=np.min(np.linalg.norm(m[fluid,2:4],axis=1),initial=np.inf))
            rows.append(r)
            for j,wall,dx,dy,w,*b in m:
                neighbors.append(dict(tag=tag,id=i,dt=dt,j=int(j),wall=int(wall),dx_h=dx,dy_h=dy,weight=w,
                                      **{f'b{k}':v for k,v in enumerate(b)}))
    save(neighbors,root.parent/'replay_neighbors.csv')
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch',type=Path)
    p.add_argument('--exe',type=Path,default=Path('build/mac/light_replay'))
    args=p.parse_args()
    rows=[]
    for file in sorted(args.batch.glob('*/dynamic/failed_step.json')):
        rows.extend(analyze(file.parent,args.exe))
    if rows:save(rows,args.batch/'replay.csv')
