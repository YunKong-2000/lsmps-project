"""Matched tests of wall observation weights and normal shift constraints."""
import argparse
import json
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from corner_diagnosis import stats
from dam_reference import REF, read, save, signal, pressure_bins, compare
from cloud_quality import data
from tensor_study import frame

# No changes to the ARC or to the pressure equation's right hand side.
CASES = {
    'old': ('guarded', False, 'tensor'),
    'weight': ('guarded', True, 'tensor'),
    'gap': ('clearance', False, 'tensor'),
    'both': ('clearance', True, 'tensor'),
    'simple': ('clearance', True, 'regular'),
}


def run(args,tag):
    wall,weighted,mode=CASES[tag]
    path=args.batch/tag
    cmd=[str(args.exe.resolve()),'--case','dam_break','--dp',str(args.dp),'--dt-max',str(args.dt_max),
         '--end',str(args.end),'--field-period','.025','--steps','12000','--splash','--filter','0',
         '--projection','compatible','--shift-audit','--remap','kinetic','--shift-time','.0005',
         '--impact-audit','--shift',mode,'--wall-shift',wall,'--output',str(path)]
    if mode=='tensor':
        cmd+=['--tensor-gain','.005']
    if weighted:
        cmd+=['--continuous-wall']
    with (args.batch/(tag+'.log')).open('x') as log:
        ret=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    if ret.returncode and not (path/'dynamic/failure.json').exists():
        raise RuntimeError(tag+' failed before simulation')


def inputs(root,tag):
    load=lambda s:json.loads((root/s).read_text())
    c=load('config.json')
    o=load('stabilization.json')
    assert not any(o.get(k) for k in ['corner_check','corner_shadow','corner_support','corner_radius','diameter_ray'])
    wall,weighted,mode=CASES[tag]
    assert o.pop('continuous_wall')==weighted
    assert c['shift'].pop('wall')==wall and c['shift'].pop('mode')==mode
    gain=c['shift'].pop('tensor_gain')
    assert mode!='tensor' or gain==.005
    assert o['remap']=='kinetic' and o['projection']=='compatible' and o['splash_enabled']
    assert c['spatial']['surface_mode']=='verified' and o['shift_time_s']==.0005
    for k in ['corner_check','corner_shadow','corner_support','corner_radius','diameter_ray']:
        o.pop(k,None)
    return c,o,load('environment.json')['uuid']


def band(root,reference,tag):
    cfg=json.loads((root/'config.json').read_text())
    h=cfg['dp_m']
    nx=round(.6/h)
    walls=read(root/'walls.csv')
    w=np.c_[walls['x'],walls['y']]/h
    left=w[(walls['nx']==-1)&(walls['y']<.15)]
    # In this fixed bed interval the reservoir is always present. Repeat
    # the same metric horizontally along the permanently submerged bed.
    bed=w[(walls['ny']==-1)&(walls['x']<.50)]
    records=[]
    items=ET.parse(root/'particles.pvd').findall('Collection/DataSet')
    for item in items:
        t=float(item.get('timestep'))
        x,f=data(root/item.get('file'))
        x=x/h
        pts=cKDTree(x[f['splash_size']==0])
        dist=pts.query(bed)[0]
        row=frame(x,f['id'],left,nx)
        records.append(dict(tag=tag,t=t,bed_max=dist.max(),bed_dry=sum(dist>=1.15),**row))
    closest=min(records,key=lambda r:abs(r['t']-reference))
    if abs(closest['t']-reference)>cfg['dt_max_s']+1.e-9:
        raise ValueError('no saved frame at requested common time')
    return records,closest


def analyze(batch,output,end,groups):
    output.mkdir(exist_ok=True,parents=True)
    rows=[];bands=[]; signals={}
    ref=read(REF/'typical.csv')
    edges=np.linspace(.42,end,round((end-.42)/.005)+1)
    for tag in groups:
        root=batch/tag/'dynamic'
        cfg=inputs(root,tag)
        if not rows:matched=cfg
        assert cfg==matched,'unmatched controls'
        t,x,g,p=signal(root)
        if t[-1]<end:raise ValueError(f'{tag} ends at {t[-1]}, shorten common interval')
        recs,r=band(root,end,tag)
        bands.extend(recs)
        signals[tag]=(t,p)
        row=compare(root)
        row.update(tag=tag,cut=end,**{'wall_'+k:v for k,v in r.items() if k!='tag'})
        raw=read(root/'corner.csv')
        q=raw[(raw['dx_h']<=3)&(raw['y_h']<=3)&(raw['fs']>0)&(raw['splash']==0)]
        ids=np.unique(q['step'].astype(int)-1)
        use=(t>=.45)&(t<=end)
        marked=np.isin(np.arange(len(t)),ids)
        dt=np.diff(np.r_[0,t])
        row['corner_fs_fraction']=np.sum(dt[use&marked])/np.sum(dt[use])
        row['tag_state_changes']=np.sum((marked[1:]!=marked[:-1])&use[1:]&use[:-1])
        row['solver_ms']=np.median(read(root/'steps.csv')['step_ms'][use])
        rows.append(row)
    for j in range(4):
        bars={}; chunks={}; key=f'P{j+1}'
        experiment=pressure_bins(ref['t_s'],ref[key+'_Pa'],np.ones(len(ref),bool),edges)
        for tag,(t,p) in signals.items():
            v,valid=p[j]
            chunks[tag]=set(map(int,stats(t,v,valid,end=end)['bins'].split()))
            bars[tag]=pressure_bins(t,v,valid,edges)
        common=set.intersection(*chunks.values())
        use=np.all(np.isfinite(list(bars.values())),axis=0)
        for row in rows:
            tag=row['tag'];t,p=signals[tag]
            v,valid=p[j]
            detail=stats(t,v,valid,end=end,include=common)
            support=(t>=.35)&(t<=end)&valid
            row.update({key+'_raw_peak':np.max(v[support])/1000,key+'_ripple':detail['ripple_kpa'],
                        key+'_coverage':detail['coverage'],key+'_neg':detail['neg_fraction'],
                        key+'_matched_rmse':np.sqrt(np.mean((experiment[use]-bars[tag][use])**2))/1000,
                        key+'_matched_bins':int(use.sum()),key+'_ripple_bins':len(common)})
    save(rows,output/'metrics.csv')
    save(bands,output/'wall_frames.csv')
    for r in rows:
        print(r['tag'],*(round(float(r.get(k,np.nan)),4) for k in ('t','wall_nn','wall_wall_max','wall_band_rms',
            'corner_fs_fraction','tag_state_changes','P1_raw_peak','P1_ripple','P1_neg','P1_coverage',
            'P1_matched_rmse','P2_raw_peak','front_rmse_mm','center_pct')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--exe',type=Path)
    p.add_argument('--dp',type=float,default=.00625)
    p.add_argument('--dt-max',type=float,default=.0005)
    p.add_argument('--end',type=float,default=.63)
    p.add_argument('--cut',type=float,default=.575)
    p.add_argument('--groups',choices=CASES,nargs='+',default=list(CASES))
    args=p.parse_args()
    if args.cut<=.45 or not np.isclose(args.cut/.025,round(args.cut/.025)):p.error('choose a saved time >.45')
    if args.exe:
        args.batch.mkdir(exist_ok=True,parents=True)
        if any((args.batch/name).exists() for name in args.groups):raise FileExistsError('use a new batch')
        for tag in args.groups:run(args,tag)
    analyze(args.batch,args.output or args.batch,args.cut,args.groups)
