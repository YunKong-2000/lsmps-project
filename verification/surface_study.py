"""Matched single-resolution free-surface sensitivity tests and independent checks."""
import argparse
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET
import numpy as np
from cloud_quality import data
from dam_reference import signal, compare, read, save
from corner_diagnosis import stats
from surface_scan import edges, features, labels

CONFIG = {
    'verified': ('verified',0,0),
    'count': ('count',1.8,.8),
    'cone': ('cone',1.55,45),
    'sector': ('sector',1.8,46),
    'disk165': ('disk',1.65,2),
    'disk175': ('disk',1.75,1),
    'disk17': ('disk',1.7,2),
    'disk21': ('disk',2.1,2),
}
PARAM = {'count':'count_ratio','cone':'cone_half_angle_deg','sector':'cone_half_angle_deg','disk':'disk_run'}
FLAG = {'count':'--count-ratio','cone':'--cone-angle','sector':'--cone-angle','disk':'--disk-run'}


def run(opts,tag):
    mode,radius,value=CONFIG[tag]
    cmd=[str(opts.exe.resolve()),'--case','dam_break','--dp',str(opts.dp),'--dt-max',str(opts.dt),
         '--end',str(opts.end),'--steps','10000','--field-period','.025','--splash','--filter','0',
         '--projection','compatible','--shift-audit','--remap','kinetic','--shift-time','.0005',
         '--impact-audit','--shift','tensor','--tensor-gain','.005','--wall-shift','guarded',
         '--surface',mode,'--output',str(opts.batch/tag)]
    if mode in PARAM:cmd+=['--surface-range',str(radius),FLAG[mode],str(value)]
    with (opts.batch/(tag+'.log')).open('x') as stream:
        status=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
    if status.returncode and not (opts.batch/tag/'dynamic/failure.json').exists():
        raise RuntimeError(tag+' did not start')


def verify(folder,cfg):
    """Reconstruct the first and a deformed pre-impact mask from coordinates only."""
    h=cfg['dp_m']
    s=cfg['spatial']
    method=s['surface_mode']
    walls=read(folder/'walls.csv')
    w=np.c_[walls['x'],walls['y']]
    items=ET.parse(folder/'pressure.pvd').findall('Collection/DataSet')
    nx=round(.6/h);ny=round(.3/h)
    initial=np.arange(nx*ny)
    expected=(initial%nx==nx-1)|(initial//nx==ny-1)
    result={}
    for k,item in enumerate([items[0],min(items,key=lambda d:abs(float(d.get('timestep'))-.2))]):
        x,a=data(folder/item.get('file'))
        assert np.array_equal(a['id'],initial)
        if not k:
            result.update(first_fp=int(sum((a['surface']==1)&~expected)),
                          first_fn=int(sum((a['surface']==0)&expected)))
        if method not in PARAM:continue
        # At these snapshots all particles must be inside the convex tank.
        assert x[:,0].min()>=0 and x[:,0].max()<=1.61 and x[:,1].max()<.6
        keep=a['splash_size']==0
        f=features(sum(keep),*edges(x[keep]/h,w/h),s['scan_radius_over_dp'])
        pred=labels(f,method,s[PARAM[method]])
        if not np.array_equal(pred,a['surface'][keep]):
            raise ValueError(f'{folder} classifier mismatch at {item.get("timestep")}')
    # Compare the accepted front with and without the solver's detached components.
    frames=ET.parse(folder/'particles.pvd').findall('Collection/DataSet')
    target=min(frames,key=lambda f:abs(float(f.get('timestep'))-.4))
    time=float(target.get('timestep'))
    if abs(time-.4)<=cfg['dt_max_s']+1.e-10:
        x,a=data(folder/target.get('file'))
        result['front_frame_s']=time
        for name,keep in [('all',np.ones(len(x),bool)),('connected',a['splash_size']==0)]:
            ids=np.flatnonzero(keep&(x[:,1]<2*h))
            if not len(ids):continue
            i=ids[np.argmax(x[ids,0])]
            result[f'{name}_frame_mm']=1000*np.clip(x[i,0]+.5*h-.6,0,1.01)
            result[f'{name}_front_id']=int(a['id'][i])
            result[f'{name}_splash_size']=int(a['splash_size'][i])
    return result


def summarize(folder):
    cfg=json.loads((folder/'config.json').read_text())
    opt=json.loads((folder/'stabilization.json').read_text())
    env=json.loads((folder/'environment.json').read_text())
    assert not opt.get('continuous_wall',False) and not opt.get('corner_check',False)
    assert opt['remap']=='kinetic' and opt['splash_enabled'] and opt['projection']=='compatible'
    sp=cfg['spatial']
    mode=sp['surface_mode']
    r=compare(folder)
    r.update(tag=folder.parent.name,mode=mode,n=int(round(.6/cfg['dp_m'])*round(.3/cfg['dp_m'])),
             n_wall=len(read(folder/'walls.csv')),**verify(folder,cfg))
    if mode in PARAM:
        r.update(radius=sp['scan_radius_over_dp'],threshold=sp[PARAM[mode]])
    s=read(folder/'steps.csv')
    r.update(label_changes=int(s['flips'].sum()),surface_last=int(s['surface'][-1]))
    if r['t']>=.60:
        t,x,levels,p=signal(folder)
        corner=read(folder/'corner.csv')
        m=corner[(corner['dx_h']<=3)&(corner['y_h']<=3)&(corner['fs']==1)&(corner['splash']==0)]
        flags=np.isin(s['step'],m['step'])
        win=(t>=.45)&(t<=.60)
        r['corner_fraction']=np.average(flags[win],weights=s['dt'][win])
        r['corner_switches']=int(np.count_nonzero(np.diff(flags[win])))
        r['height_rms_mm']=np.sqrt(np.mean([r.get(f'H{j}_rmse_mm_0.6',np.nan)**2 for j in range(1,5)]))
        for j,(v,valid) in enumerate(p,1):
            m=stats(t,v,valid)
            for key in ['ripple_kpa','neg_fraction','coverage','used']:
                r[f'P{j}_{key}']=m.get(key,np.nan)
    for key in ('surface_mode','scan_radius_over_dp','count_ratio','cone_half_angle_deg','disk_run'):
        sp.pop(key,None)
    return r,(cfg,opt,env['backend'],env['uuid'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch',type=Path)
    parser.add_argument('--exe',type=Path)
    parser.add_argument('--dp',type=float,default=.005)
    parser.add_argument('--dt',type=float,default=.0004)
    parser.add_argument('--end',type=float,default=.63)
    parser.add_argument('--groups',nargs='+',choices=CONFIG)
    args=parser.parse_args()
    names=args.groups or (list(CONFIG) if args.exe else sorted(p.parent.name for p in args.batch.glob('*/dynamic')))
    if not names:parser.error("empty batch")
    if args.exe:
        args.batch.mkdir(exist_ok=True,parents=True)
        if any((args.batch/name).exists() for name in names):raise FileExistsError("use a fresh batch")
    rows=[]
    for tag in names:
        if args.exe:run(args,tag)
        row,settings=summarize(args.batch/tag/'dynamic')
        if not rows:ref=settings
        assert settings==ref,'non-detector settings changed'
        rows.append(row)
        print(tag,*[round(row.get(k,np.nan),4) for k in
            ('t','first_fp','first_fn','front_rmse_mm','height_rms_mm','corner_fraction','P1_peak_kpa',
             'P1_ripple_kpa','P1_neg_fraction','P1_coverage','P1_rmse_kpa','P1_bins')],flush=True)
    save(rows,args.batch/'surface_metrics.csv')


if __name__=='__main__':
    main()
