"""Matched two-factor near-wall experiments with a separate coverage control.

Example: python3 verification/tensor_study.py results/test --exe build/mac/lsmps_reference
Omit --exe to audit existing runs. Only accepted, actually saved states are used.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from cloud_quality import data
from splash_audit import audit

VARIANTS = {
    'base': ('regular', 'locked'),
    'wall': ('regular', 'unilateral'),
    'tensor': ('tensor', 'locked'),
    'both': ('tensor', 'unilateral'),
    'guard': ('regular', 'guarded'),
    'protected': ('tensor', 'guarded'),
}


def save(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def frame(x, ids, wall, nx):
    # h=1 here. The initial column is a material cohort; the first-layer
    # distribution and coverage must instead be measured at fixed locations.
    tree = cKDTree(x)
    nn = tree.query(x,k=2)[0][:,1]
    material = ids % nx == 0
    strip = x[:,0] < 1.
    local = nn[strip]
    gap = tree.query(wall)[0]
    initial = nn[material]
    core = (x[:,0]<4.) & (x[:,1] <= wall[-1,1])
    row = dict(n_strip=int(strip.sum()),out_first=int((material & ~strip).sum()),
               initial_nn=np.median(initial),initial_close=np.mean(initial<.8),
               wall_max=gap.max(),wall_q95=np.quantile(gap,.95),
               dry=int((gap>=1.15).sum()),samples=len(wall),
               band_rms=np.sqrt(np.mean((nn[core]-1)**2)) if core.any() else np.nan)
    if len(local) and (~strip).any():
        dis = cKDTree(x[~strip]).query(x[strip])[0]
        row.update(nn=np.median(local),nn_q10=np.quantile(local,.10),
                   close=np.mean(local<.8),gap_bulk=np.median(dis),
                   nn_rms=np.sqrt(np.mean((local-1)**2)))
    return row


def check(folder,tag):
    read = lambda name: json.loads((folder/name).read_text())
    cfg, opt = read('config.json'),read('stabilization.json')
    shift = cfg['shift']
    assert (shift['mode'],shift['wall']) == VARIANTS[tag]
    assert opt['projection']=='compatible' and opt['splash_enabled']
    # Gain is a common parameter, only active when tensor is selected.
    signature = (read('environment.json')['backend'],cfg['dp_m'],cfg['dt_max_s'],
                 cfg['end_s'],cfg['output']['field_period_s'],cfg['geometry'],cfg['spatial'],
                 cfg['time'],cfg['ppe'],cfg['gravity_m_s2'],cfg['rho_kg_m3'],cfg['nu_m2_s'],cfg['wall'],
                 {k:v for k,v in shift.items() if k not in ('mode','wall','tensor_gain')},
                 {k:v for k,v in opt.items() if not k.startswith('trace_')})
    summary = audit(folder)
    s = np.genfromtxt(folder/'steps.csv',delimiter=',',names=True,ndmin=1)
    h = cfg['dp_m']
    assert np.max(s['shift_max_m']) <= shift['limit_over_dp']*h+1.e-12
    assert np.min(s['gap_m'])>=0
    for name in ('tensor_sites','wall_away_count','coverage_stops'):
        if name in s.dtype.names:
            summary[name]=int(np.sum(s[name]))
    if shift['wall']=='locked':
        assert summary['wall_away_count']==0
    if shift['mode']=='regular':
        assert summary['tensor_sites']==0
    if shift['wall']!='guarded':
        assert summary['coverage_stops']==0
    if s['t'][-1]>=.60:
        keep=s['t']<=.6
        summary['shift_energy60']=s['shift_dE'][keep].sum()
        summary['shift_momentum60']=s['shift_dP'][keep].sum()
        summary['step_ms60']=np.median(s['step_ms'][keep])
        summary['energy60']=np.interp(.6,s['t'],s['kinetic_J_m'])
        summary['u_max60']=s['u_max'][keep].max()
        summary['contacts60']=int(s['contacts'][keep].sum())
    walls=np.genfromtxt(folder/'walls.csv',delimiter=',',names=True)
    left=(walls['nx']==-1)&(walls['y']<.15)
    w=np.c_[walls['x'][left],walls['y'][left]]/h
    assert len(w)>0
    nx=round(cfg['geometry']['column_width_m']/h)
    series=[]
    for item in ET.parse(folder/'particles.pvd').findall('Collection/DataSet'):
        t=float(item.get('timestep'))
        if t>.63+1.e-8:continue
        x,v=data(folder/item.get('file'))
        ids=v['id'].astype(int)
        assert np.array_equal(ids,np.arange(int(s['n_before'][0])))
        assert np.isfinite(x).all() and np.all(x[:,0]>=0)
        assert not (v['splash_size'][x[:,0]<4*h]>0).any(), 'exclude spray before wall audit'
        series.append(dict(tag=tag,t=t,**frame(x/h,ids,w,nx)))
    assert abs(series[0]['nn']-1)<1.e-10
    for key,t in [('35',.35),('50',.5),('60',.6),('625',.625)]:
        closest=min(series,key=lambda item:abs(item['t']-t))
        if abs(closest['t']-t) <= cfg['dt_max_s']+1.e-9:
            summary.update({k+key:v for k,v in closest.items() if k!='tag'})
    common=[r for r in series if abs(r['t']-round(r['t']/.025)*.025)<=cfg['dt_max_s']+1.e-9
            and .024<=r['t']<=.60+cfg['dt_max_s']+1.e-9]
    # Terminal samples may duplicate a scheduled time window.
    bins={round(r['t']/.025):r for r in reversed(common)}
    if len(bins)==24:
        summary.update(dry_total60=sum(r['dry'] for r in bins.values()),
                       coverage_max60=max(r['wall_max'] for r in bins.values()),
                       mean_band_rms60=np.mean([r['band_rms'] for r in bins.values()]))
    summary.update(tag=tag,shift=shift['mode'],wall=shift['wall'],gain=shift['tensor_gain'])
    return signature,summary,series


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch',type=Path)
    p.add_argument('--exe',type=Path)
    p.add_argument('--dp',type=float,default=.00625)
    p.add_argument('--dt-max',type=float,default=.0005)
    p.add_argument('--end',type=float,default=.63)
    p.add_argument('--gain',type=float,default=.02)
    p.add_argument('--sensitivity',action='store_true',
                   help='also run or audit the guarded tensor at 0.01 and 0.005')
    args=p.parse_args()
    base=args.batch
    gains={'gain10':.01,'gain05':.005} if args.sensitivity else {}
    groups=dict(VARIANTS)
    groups.update({name:VARIANTS['protected'] for name in gains})
    if args.exe:
        base.mkdir(exist_ok=True,parents=True)
        if any((base/tag).exists() for tag in groups):
            raise FileExistsError('use a fresh batch')
        for tag,(mode,wall) in groups.items():
            cmd=[str(args.exe.resolve()),'--case','dam_break','--filter','0','--splash',
                 '--projection','compatible','--dp',str(args.dp),'--dt-max',str(args.dt_max),
                 '--end',str(args.end),'--steps','6500','--field-period','.025',
                 '--shift',mode,'--wall-shift',wall,'--output',str(base/tag)]
            if mode=='tensor':
                cmd.extend(['--tensor-gain',str(gains.get(tag,args.gain))])
            with (base/(tag+'.log')).open('x') as log:
                ret=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
            if ret.returncode and not (base/tag/'dynamic/failure.json').exists():
                raise RuntimeError(f'{tag}: inspect log')
    records,allframes=[],[]
    tensor_gain=None
    for tag in groups:
        original='protected' if tag in gains else tag
        sig,summary,frames=check(base/tag/'dynamic',original)
        if tag in gains:
            assert summary['gain']==gains[tag]
            summary['tag']=tag
            for row in frames:
                row['tag']=tag
        elif groups[tag][0]=='tensor':
            if tensor_gain is None:
                tensor_gain=summary['gain']
            assert summary['gain']==tensor_gain
        if not records:
            ref=sig
        assert sig==ref, f'unmatched configuration in {tag}'
        records.append(summary)
        allframes.extend(frames)
        print(tag,*(round(summary.get(k,np.nan),4) for k in
              ('t','nn60','nn_q1060','n_strip60','out_first60','band_rms60','wall_max60',
               'dry_total60','peak1_Pa','coverage88','core_div60','center_pct','impulse60')))
    save(base/'summary.csv',records)
    save(base/'frames.csv',allframes)
    if any(row['status']!='completed' for row in records):
        print('Partial runs included. See status and t columns. Missing windows are blank.')


if __name__=='__main__':
    main()
