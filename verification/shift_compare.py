"""Accepted-step shift ablations. Do not extrapolate failed runs or mix resolutions."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial import cKDTree
from dam_reference import compare,read,signal,save
from corner_diagnosis import stats
from cloud_quality import data,quality

def audit(folder):
    load=lambda file:json.loads((folder/file).read_text())
    cfg=load('config.json')
    opt=load('stabilization.json')
    device=load('environment.json')
    assert opt['volume_gain']==opt['reentry']==opt['filter']==opt['pair_viscosity']==0
    assert opt['shift_audit'] and opt['projection']=='compatible' and opt['remap']=='kinetic'
    options={k:opt.pop(k) for k in ('predict_shift','adaptive_cap','slide_shift','volume_shift')}
    s=read(folder/'steps.csv')
    assert np.isfinite(s.view(float)).all()
    assert (s['psi_residual']<=s['psi_tolerance']).all()
    h=cfg['dp_m']
    complete=(folder/'summary.json').is_file()
    r=dict(tag=folder.parent.name,t=s['t'][-1],steps=len(s),h=h,backend=device['backend'],**options,
           status='ok' if complete else load('failure.json')['message'])
    if complete:assert abs(s['t'][-1]-cfg['end_s'])<1.e-9
    cap=max(cfg['shift']['limit_over_dp'],r['adaptive_cap'])
    assert np.max(s['shift_max_m']-cap*h*s['shift_scale'])<1.e-12
    for field in ('radial_sites','raised_cap_sites','slide_sites','volume_sites','shift_rejected'):
        r[field]=int(sum(s[field]))
    for field in ('shift_dE','shift_dP','shift_dL'):
        r['max_'+field]=abs(s[field]).max()
    r.update(peak_speed=s['u_max'].max(),cost_ms=np.mean(s['step_ms']),max_shift_h=max(s['shift_max_m'])/h,
             max_psi_residual=s['psi_residual'].max(),psi_iterations=s['psi_iters'].mean(),
             PPE_iterations=s['iterations'].mean(),total_ms=sum(s['step_ms']))
    mask=s['min_after_h']>0
    if mask.any():
        j=np.argmin(np.where(mask,s['min_after_h'],np.inf))
        r.update(whole_minimum_h=s['min_after_h'][j],whole_minimum_time=s['t'][j])
    if cfg['case']=='hydrostatic':
        if complete:r['pressure_error']=load('summary.json')['max_discrete_pressure_error']
    else:
        metrics=compare(folder)
        for k in ['center_pct','offset_pct','front_rmse_mm','front400_mm','P1_peak_kpa','P1_rmse_kpa','P1_bins',
                  'P2_peak_kpa','P3_peak_kpa','P4_peak_kpa','H1_rmse_mm_0.6','max_splash']:
            if k in metrics:r[k]=metrics[k]
        t,_,_,p=signal(folder)
        v,valid=p[0]
        seen=(t>=.35)&(t<=.60)&valid
        if seen.any():r['observed_extreme_kpa']=v[np.argmax(np.where(seen,abs(v),-np.inf))]/1000.
        # Independent checks on the positions actually written after all projections.
        pts=ET.parse(folder/'particles.pvd').findall('Collection/DataSet')
        deep=count=frames=0
        for f in pts:
            when=float(f.get('timestep'))
            if not .34999<=when<=.601:continue
            k=int(Path(f.get('file')).stem.split('_')[-1])-1
            x,a=data(folder/f.get('file'))
            keep=a['splash_size']==0
            tree=cKDTree(x[keep]/h)
            np.testing.assert_allclose(tree.query(tree.data,k=2)[0][:,1].min(),s['min_after_h'][k],atol=1.e-10)
            assert len(tree.query_pairs(.65))==s['close_pairs'][k]
            if when<.44999:continue
            y,b=data(folder/'pressure'/Path(f.get('file')).name)
            keep=b['splash_size']==0
            q=quality(y[keep]/h,b['surface'][keep]>0,1.61/h)
            deep+=q['deep_tags'];count+=q['deep'];frames+=1
        if t[-1]>=.60:
            assert frames==7 and not r['shift_rejected']
            r.update(deep_tags=deep,deep=count)
            r.update({'P1_'+k:a for k,a in stats(t,v,valid).items() if k!='bins'})
            dt=np.maximum(0,np.minimum(t,.6)-np.maximum(t-s['dt'],.35))
            assert abs(sum(dt)-.25)<1.e-10
            r['minimum_h']=s['min_after_h'][(t>=.35)&(t<=.6)].min()
            for field in ('close_pairs','tight_pairs'):
                r[field]=np.average(s[field],weights=dt)
            r['wet_peak_time']=t[np.argmax(np.where(seen,v,-np.inf))] if seen.any() else np.nan
    return r,(cfg,opt,device['backend'],device['uuid'])

def batch(folder):
    rows=[]
    for f in sorted(folder.glob('*/dynamic')):
        if not any((f/n).exists() for n in ('summary.json','failure.json')):continue
        r,settings=audit(f)
        if not rows:ref=settings
        if ref!=settings:raise ValueError(f'non-shift settings changed in {f}')
        rows.append(r)
        print(r['tag'],*[round(r.get(k,np.nan),4) for k in ('t','minimum_h','close_pairs','tight_pairs',
                'slide_sites','P1_peak_kpa','P1_ripple_kpa','center_pct','offset_pct','cost_ms')],flush=True)
    if not rows:raise ValueError('no results')
    save(rows,folder/'metrics.csv')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs='+',type=Path)
    for folder in parser.parse_args().folders:
        print(folder)
        batch(folder)
