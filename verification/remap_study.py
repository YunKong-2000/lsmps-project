"""Run a factorial test or audit a returned directory without changing any state."""
import argparse
from pathlib import Path
import subprocess
import json
import numpy as np
from xml.etree import ElementTree as ET
from cloud_quality import data
from dam_reference import compare, save, read
from impact_metrics import volume
from tensor_study import frame

GROUPS = {'taylor':('taylor',0,False),'none':('none',0,False),
          'momentum':('momentum',0,False),'kinetic':('kinetic',0,False),
          'mechanical':('mechanical',0,False),'rate':('taylor',.0005,False),
          'combo':('mechanical',.0005,False),'fixed':('mechanical',.0005,True),
          'freezeOnly':('taylor',0,True),'kinRate':('kinetic',.0005,False)}


def invariants(x,v,m):
    p=m[:,None]*v
    return np.array([*p.sum(axis=0),np.sum(x[:,0]*p[:,1]-x[:,1]*p[:,0]),
                     .5*np.sum(p*v),9.81*np.sum(x[:,1]*m)])


def audit_run(folder,snapshots):
    cfg=json.loads((folder/'config.json').read_text())
    opt=json.loads((folder/'stabilization.json').read_text())
    h=cfg['dp_m']
    assert cfg['shift']['wall']=='guarded' and cfg['shift']['mode']=='tensor'
    assert cfg['shift']['tensor_gain']==.005 and opt['splash_enabled'] and opt['projection']=='compatible'
    name=folder.parent.name
    s=read(folder/'steps.csv')
    out=compare(folder)
    mode,tau,fixed=opt['remap'],opt['shift_time_s'],opt['freeze_surface_shift']
    if name in GROUPS:
        assert (mode,tau,fixed)==GROUPS[name]
    out.update(remap=mode,shift_time=tau,fixed=fixed,shift_rejected=int(s['shift_rejected'].sum()))
    np.testing.assert_allclose(s['shift_scale'],np.minimum(1.,s['dt']/tau) if tau else 1.)
    assert np.all(s['shift_max_m']<=s['shift_scale']*.01*h+1.e-12)
    if mode!='taylor':
        assert np.max(s['shift_dP'])<1.e-9
    if mode in ('kinetic','mechanical'):
        assert max(abs(s['shift_dL']))<1.e-9
        assert max(abs(s['shift_dE' if mode=='kinetic' else 'shift_dMechanical']))<1.e-9
    for stop,label in [(.35,'35'),(.5,'50'),(.60,'60')]:
        if s['t'][-1]<stop:continue
        frac=np.clip((stop-s['t']+s['dt'])/s['dt'],0,1)
        for k in ('shift_dP','shift_px','shift_py','shift_dL','shift_dE','shift_dU','shift_dMechanical','shift_path_m'):
            out[k+'_'+label]=np.sum(s[k]*frac)
            out[k+'_abs_'+label]=np.sum(abs(s[k])*frac)
        out['path_h_'+label]=out['shift_path_m_'+label]/h
        out['P_net_'+label]=np.hypot(out['shift_px_'+label],out['shift_py_'+label])
        out['remap_declined_'+label]=int(s['shift_rejected'][s['t']<=stop].sum())
    if not opt['shift_audit']:return cfg,opt,out
    wall=read(folder/'walls.csv')
    left=(wall['nx']==-1)&(wall['y']<.15)
    samples=np.c_[wall['x'][left],wall['y'][left]]/h
    items=ET.parse(folder/'particles.pvd').findall('Collection/DataSet')
    x0,initial=data(folder/items[0].get('file'))
    m=cfg['rho_kg_m3']*initial['area']
    E0=np.sum(9.81*m*x0[:,1])
    A0=np.array(volume(x0,h,1.5))
    prepost=[]
    for item in items[1:]:
        t=float(item.get('timestep'))
        k=int(np.argmin(abs(s['t']-t)))
        assert abs(s['t'][k]-t)<1.e-10
        x,a=data(folder/item.get('file'))
        assert np.array_equal(a['id'],initial['id']) and np.array_equal(a['area'],initial['area'])
        y=np.c_[a['pre_shift_x'],a['pre_shift_y']]
        u=np.c_[a['pre_shift_u'],a['pre_shift_v']]
        v=np.c_[a['u'],a['v']]
        before=invariants(y,u,m)
        after=invariants(x,v,m)
        np.testing.assert_allclose(after-before,[s[j][k] for j in
            ['shift_px','shift_py','shift_dL','shift_dE','shift_dU']],atol=1.e-9,rtol=1.e-8)
        np.testing.assert_allclose(after[3],s['kinetic_J_m'][k],atol=1.e-9)
        assert np.max(np.linalg.norm(v[a['splash_size']>0]-u[a['splash_size']>0],axis=1),initial=0.)<1.e-11
        new=np.array(volume(x,h,1.5))
        area_before=np.array(volume(y,h,1.5))
        change=(new-area_before)/A0*100
        row=dict(case=name,t=t,shift_area_pp=change[0],shift_offset_pp=change[1],
                 drift_pct=100*(new[0]/A0[0]-1),offset_pct=100*(new[1]/A0[1]-1),
                 mechanical_J=after[3]+after[4],mechanical_pct=100*((after[3]+after[4])/E0-1),
                 path_step_h=np.mean(np.linalg.norm(x-y,axis=1))/h,
                 velocity_step_rms=np.sqrt(np.mean(np.sum((u-v)**2,axis=1))),
                 weight_m2=sum(a['area']))
        snapshots.append(row)
        if abs(t-.5)<=cfg['dt_max_s']+1.e-9 and s['t'][-1]>=.5 and 'area50' not in out:
            out.update(area50=row['drift_pct'],offset50=row['offset_pct'],flow_dE_pct50=row['mechanical_pct'],
                       nn50=frame(x/h,a['id'],samples,round(.6/h))['nn'])
        if abs(t-.6)<=cfg['dt_max_s']+1.e-9 and s['t'][-1]>=.6 and 'flow_dE_pct' not in out:
            out.update(flow_dE_pct=row['mechanical_pct'],nn60=frame(x/h,a['id'],samples,round(.6/h))['nn'])
        if t<=.60+cfg['dt_max_s']:prepost.append(change)
    if len(prepost)>=20 and s['t'][-1]>=.5:
        out['area_step_mae50_pp']=np.abs(prepost[:20]).mean(axis=0)[0]
    if len(prepost)>=24 and s['t'][-1]>=.6:
        val=np.abs(prepost[:24])
        out.update(area_step_mae_pp=val[:,0].mean(),offset_step_mae_pp=val[:,1].mean())
    return cfg,opt,out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch',type=Path)
    p.add_argument('--exe',type=Path)
    p.add_argument('--dp',type=float,default=.0125)
    p.add_argument('--dt-max',type=float,default=.0005)
    p.add_argument('--end',type=float,default=1.5)
    p.add_argument('--groups',nargs='+',choices=GROUPS)
    args=p.parse_args()
    base=args.batch
    base.mkdir(exist_ok=True,parents=True)
    groups=args.groups or (list(GROUPS) if args.exe else [tag for tag in GROUPS if (base/tag/'dynamic').exists()])
    if not groups:p.error('no study runs')
    if args.exe and any((base/tag).exists() for tag in groups):raise FileExistsError('choose a fresh directory')
    rows,frames=[],[]
    for tag in groups:
        if args.exe:
            mode,tau,fixed=GROUPS[tag]
            cmd=[str(args.exe.resolve()),'--case','dam_break','--shift','tensor','--wall-shift','guarded',
                 '--tensor-gain','.005','--projection','compatible','--splash','--filter','0','--shift-audit',
                 '--dp',str(args.dp),'--dt-max',str(args.dt_max),'--end',str(args.end),'--steps','12000',
                 '--field-period','.025','--remap',mode,'--output',str(base/tag)]
            if tau:cmd+=['--shift-time',str(tau)]
            if fixed:cmd+=['--freeze-surface-shift']
            with (base/(tag+'.log')).open('x') as log:
                code=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
            if code and not (base/tag/'dynamic/failure.json').exists():raise RuntimeError(tag)
        cfg,opt,row=audit_run(base/tag/'dynamic',frames)
        for k in ['remap','shift_time_s','freeze_surface_shift']:opt.pop(k)
        signature=(cfg,opt,row['backend'])
        if rows:assert signature==ref,'unmatched inputs'
        else:ref=signature
        rows.append(row)
        print(tag,*[round(row.get(k,float('nan')),5) for k in ('t','front_rmse_mm','P1_peak_kpa',
              'P1_rmse_kpa','shift_dP_60','shift_dMechanical_abs_60','path_h_60','center_pct',
              'area_step_mae_pp','flow_dE_pct','shift_rejected')],flush=True)
    save(rows,base/'metrics.csv')
    if frames:save(frames,base/'snapshot_budget.csv')


if __name__=='__main__':
    main()
