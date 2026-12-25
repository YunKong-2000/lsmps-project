"""Audit stage energies and finite budgets without treating an iteration cap as convergence."""
import json
from pathlib import Path
import argparse
import numpy as np
from dam_reference import read,signal,save,pressure_bins,REF
from corner_diagnosis import stats


def inspect(d):
    load=lambda name:json.loads((d/name).read_text())
    opt=load('stabilization.json')
    cfg=load('config.json')
    s=read(d/'steps.csv')
    assert np.isfinite(s.view(float)).all()
    assert opt['predict_shift'] and opt['adaptive_cap']==.04 and not opt['volume_shift'] and not opt['slide_shift']
    dev=load('environment.json')
    limit=opt.pop('adjoint_iters')
    repair=opt.pop('projection_iterations')
    method=opt.pop('projection')
    t=s['t']
    complete=(d/'summary.json').exists()
    status='complete' if complete else load('failure.json')['message']
    if complete:assert abs(t[-1]-cfg['end_s'])<1.e-10
    before,after,drop=[s[key] for key in ('predictor_ke','projected_ke','correction_ke')]
    good=s['true_residual']<=s['tolerance']
    assert np.array_equal(good,s['pressure_converged'])
    closure=abs(after+drop-before)/np.maximum(before,1.e-28)
    ratio=after/np.maximum(before,1.e-28)
    if limit:
        assert np.all(after<=before+1.e-10*(1+before))
        assert np.max(closure)<1.e-9
    else:assert good.all()
    r=dict(tag=d.parent.name,backend=dev['backend'],case=cfg['case'],h=cfg['dp_m'],t=t[-1],status=status,
           cg_budget=limit,repair=repair,projection=method,steps=len(s),converged_steps=int(good.sum()),
           median_residual_ratio=np.median(s['true_residual']/s['tolerance']),iterations=s['iterations'].mean(),
           max_line_change=max(abs(1-s['line_scale'])),max_orthogonality_error=max(closure),
           energy_growth_steps=int(sum((after-before)>1.e-10*(1+before))),
           max_energy_gain=max(ratio),first_ratio=ratio[0],max_velocity=max(s['u_max']),cost=s['step_ms'].mean(),
           contact_steps=int(sum(s['contacts']>0)),max_pressure=max(s['p_max']),min_pressure=min(s['p_min']))
    if cfg['case']=='hydrostatic':
        r.update(first_u=s['u_max'][0],first_p_min=s['p_min'][0],first_p_max=s['p_max'][0])
        if complete:r['pressure_error']=load('summary.json')['max_discrete_pressure_error']
    else:
        _,front,_,p=signal(d)
        if t[-1]>=.4:r['front400']=np.interp(.4,t,front)*1000
        if t[-1]>=.6:
            mask=(t>=.35)&(t<=.6)
            for key in ('div_before_rms','pressure_div_rms','div_after_rms'):
                r[key]=np.mean(s[key][mask]**2)**.5
            ref=read(REF/'typical.csv')
            edges=np.linspace(.42,.60,37)
            for j,(v,wet) in enumerate(p,1):
                use=mask&wet
                if not use.any():continue
                r[f'P{j}_peak_kpa']=max(v[use])/1000
                r[f'P{j}_min_kpa']=min(v[use])/1000
                m=stats(t,v,wet)
                for k in ('ripple_kpa','coverage','neg_fraction'):r[f'P{j}_'+k]=m.get(k,np.nan)
                actual=pressure_bins(t,v,wet,edges)
                obs=pressure_bins(ref['t_s'],ref[f'P{j}_Pa'],np.ones(len(ref),bool),edges)
                valid=np.isfinite(actual)
                r[f'P{j}_bins']=sum(valid)
                if valid.any():r[f'P{j}_rmse_kpa']=np.mean((actual[valid]-obs[valid])**2)**.5/1000
    return r,(cfg,opt,dev['uuid'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('groups',type=Path,nargs='+')
    args=p.parse_args()
    rows=[]
    for path in args.groups:
        ref=None
        for d in sorted(path.glob('*/dynamic')):
            if not any((d/name).is_file() for name in ['failure.json','summary.json']):continue
            r,cfg=inspect(d)
            if ref is None:ref=cfg
            assert cfg==ref,'settings outside projection differ'
            rows.append(dict(group=path.name,**r))
            print(path.name,r['tag'],r['converged_steps'],r['steps'],*[round(r.get(k,np.nan),6)
               for k in ('t','max_velocity','max_energy_gain','P1_peak_kpa','P1_ripple_kpa','P1_coverage','cost')],flush=True)
    save(rows,args.out)


if __name__=='__main__':main()
