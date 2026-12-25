"""Matched pressure operator tests. Keep incomplete windows and coverage explicit."""
import argparse,json
from pathlib import Path
import numpy as np
from shift_compare import audit
from dam_reference import read,save,signal
from corner_diagnosis import stats

def batch(path):
    rows=[]
    for f in sorted(path.glob('*/dynamic')):
        if not any((f/n).exists() for n in ('failure.json','summary.json')):continue
        r,settings=audit(f)
        cfg,opt,*_=settings
        pressure=opt.pop('pressure_wall')
        divergence=opt.pop('wall_divergence','independent')
        assert r['tag']==f'{pressure}_{divergence}' or (r['tag']==pressure and divergence=='independent')
        r.update(pressure_wall=pressure,wall_divergence=divergence)
        assert r['predict_shift'] and r['adaptive_cap']==.04 and not r['slide_shift'] and not r['volume_shift']
        if not rows:ref=settings
        assert settings==ref
        s=read(f/'steps.csv')
        for k in ('radial_pressure_rows','graph_rows','flips'):
            r[k]=int(sum(s[k]))
        if 'joint_rows' in s.dtype.names:
            r.update(joint_rows=int(sum(s['joint_rows'])),joint_fallback=int(sum(s['joint_fallback'])))
            if divergence=='independent':assert not r['joint_rows']
        if cfg['case']=='hydrostatic':
            for threshold in (1.e-6,.001,.1):
                hit=s['u_max']>=threshold
                if hit.any():r[f'time_to_{threshold}']=s['t'][np.argmax(hit)]
        r['max_linear_residual_ratio']=np.max(s['true_residual']/s['tolerance'])
        if cfg['case']=='dam_break':
            t,x,levels,p=signal(f)
            for j,(v,valid) in enumerate(p,1):
                if valid.any():r[f'P{j}_first_s']=t[valid][0]
                if t[-1]<.6:continue
                rise=stats(t,v,valid)
                for key in ('coverage','ripple_kpa','neg_fraction'):
                    r[f'P{j}_{key}']=rise.get(key,np.nan)
                for phase,lo,hi in [('impact',.41,.45),('rise',.45,.6)]:
                    use=(t[1:]>=lo)&(t[1:]<hi)&valid[1:]&valid[:-1]
                    if use.any():
                        r[f'P{j}_{phase}_mean_jump']=np.mean(abs(np.diff(v)[use]))/1000
                        r[f'P{j}_{phase}_max_jump']=np.max(abs(np.diff(v)[use]))/1000
            if t[-1]>=.60:
                mask=(t>=.35)&(t<=.60)
                r['D_before']=np.sqrt(np.mean(s['div_before_rms'][mask]**2))
                r['D_pressure']=np.sqrt(np.mean(s['pressure_div_rms'][mask]**2))
                r['D_after']=np.sqrt(np.mean(s['div_after_rms'][mask]**2))
        print(r['tag'],*[round(r.get(k,np.nan),5) for k in
             ('t','P1_peak_kpa','P1_ripple_kpa','P1_rmse_kpa','P1_neg_fraction','P1_coverage','P1_first_s',
              'P1_rise_mean_jump','front400_mm','radial_pressure_rows','graph_rows','pressure_error','peak_speed')],flush=True)
        rows.append(r)
    if not rows:raise ValueError('no trajectories')
    save(rows,path/'metrics.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch',nargs='+',type=Path)
    for path in p.parse_args().batch:
        print(path)
        batch(path)
