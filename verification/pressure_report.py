"""Matched first-difference effects, stage diagnostics, and independent P1 budget."""
import argparse,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from pressure_events import load
from dam_reference import read,signal,save

HOLD=('wet','flux','wall','labels','joint')
PAIRED=('no_remap','no_repair','defect','carry','raw_carry','contact','zero_q')
MODES=('base',)+HOLD+PAIRED

def table(path):
    with path.open() as f:return list(csv.DictReader(f))

def coefficients(f,h):
    z=(1.61-f['xp'])/h
    y=np.abs(f['yp']-.003)
    w=np.maximum(0,1-z/3)*np.maximum(0,1-y/(.0021+1.5*h))*(f['spray']==0)
    mass=w.sum();lin=np.sum(w*z);quad=np.sum(w*z*z);det=mass*quad-lin**2
    if not ((z<1.5)&(y<.0021+h)&(f['spray']==0)).any() or det<=.05*mass**2:return None
    return w*(quad-lin*z)/det

def wet_changes(now,old,w,h,i):
    xy=np.array([now['xp'][i],now['yp'][i]])
    ids=np.flatnonzero(np.linalg.norm(w-xy,axis=1)<3.8*h)
    if len(ids)==0:return []
    def distance(f):
        pos=np.c_[f['xp'],f['yp']]
        return cKDTree(pos[f['spray']==0]).query(w[ids])[0]/h
    d0,d1=distance(old),distance(now)
    return [(j,x,y) for j,x,y in zip(ids,d0,d1) if (x<1.15)!=(y<1.15)]

def report(root,out):
    frames,h=load(root)
    first=int(frames[0]['step'])
    q=read(root/'walls.csv')
    wall=np.c_[q['x'],q['y']]
    _,_,_,probes=signal(root)
    p1,wet=probes[0]
    replay=table(out/'replay.csv')
    d={(int(r['step']),int(r['id']),r['mode']):r for r in replay}
    detail=table(out/'detail.csv')
    by_frame={int(r['step']):r for r in detail}
    base=[r for r in replay if r['mode']=='base']
    for r in detail:
        k=int(r['step'])
        assert abs(float(r['balance_error']))<1.e-6
        if wet[k-1]:assert abs(float(r['p1'])-p1[k-1])<.05
        if not int(r['fs']):
            assert abs(float(r['p'])-sum(float(r[key]) for key in ['p_div','p_flux','p_neighbors']))<.05
    for r in replay:
        if int(r['ok']):assert float(r['residual'])<=float(r['tolerance'])
    print('validated frames',len(by_frame),'max Pa error',max(float(r['dp_error']) for r in base),
          'max divergence error',max(float(r['div_error']) for r in base),'invalid',sum(not int(r['ok']) for r in replay))
    def row(k,i,kind,phase,rank):
        # Use the same particle on both sides even when the pressure row disappears.
        field='p1' if kind=='probe' else 'p'
        r=dict(step=k,t=frames[k-first]['t'],id=i,kind=kind,phase=phase,rank=rank)
        old,now=frames[k-first-1],frames[k-first]
        r.update(x=now['xp'][i],y=now['yp'][i],fs_old=old['fs'][i],fs=now['fs'][i],
                 order_old=old['order'][i],order=now['order'][i],
                 p_old=old['p'][i],p=now['p'][i])
        for m in MODES:
            curr=float(d[k,i,m][field])
            before=float(d[k-1,i,'base' if m in HOLD else m][field])
            r[m]=(curr-before)/1000
        return r
    selected=[];changed=[];tracks=[]
    for r in table(out/'events.csv'):
        k,i=int(r['step']),int(r['id'])
        b=row(k,i,r['kind'],r['phase'],int(r['rank']))
        assert abs(abs(b['base'])*1000-float(r['jump_pa']))<.05
        selected.append(b)
        for j,x,y in wet_changes(frames[k-first],frames[k-first-1],wall,h,i):
            changed.append(dict(step=k,id=i,kind=r['kind'],wall=int(q['point'][j]),x=wall[j,0],y=wall[j,1],
                                prev_d=x,curr_d=y,old_q=frames[k-first-1]['q'][j],q=frames[k-first]['q'][j]))
        if r['rank']=='1':
            for s in range(k-5,k+6):
                f=frames[s-first]
                tracks.append(dict(kind=r['kind'],phase=r['phase'],target=k,step=s,id=i,t=f['t'],
                                **{key:f[key][i] for key in ['xp','yp','p','fs','order','spray','div','dp','dr','da','du','dv','guard']}))
    save(selected,out/'event_effects.csv')
    if changed:save(changed,out/'wall_changes.csv')
    save(tracks,out/'tracks.csv')
    groups=defaultdict(list)
    for b in selected:groups['top',b['phase'],b['kind']].append(b)
    observed=[];budget=[]
    for r in table(out/'timeline.csv'):
        k=int(r['step']);phase=r['phase']
        for kind in ('wall','global','probe'):
            i=int(r['global_id' if kind=='probe' else kind+'_id'])
            if i<0 or (kind=='probe' and not np.isfinite(float(r['p1_jump']))):continue
            b=row(k,i,kind,phase,0)
            jump=float(r['p1_jump' if kind=='probe' else kind+'_jump'])
            assert abs(abs(b['base'])*1000-jump)<.05
            observed.append(b);groups['all',phase,kind].append(b)
            if kind=='probe':
                old,now=frames[k-first-1],frames[k-first]
                c0,c1=coefficients(old,h),coefficients(now,h)
                pressure=.5*np.sum((c0+c1)*(now['p']-old['p']))/1000
                geometry=.5*np.sum((c1-c0)*(now['p']+old['p']))/1000
                assert abs(pressure+geometry-b['base'])<.00005
                budget.append(dict(step=k,phase=phase,t=now['t'],delta=b['base'],pressure=pressure,
                                   geometry=geometry,gain=sum(abs(c1)),p1=p1[k-1]/1000))
    save(observed,out/'increments.csv');save(budget,out/'probe_budget.csv')
    summary=[]
    for (sample,phase,kind),group in groups.items():
        basejump=np.array([r['base'] for r in group])
        for m in MODES:
            alt=np.array([r[m] for r in group])
            good=np.isfinite(alt)
            if not good.any():continue
            x,y=basejump[good],alt[good]
            summary.append(dict(sample=sample,phase=phase,kind=kind,mode=m,total=len(group),valid=len(x),
                            mean_before=np.mean(abs(x)),mean_after=np.mean(abs(y)),
                            rms_before=np.mean(x*x)**.5,rms_after=np.mean(y*y)**.5,
                            abs_reduction=1-sum(abs(y))/sum(abs(x)) if sum(abs(x)) else np.nan,
                            rms_reduction=1-np.linalg.norm(y)/np.linalg.norm(x) if np.linalg.norm(x) else np.nan,
                            mean_effect=np.mean(abs(y-x)),improved=int(sum(abs(y)<abs(x)-1.e-5))))
    save(summary,out/'summary.csv')
    next_map={int(r['step']):r for r in replay if r['mode']=='defect'}
    stages=[]
    for k,r in sorted(by_frame.items()):
        f=frames[k-first]
        keep=f['fs']==0
        def rms(x):return np.sqrt(np.mean(x[keep]**2))
        stages.append(dict(step=k,t=f['t'],star=rms(f['div']),pressure=rms(f['dp']),repair=rms(f['dr']),
                           final=rms(f['da']),corrected=float(next_map[k]['div_pressure_rms']),
                           **{key:r[key] for key in ['rms_fluid','rms_wall','rms_trace','rms_algebraic']}))
    save(stages,out/'stages.csv')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    report(args.root,args.out)
