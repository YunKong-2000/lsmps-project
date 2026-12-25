"""Downstream impact audit. No time shift, negative-pressure clipping or filling dry bins."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from dam_reference import signal, read, REF, save, PROBES, pressure_bins


def stats(t,y,wet,start=.45,end=.60,include=None):
    # Linear interpolation within supported time steps. Compute a within-bin
    # standard deviation using exact integrals, with raw extrema kept separately.
    t=np.asarray(t)
    y=np.asarray(y)/1000.
    assert t[0]<=start and t[-1]>=end and np.all(np.diff(t)>0)
    m=(t>=start)&(t<=end)&wet
    if not m.any():return {}
    edges=np.linspace(start,end,1+round((end-start)/.005))
    time=neg=variance=0.
    included=0.
    bins={}
    for k,(a,b) in enumerate(zip(edges,edges[1:])):
        i=(t[:-1]<b)&(t[1:]>a)&wet[:-1]&wet[1:]
        lo=np.maximum(a,t[:-1][i])
        hi=np.minimum(b,t[1:][i])
        left=np.interp(lo,t,y)
        right=np.interp(hi,t,y)
        dt=hi-lo
        duration=dt.sum()
        if duration<=0:continue
        time+=duration
        neg+=np.sum(dt[(left<0)&(right<0)])
        cross=(left<0)!=(right<0)
        neg+=np.sum(dt[cross]*(-np.minimum(left[cross],right[cross]))/abs(right[cross]-left[cross]))
        if duration<.95*(b-a) or (include is not None and k not in include):continue
        bins[k]=True
        included+=duration
        mean=np.sum(dt*(left+right)*.5)/duration
        variance+=np.sum(dt*(left*left+left*right+right*right)/3)-duration*mean*mean
    return dict(bins=" ".join(map(str,bins)),min_kpa=y[m].min(),max_kpa=y[m].max(),coverage=time/(end-start),
                neg_fraction=neg/time if time else None,used=included/(end-start),
                ripple_kpa=np.sqrt(max(0.,variance)/included) if included else None)


def crossings(t,x,targets):
    out=[]
    for target in targets:
        k=np.flatnonzero(x>=target)
        if not len(k):out.append(np.nan);continue
        i=k[0]
        out.append(t[0] if i==0 else np.interp(target,x[i-1:i+1],t[i-1:i+1]))
    return out


def corner_log(root,t,pressure):
    cfg=json.loads((root/'config.json').read_text())
    h=cfg['dp_m']
    width=cfg['geometry']['width_m']
    w=read(root/'walls.csv')
    local=(width-w['x']<=3*h)&(w['y']<=3*h)
    walls=np.c_[width-w['x'][local],w['y'][local]]/h
    s=read(root/'steps.csv')
    p=read(root/'corner.csv')
    pivot=np.r_[0,np.flatnonzero(np.diff(p['step']))+1,len(p)]
    out=[]
    for a,b in zip(pivot,pivot[1:]):
        batch=p[a:b]
        j=int(batch['step'][0])-1
        assert abs(batch['t'][0]-t[j])<1.e-10
        mask=(batch['dx_h']<=3)&(batch['y_h']<=3)
        f=batch[mask]
        fs=f['fs']>0
        spray=f['splash']>0
        candidates=f['enclosed']>0
        fluid=batch[batch['splash']==0]
        pts=np.c_[fluid['dx_h'],fluid['y_h']]
        wet=cKDTree(pts).query(walls)[0]<1.15
        added=int(batch['added_wall_bits'][0]) if 'added_wall_bits' in batch.dtype.names else 0
        wet|=((added>>np.arange(len(walls)))&1).astype(bool)
        v,ok=pressure[0]
        weight=np.maximum(0,1-fluid['dx_h']/3)*np.maximum(0,
                1-np.abs(fluid['y_h']-.003/h)/(.0021/h+1.5))
        supported=weight>0
        z=fluid['dx_h']
        mu=weight.sum()
        den=weight@(z*z)*mu-(weight@z)**2
        gain=0.
        lower=upper=raw=avg=np.nan
        negative_weight=0.
        if ok[j]:
            assert den>0 and supported.any()
            coef=weight*(weight@(z*z)-z*(weight@z))/den
            raw=coef@fluid['p']
            assert np.isclose(raw,v[j],rtol=1.e-8,atol=1.e-5)
            gain=np.sum(abs(coef))
            negative_weight=-np.minimum(coef,0).sum()
            lower,upper=fluid['p'][supported].min(),fluid['p'][supported].max()
            avg=weight@fluid['p']/mu
        def ids(flag):
            return ' '.join(str(int(i)) for i in f['id'][flag])
        out.append(dict(step=j+1,t=t[j],dt=s['dt'][j],n=len(f),surface=int(sum(fs&~spray)),
                        splash=int(sum(spray)),enclosed=int(sum(candidates)),
                        surface_ids=ids(fs&~spray),enclosed_ids=ids(candidates),
                        newly_internal=ids(~fs&(f['old_fs']>0)),wall_dry=int(sum(~wet)),
                        added_bits=added,wet_bits=sum(1<<i for i,vv in enumerate(wet) if vv),
                        probe_valid=int(ok[j]),P1=raw,probe_min=lower,probe_max=upper,
                        weighted_mean=avg,gain=gain,negative_weight=negative_weight,div_peak=max(abs(f['div_star']),default=0.),
                        ppe_residual=s['true_residual'][j],tolerance=s['tolerance'][j]))
    return out


def shadow(root,t,pressure,rows):
    tests=read(root/'shadow.csv')
    if not len(tests):return []
    samples=np.genfromtxt(root/'shadow_probes.csv',delimiter=',',names=True,dtype=None,
                           encoding='utf8',ndmin=1)
    checks=[]
    assert len(tests)==sum(row['enclosed']>0 for row in rows)
    for j,z in enumerate(PROBES):
        subset=samples[(samples['quantity']=='wall_Pa')&(samples['position']==z)]
        good=tests['status']==0
        assert len(subset)==sum(good)
        ix=tests['step'][good].astype(int)-1
        np.testing.assert_allclose(t[ix],subset['t'],rtol=0,atol=1.e-10)
        v,ok=pressure[j]
        use=ok[ix]&(subset['wet']==1)
        for a,b,c in zip(ix[use],subset['value'][use],tests['changed'][good][use]):
            checks.append(dict(step=a+1,t=t[a],probe=j+1,n_changed=int(c),base=v[a],alternate=b,
                               delta=b-v[a],prev=v[a-1] if ok[a-1] else np.nan))
    return checks


def analyze(batch,output,stop,second=None):
    if stop<=.45 or abs(stop/.005-round(stop/.005))>1.e-8:raise ValueError('choose 5 ms window end >.45')
    output.mkdir(exist_ok=True,parents=True)
    ex=read(REF/'typical.csv')
    ref=read(REF/'kinematics.csv')
    impact=[]; travel=[]; reconstruction=[]
    targets=[.265,.514,.7625,.85,.95,1.0]
    def report(label,t,p):
        for j,(v,wet) in enumerate(p,1):
            win=(t>=.35)&(t<=stop)&wet
            if not np.any(win):continue
            pk=np.flatnonzero(win)[v[win].argmax()]
            arrival=np.flatnonzero(wet & (v>=1000))
            impact.append(dict(run=label,probe=j,first_kpa_s=t[arrival[0]] if len(arrival) else None,
                peak_s=t[pk],peak_kpa=v[pk]/1000,**stats(t,v,wet,end=stop)))
    report('typical',ex['t_s'],[(ex['P%d_Pa'%j],np.ones(len(ex),bool)) for j in range(1,5)])
    frontref=ref[np.isfinite(ref['gate_distance_m'])]
    for x,when in zip(targets,crossings(frontref['t_s'],frontref['gate_distance_m'],targets)):
        travel.append(dict(run='figure12',distance=x,t=when))
    runs={'shadow':batch,'check':batch}
    if second is not None:
        runs.update({'support':second,'both':second})
    signals={}
    events=[]
    for name,folder in runs.items():
        root=folder/name/'dynamic'
        cfg=json.loads((root/'config.json').read_text())
        opt=json.loads((root/'stabilization.json').read_text())
        assert opt['corner_check']==(name in ('check','both'))
        assert opt.get('corner_support',False)==(name in ('support','both'))
        assert opt['corner_shadow']==(name=='shadow')
        signature=(cfg,{key:v for key,v in opt.items() if key not in ('corner_shadow','corner_check','corner_support')},
                   json.loads((root/'environment.json').read_text())['uuid'])
        if name=='shadow':matched=signature
        else:assert signature==matched,'unmatched inputs or device'
        t,x,levels,p=signal(root)
        if t[-1]<stop:raise ValueError(f'{name} stopped at {t[-1]}, shorten the common window')
        report(name,t,p)
        signals[name]=(t,p)
        for dist,when in zip(targets,crossings(t,x,targets)):
            travel.append(dict(run=name,distance=dist,t=when))
        rows=corner_log(root,t,p)
        save(rows,output/(name+'_steps.csv'))
        wall_t=np.array([r['t'] for r in rows])
        mask=np.array([bool(r['probe_valid']) for r in rows])
        if wall_t[0]<.45:
            for field in ['P1','weighted_mean','probe_min','probe_max']:
                vals=np.array([r[field] if r['probe_valid'] else 0. for r in rows])
                reconstruction.append(dict(run=name,field=field,**stats(wall_t,vals,mask,end=stop)))
        valid=[r for r in rows if .45<=r['t']<=stop and r['probe_valid']]
        negative=[r for r in valid if r['P1']<0]
        changes=[(a,b) for a,b in zip(rows,rows[1:]) if a['probe_valid'] and b['probe_valid']
                 and a['t']>=.45 and b['t']<=stop]
        jumps=[(a,b) for a,b in changes if abs(b['P1']-a['P1'])>5000]
        events.append(dict(run=name,end=t[-1],valid=len(valid),negative=len(negative),
                         nonnegative_inputs=sum(r['probe_min']>=0 for r in negative),
                         flagged_steps=sum(r['enclosed']>0 for r in valid),
                         negative_with_fs=sum(r['surface']>0 for r in negative),
                         jumps=len(jumps),jump_tag=sum(a['surface_ids']!=b['surface_ids'] for a,b in jumps),
                         jump_wet=sum(a['wet_bits']!=b['wet_bits'] for a,b in jumps),
                         jump_either=sum(a['wet_bits']!=b['wet_bits'] or a['surface_ids']!=b['surface_ids'] for a,b in jumps),
                         flips=sum(a['surface_ids']!=b['surface_ids'] for a,b in changes),
                         wet_flips=sum(a['wet_bits']!=b['wet_bits'] for a,b in changes)))
        if name=='shadow':
            other=shadow(root,t,p,rows)
            if other:save(other,output/'replay.csv')
            elif (output/'replay.csv').exists():raise ValueError('stale replay, use a new output directory')
        print(name,round(t[-1],6),'first, last candidate',next((r['t'] for r in rows if r['enclosed']),None),
              next((r['t'] for r in rows[::-1] if r['enclosed']),None))
    for j in range(1,5):
        group=[r for r in impact if r['probe']==j]
        common=set.intersection(*(set(map(int,r['bins'].split())) for r in group))
        edges=np.linspace(.42,stop,round((stop-.42)/.005)+1)
        series={}
        for r in group:
            if r['run']=='typical':
                ts=ex['t_s'];v=ex[f'P{j}_Pa'];ok=np.ones(len(ts),bool)
            else:
                ts,pr=signals[r['run']]
                v,ok=pr[j-1]
            series[r['run']]=pressure_bins(ts,v,ok,edges)
            same=stats(ts,v,ok,end=stop,include=common)
            r['common_bins']=len(common)
            r['common_ripple_kpa']=same['ripple_kpa']
        valid=np.all(np.isfinite(list(series.values())),axis=0)
        for r in group:
            diff=series[r['run']]-series['typical']
            r['rmse_bins']=valid.sum()
            r['common_rmse_kpa']=np.sqrt(np.mean(diff[valid]**2))/1000 if valid.any() else None
    if reconstruction:save(reconstruction,output/'probe_reconstruction.csv')
    save(events,output/'events.csv')
    save(impact,output/'impact.csv')
    save(travel,output/'front.csv')
    for a in impact:
        print(a['run'],a['probe'],*[round(a[k],4) if a[k] is not None else None for k in
          ('peak_s','peak_kpa','min_kpa','ripple_kpa','neg_fraction','coverage')])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--stop',type=float,default=.60,help='end of 5 ms bins starting at 0.45 s')
    p.add_argument('--support-batch',type=Path)
    args=p.parse_args()
    analyze(args.batch,args.output,args.stop,args.support_batch)
