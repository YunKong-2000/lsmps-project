"""Matched dam and still-water measurements. All geometric tests are read-only."""
import argparse
from pathlib import Path
import json
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial import cKDTree
from dam_reference import read,save,signal
from cloud_quality import data,quality
from surface_study import summarize
from light_scan import replay

def frames(folder,kind):
    return [(float(i.get('timestep')),folder/i.get('file')) for i in
            ET.parse(folder/(kind+'.pvd')).findall('Collection/DataSet')]


def parameters(folder):
    cfg=json.loads((folder/'config.json').read_text())
    s=cfg['spatial']
    tag=folder.parent.name
    row=dict(tag=tag,mode=s['surface_mode'])
    if s['surface_mode']=='shibata':
        row.update(bins=s['light_bins'],radius=s['light_radius_over_dp'],threshold=s['light_angle_deg'],
                   gap=s['light_gap_deg'],range_h=s['scan_radius_over_dp'])
    return row,cfg


def check(x,w,a,s):
    if s['surface_mode']!='shibata':return
    keep=a['splash_size']==0
    counts=replay(x[keep],w,s)
    np.testing.assert_array_equal(counts,a['lit_bins'][keep])
    np.testing.assert_array_equal(counts*360>s['light_bins']*s['light_angle_deg'],a['surface'][keep])


def hydro(folder):
    row,cfg=parameters(folder)
    steps=read(folder/'steps.csv')
    _,first=frames(folder,'pressure')[0]
    h=cfg['dp_m']
    w=read(folder/'walls.csv')
    x,a=data(first)
    check(x/h,np.c_[w['x'],w['y']]/h,a,cfg['spatial'])
    expected=a['id']>=len(x)-round(cfg['geometry']['width_m']/h)
    row.update(fp=int(sum(~expected&(a['surface']>0))),fn=int(sum(expected&(a['surface']==0))),
               wrong_ids=' '.join(str(int(i)) for i in a['id'][expected!=a['surface']]),
               t=steps['t'][-1],peak_speed=steps['u_max'].max(),completed=(folder/'summary.json').exists())
    return row


def pairs(x,a,h,time,step,dt,tag):
    """Pair compression and actual shift in one accepted step, measured in units of h."""
    pre=np.c_[a['pre_shift_x'],a['pre_shift_y']]/h
    vel=np.c_[a['pre_shift_u'],a['pre_shift_v']]
    tree=cKDTree(pre)
    i,j=tree.query_pairs(1.5,output_type='ndarray').T
    keep=(a['splash_size'][i]==0)&(a['splash_size'][j]==0)
    i,j=i[keep],j[keep]
    sep=pre[j]-pre[i]
    size=np.linalg.norm(sep,axis=1)
    after=np.linalg.norm(x[i]-x[j],axis=1)
    change=after-size
    dv=vel[j]-vel[i]
    closing=-np.sum(dv*sep,axis=1)/np.maximum(size,1.e-12)
    jump=np.linalg.norm(dv,axis=1)
    high=jump>=np.quantile(jump,.90)
    tight=size<.65
    delta=np.linalg.norm(x-pre,axis=1)
    rate=closing*dt/h
    cap=.01*min(1.,dt/.0005)
    info=dict(tag=tag,step=step,t=time,pairs=len(i),close=int(tight.sum()),after=int((after<.65).sum()),
              minimum=size.min(),minimum_after=after.min(),subhalf=int((size<.5).sum()),
              high=int(high.sum()),high_close=int((tight&high).sum()),opened=int(sum(tight&(change>1.e-10))),
              frozen=int(sum(tight&(delta[i]<1.e-10)&(delta[j]<1.e-10))),
              too_fast=int(sum(tight&(rate>2*cap))),max_shift=delta.max())
    details=[]
    for k in np.flatnonzero(tight|(size==size.min())):
        l,r=i[k],j[k]
        details.append(dict(tag=tag,t=time,step=step,i=int(a['id'][l]),j=int(a['id'][r]),
                   pre=size[k],post=after[k],change=change[k],max_open=2*cap,
                   move_i=delta[l],move_j=delta[r],speed_jump=jump[k],closing_m_s=closing[k],
                   closing_dt_h=rate[k],fs_i=int(a['surface'][l]),fs_j=int(a['surface'][r]),
                   x_m=h*pre[l,0],y_m=h*pre[l,1]))
    return info,details


def diagnose(folder):
    tag=folder.parent.name
    opt,cfg=parameters(folder)
    h=cfg['dp_m']
    row,settings=summarize(folder)
    row.update(opt)
    for key in ('light_bins','light_gap_deg','light_radius_over_dp','light_angle_deg'):
        settings[0]['spatial'].pop(key,None)
    s=cfg['spatial']
    steps=read(folder/'steps.csv')
    walls=read(folder/'walls.csv')
    w=np.c_[walls['x'],walls['y']]/h
    pressure=frames(folder,'pressure')
    flow=dict(frames(folder,'particles'))
    records=[];details=[]
    choices={min(pressure,key=lambda kv:abs(kv[0]-v))[0] for v in [0,.2,.425,.525,.6]}
    for time,file in pressure:
        if time not in choices and not .34999<=time<=.601:continue
        x,a=data(file)
        fluid=a['splash_size']==0
        if time in choices:check(x/h,w,a,s)
        if not .34999<=time<=.601:continue
        z=x[fluid]/h
        flag=a['surface'][fluid]>0
        q=quality(z,flag,1.61/h)
        y,b=data(flow[time])
        np.testing.assert_array_equal(a['id'],b['id'])
        k=int(file.stem.split('_')[-1])
        rec,detail=pairs(y/h,b,h,time,k,steps['dt'][k-1],tag)
        details.extend(detail)
        rad=opt.get('radius',.5)
        near=cKDTree(z).query(z,k=2)[0][:,1]
        dw=cKDTree(w).query(z)[0]
        rec.update(deep=q['deep'],deep_tags=q['deep_tags'],bottom_deep_tags=q['bottom_deep_tags'],
                   inside_fluid=int(sum(near<rad-1.e-10)),inside_wall=int(sum(dw<rad-1.e-10)))
        records.append(rec)
    t,_,_,p=signal(folder)
    v,wet=p[0]
    valid=wet&(t>=.35)&(t<=.60)
    if valid.any():
        i=int(np.argmax(np.where(valid,abs(v),-np.inf)))
        row.update(P1_observed_absmax_signed_kpa=v[i]/1000,P1_observed_step=i+1,
                   P1_observed_time=t[i],P1_observed_dt=steps['dt'][i])
    if row['t']>=.60:
        win=[x for x in records if x['t']>=.44999]
        assert len(win)==7, (folder,len(win))
        def total(k):return sum(x[k] for x in win)
        row.update(deep=total('deep'),deep_tags=total('deep_tags'),bottom_tags=total('bottom_deep_tags'),
                   close=total('close'),after=total('after'),opened=total('opened'),frozen=total('frozen'),
                   too_fast=total('too_fast'),subhalf=total('subhalf'),min_pre=min(x['minimum'] for x in win),
                   min_post=min(x['minimum_after'] for x in win),high_rate=total('high_close')/total('high'),
                   other_rate=(total('close')-total('high_close'))/(total('pairs')-total('high')),
                   inside_fluid=total('inside_fluid'),inside_wall=total('inside_wall'))
        for j,(v,ok) in enumerate(p,1):
            m=ok&(t>=.35)&(t<=.6)
            if not m.any():continue
            row[f'P{j}_peak_s']=t[np.argmax(np.where(m,v,-np.inf))]
            row[f'P{j}_min_kpa']=np.min(v[m])/1000
    return row,settings,records,details


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch',type=Path)
    p.add_argument('--static',action='store_true')
    p.add_argument('--tags',nargs='+')
    args=p.parse_args()
    items=sorted(args.batch.glob('*/dynamic')) if not args.tags else [args.batch/i/'dynamic' for i in args.tags]
    if not items:p.error('empty batch')
    if args.static:
        save([hydro(d) for d in items],args.batch/'hydro.csv')
        return
    rows=[];details=[];records=[]
    for folder in items:
        row,settings,rec,pair=diagnose(folder)
        if not rows:ref=settings
        assert ref==settings,'non-detector settings changed'
        rows.append(row);records.extend(rec);details.extend(pair)
        print(row['tag'],*[round(row.get(k,np.nan),4) for k in ('t','first_fp','first_fn','corner_fraction',
              'deep_tags','P1_peak_kpa','P1_ripple_kpa','P1_neg_fraction','P1_rmse_kpa','close','min_pre')],flush=True)
    save(rows,args.batch/'metrics.csv')
    if records:save(records,args.batch/'frames.csv')
    if details:save(details,args.batch/'pairs.csv')

if __name__=='__main__':
    main()
