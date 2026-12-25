"""Lobovsky et al. H=300 mm. No time alignment and no extrapolation after failures."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from splash_audit import audit

REF=Path(__file__).parent/'lobovsky'
GAUGES=[.30,.865,1.114,1.3625]
PROBES=[.003,.015,.030,.080]


def read(path):
    return np.genfromtxt(path,names=True,delimiter=',',ndmin=1)


def signal(folder):
    cfg=json.loads((folder/'config.json').read_text())
    g=cfg['geometry']
    assert cfg['case']=='dam_break' and [g['width_m'],g['height_m'],g['column_width_m'],g['water_depth_m']]==[1.61,.60,.60,.30]
    assert g['gauge_x_m']==GAUGES and g['probe_y_m']==PROBES and g['probe_diameter_m']==.0042
    assert cfg['rho_kg_m3']==1000 and cfg['gravity_m_s2']==[0,-9.81]
    s=read(folder/'steps.csv')
    assert np.all(np.diff(s['t'])>0)
    p=np.genfromtxt(folder/'probes.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    def series(name,z):
        a=p[(p['quantity']==name)&(p['position']==z)]
        np.testing.assert_allclose(s['t'],a['t'],atol=1.e-12,rtol=0)
        return a['value'],a['wet'].astype(bool)
    # Furthest accepted center below 2h plus a nominal half spacing.
    front=np.clip(s['front_m']+.5*cfg['dp_m']-.6,0,1.01)
    return s['t'],front,[series('surface_m',z) for z in GAUGES],[series('wall_Pa',z) for z in PROBES]


def rms(x):
    return np.sqrt(np.mean(x*x))


def pressure_bins(t,y,valid,edges):
    # True time integral of the piecewise-linear trace, with both endpoints supported.
    dt=np.diff(t)
    ok=valid[1:]&valid[:-1]
    area=np.r_[0.,np.cumsum((y[1:]+y[:-1])*.5*dt*ok)]
    coverage=np.r_[0.,np.cumsum(dt*ok)]
    i=np.clip(np.searchsorted(t,edges,side='right')-1,0,len(t)-2)
    h=np.clip(edges-t[i],0.,dt[i])
    integral=area[i]+ok[i]*h*(y[i]+.5*h*(y[i+1]-y[i])/dt[i])
    span=np.diff(coverage[i]+ok[i]*h)
    use=span>=.95*np.diff(edges)
    return np.divide(np.diff(integral),span,out=np.full(len(use),np.nan),where=use)


def compare(folder):
    t,x,height,pressure=signal(folder)
    ref=read(REF/'kinematics.csv')
    typical=read(REF/'typical.csv')
    peaks=read(REF/'peaks.csv')
    out=audit(folder)
    if t[-1]>=.4:
        q=ref['t_s']<=.4
        err=1000*(np.interp(ref['t_s'][q],np.r_[0,t],np.r_[0,x])-ref['gate_distance_m'][q])
        out.update(front_rmse_mm=rms(err),front_bias_mm=np.mean(err),front400_mm=1000*np.interp(.4,t,x))
    for j,(v,ok) in enumerate(height,1):
        if ok.any():
            out[f'H{j}_first_s']=t[np.argmax(ok)]
        for stop in [.5,.6,1.5]:
            if t[-1]+1.e-12<stop:continue
            q=ref['t_s']<=stop
            # Unobserved before arrival is dry. Do not fill internal gaps.
            dry=np.cumsum(ok)==0
            values=np.where(ok,v,np.where(dry,0.,np.nan))
            y=np.interp(ref['t_s'][q],np.r_[0,t],np.r_[.3 if j==1 else 0.,values])
            err=1000*(y-ref[f'H{j}_m'][q])
            valid=np.isfinite(err)
            out[f'H{j}_coverage_{stop}']=valid.mean()
            if valid.mean()>=.95:
                out[f'H{j}_rmse_mm_{stop}']=rms(err[valid])
    for j,(v,ok) in enumerate(pressure,1):
        if ok.any():
            out[f'P{j}_first_s']=t[np.argmax(ok)]
        if t[-1]>=.5:
            window=(t>=.35)&(t<=.5)&ok
            if window.any():
                out[f'P{j}_initial_kpa']=np.max(v[window])/1000
                ids=np.flatnonzero(window)
                out[f'P{j}_initial_peak_s']=t[ids[np.argmax(v[window])]]
            edges=np.linspace(.42,.50,17)
            ts=typical['t_s']
            exp=pressure_bins(ts,typical[f'P{j}_Pa'],np.ones(len(ts),bool),edges)
            num=pressure_bins(t,v,ok,edges)
            good=np.isfinite(num)
            out[f'P{j}_initial_bins']=int(good.sum())
            if good.any():
                out[f'P{j}_initial_rmse_kpa']=rms(num[good]-exp[good])/1000
        if t[-1]<.6:continue
        # Same absolute window across runs. P4 peak is often secondary.
        window=(t>=.35)&(t<=.60)&ok
        if not window.any():continue
        pk=np.max(v[window])
        out[f'P{j}_peak_kpa']=pk/1000
        if j!=4:
            out[f'P{j}_peak_bias_pct']=100*(pk/peaks['median_Pa'][j-1]-1)
        edges=np.linspace(.42,.60,37)
        ts=typical['t_s']
        exp=pressure_bins(ts,typical[f'P{j}_Pa'],np.ones(len(ts),bool),edges)
        num=pressure_bins(t,v,ok,edges)
        good=np.isfinite(num)
        out[f'P{j}_bins']=int(good.sum())
        if good.any():out[f'P{j}_rmse_kpa']=rms(num[good]-exp[good])/1000
    return out


def save(rows,path):
    with path.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path)
    parser.add_argument('dynamic',nargs='+',type=Path)
    args=parser.parse_args()
    rows=[compare(d) for d in args.dynamic]
    save(rows,args.csv)
    for v in rows:
        print(v['path'],*[round(float(v.get(k,np.nan)),4) for k in
              ['t','front_rmse_mm','front400_mm','H1_rmse_mm_0.6','H2_rmse_mm_0.6','H3_rmse_mm_0.6',
               'H4_rmse_mm_0.6','P1_peak_kpa','P1_rmse_kpa','P1_bins']])
