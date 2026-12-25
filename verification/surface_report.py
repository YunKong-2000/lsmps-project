"""Join the parameter screen and held-out static/dynamic measurements; plot raw data."""
import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from compare_fields import plt,style
from cloud_quality import data
from corner_diagnosis import corner_log
from dam_reference import read, save, signal, REF

KEYS={'cone':'cone_half_angle_deg','sector':'cone_half_angle_deg','count':'count_ratio','disk':'disk_run'}


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def static_report(out):
    result=[]
    for folder in sorted(out.glob('static*/*/dynamic')):
        cfg=json.loads((folder/'config.json').read_text())
        s=cfg['spatial']
        mode=s['surface_mode']
        width=round(cfg['geometry']['width_m']/cfg['dp_m'])
        _,v=data(folder/'pressure/step_00000001.vtp')
        missed=np.flatnonzero((v['surface']==1)!=(v['id']>=len(v['id'])-width))
        a=read(folder/'steps.csv')
        result.append(dict(name=folder.parent.name,mode=mode,radius=s.get('scan_radius_over_dp') if mode in KEYS else None,
                       setting=s.get(KEYS.get(mode)),first_errors=len(missed),ids=' '.join(map(str,v['id'][missed].astype(int))),
                       t=a['t'][-1],peak_speed=a['u_max'].max(),completed=(folder/'summary.json').exists()))
    if result:save(result,out/'static.csv')


def peak_trace(gpu,out):
    d=gpu/'disk21'/'dynamic'
    t,_,_,p=signal(d)
    y,ok=p[0]
    i=np.argmax(np.where(ok&(t>=.35)&(t<=.60),y,-np.inf))
    rows=corner_log(d,t,p)
    selected=[dict(r,wet_count=bin(int(r['wet_bits'])).count('1')) for r in rows
              if abs(r['step']-(i+1))<=2]
    assert any(r['step']==i+1 for r in selected)
    save(selected,out/'peak.csv')


def dynamic_report(out):
    rows=[]
    for name in ['coarse','tune','diameters','alt','contacts','selected','holdout','large']:
        file=out/name/'surface_metrics.csv'
        if file.exists():
            rows.extend(dict(batch=name,**r) for r in table(file))
    if rows:save(rows,out/'dynamic.csv')


def heat(out):
    rows=table(out/'scan.csv')
    fig,axes=plt.subplots(1,3,figsize=(13,5.4))
    fig.subplots_adjust(top=.75,bottom=.24,left=.065,right=.98,wspace=.26)
    fig.text(.05,.91,'单尺度空圆   /   参数扫描',fontsize=18,weight='bold')
    fig.text(.05,.831,'相同的邻域准入规则    ·    颜色越深，比例越高    ·    右图是旧轨迹上的诊断量，不能直接当作误判率',fontsize=11)
    disk=[r for r in rows if r['method']=='disk']
    radii=sorted(set(float(r['radius']) for r in disk))
    for a,key,title in zip(axes,['test_fpr','test_fnr','corner_step_fraction'],
                           ['已知内点被误判 (%)','真实表面漏判 (%)','固定点云角区有标签的步数占比 (%)']):
        arr=np.array([float(r[key]) for r in disk]).reshape(len(radii),8).T*100
        pic=a.imshow(arr,aspect='auto',origin='lower',cmap='YlOrRd',vmin=0,vmax=max(arr.max(),.1))
        a.set_xticks(range(len(radii)),[f'{r:g}' for r in radii],rotation=55,fontsize=9)
        a.set_yticks(range(8),range(1,9))
        a.set(xlabel='空圆直径 / h')
        a.set_title(title,loc='left',fontsize=11)
        fig.colorbar(pic,ax=a,orientation='horizontal',fraction=.07,pad=.3)
    axes[0].set_ylabel('连续开放方向数')
    fig.savefig(out/'scan.png',dpi=155)
    plt.close(fig)


def plot(gpu,out):
    fig=plt.figure(figsize=(13,8.6))
    gs=fig.add_gridspec(2,3,top=.798,bottom=.09,left=.072,right=.963,hspace=.5,wspace=.31,height_ratios=[1.12,1])
    sub=gs[1,:].subgridspec(1,2,wspace=.23)
    press=fig.add_subplot(sub[0,0])
    level=fig.add_subplot(sub[0,1])
    fig.text(.054,.926,'自由面标签与冲击压力   /   单卡 A100',fontsize=19,weight='bold')
    fig.text(.054,.865,'7200 个流体粒子    ·    h = 5 mm    ·    上排为右下角，橙色为零压点，紫色方块为测点 P1    ·    保留原始表压',fontsize=11)
    p=read(REF/'typical.csv')
    k=read(REF/'kinematics.csv')
    press.plot(p['t_s'],p['P1_Pa']/1000,c='#182b40',lw=1.6,label='典型实验',zorder=3)
    level.plot(k['t_s'],1000*k['H1_m'],c='#182b40',lw=1.6,label='实验',ls='--',zorder=3)
    for i,(tag,name,col) in enumerate([('verified','原 ARC','#336897'),('disk17','空圆 1.7h','#c05e18'),('disk21','空圆 2.1h','#088377')]):
        d=gpu/tag/'dynamic'
        items=ET.parse(d/'pressure.pvd').findall('Collection/DataSet')
        item=min(items,key=lambda a:abs(float(a.get('timestep'))-.525))
        t0=float(item.get('timestep'));assert abs(t0-.525)<.001
        x,f=data(d/item.get('file'))
        ax=fig.add_subplot(gs[0,i])
        q=(1.61-x[:,0])/.005
        y=x[:,1]/.005
        ids=(q<8)&(y<8)
        ax.scatter(q[ids],y[ids],c=np.where(f['surface'][ids]>0,'#d64f19','#366587'),s=24)
        ax.plot([8,0,0],[0,0,8],color='#2d4158',lw=1.6)
        ax.scatter(0,.6,c='#962d92',marker='s',s=42,zorder=5)
        ax.set(aspect='equal',xlim=(8,-.28),ylim=(-.25,8),xlabel='距右壁距离 / h')
        if i==0:ax.set_ylabel('距底壁高度 / h')
        ax.set_title(f'{name}    {t0:.4f} s',fontsize=11)
        t,_,g,pr=signal(d)
        v,wet=pr[0]
        press.plot(t,np.where(wet,v/1000,np.nan),color=col,label=name,lw=.9)
        v,wet=g[0]
        level.plot(t,np.where(wet,1000*v,np.nan),color=col,label=name,lw=1.2)
    press.set(xlim=(.395,.60),ylabel='P1 (kPa)')
    level.set(xlim=(0,.60),ylabel='H1 (mm)')
    press.set_title('距底 3 mm 壁压',loc='left',fontsize=11)
    level.set_title('上游水位，x = 0.3 m',loc='left',fontsize=11)
    for ax in (press,level):
        ax.legend(ncol=2,fontsize=9,frameon=False)
        ax.set_xlabel('时间 (s)')
        ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'comparison.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--gpu',type=Path)
    args=parser.parse_args()
    style()
    scan=table(args.output/'scan.csv')
    if scan and 'corner_step_fraction' in scan[0]:heat(args.output)
    dynamic_report(args.output)
    static_report(args.output)
    if args.gpu:
        peak_trace(args.gpu,args.output)
        plot(args.gpu,args.output)
