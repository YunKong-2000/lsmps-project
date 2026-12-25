"""Compare geometry and unfiltered pressure at a common accepted time."""
import argparse
import csv
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from compare_fields import plt,style
from cloud_quality import data
from dam_reference import REF, read, signal

names={'old':'原方案','weight':'连续权重','gap':'半粒距约束','both':'联合','simple':'联合，去张量'}
colors={'old':'#315888','weight':'#97821b','gap':'#b45424','both':'#007969','simple':'#934895'}


def draw(batch,out):
    with (out/'metrics.csv').open() as f:
        rows=list(csv.DictReader(f))
    style()
    fig=plt.figure(figsize=(13.2,8.8))
    gs=fig.add_gridspec(2,5,left=.062,right=.966,top=.82,bottom=.088,
                        height_ratios=[1.1,1],wspace=.4,hspace=.55)
    low=gs[1,:].subgridspec(1,2,wspace=.24)
    pressure=fig.add_subplot(low[0,0])
    band=fig.add_subplot(low[0,1])
    h=float(rows[0]['h'])
    cutoff=float(rows[0]['cut'])
    fig.text(.058,.934,'全壁面规则对照   /   右壁压力与左壁粒子排布',fontsize=19,weight='bold')
    fig.text(.058,.886,f"粒距 {1000*h:g} mm    ·    左壁局部，坐标以粒距为单位    ·    橙色为初始第一列，蓝色为其余粒子",fontsize=11)
    typical=read(REF/'typical.csv')
    pressure.plot(typical['t_s'],typical['P1_Pa']/1000,color='#232931',lw=1.2,label='典型实验',zorder=3)
    with (out/'wall_frames.csv').open() as stream:
        frames=list(csv.DictReader(stream))
    for i,row in enumerate(rows):
        tag=row['tag']
        root=batch/tag/'dynamic'
        snap=min(ET.parse(root/'particles.pvd').findall('Collection/DataSet'),
                 key=lambda f:abs(float(f.get('timestep'))-cutoff))
        x,f=data(root/snap.get('file'))
        x/=h
        ax=fig.add_subplot(gs[0,i])
        keep=x[:,0]<11
        ax.scatter(*x[keep].T,s=10,c=np.where(f['id'][keep]%round(.6/h)==0,'#d1592b','#477e9a'),edgecolors='none')
        ax.axvline(0,color='#435972',lw=1.4)
        ax.axvline(1,color='#99a5b2',lw=.7,ls=':')
        ax.set(xlim=(-.25,11),ylim=(0,.211/h),aspect='equal',xticks=[0,4,8])
        ax.set_title(f"{names[tag]}\n{float(snap.get('timestep')):.4f} s",fontsize=10.5)
        if i==0:ax.set_ylabel('y / h')
        else:ax.tick_params(labelleft=False)
        color=colors[tag]
        t,_,_,p=signal(root)
        if tag in ('old','both'):
            v,wet=p[0]
            pressure.plot(t,np.where(wet,v/1000,np.nan),color=color,lw=.95,label=names[tag])
        rec=[s for s in frames if s['tag']==tag and float(s['t'])<=cutoff+.001]
        band.plot([float(s['t']) for s in rec],[float(s['band_rms']) for s in rec],
                  color=color,label=names[tag],lw=1.65)
    pressure.set(xlim=(.40,cutoff),xlabel='时间 (s)',ylabel='原始表压 (kPa)')
    pressure.set_title('P1 距底 3 mm，实验取 Lobovský 等图 17',loc='left',fontsize=11)
    band.set(xlim=(0,cutoff),xlabel='时间 (s)',ylabel='归一化间距均方根误差')
    band.set_title('左侧 4h 宽带内的最近邻间距误差',loc='left',fontsize=11)
    for ax in (pressure,band):
        ax.legend(fontsize=9,ncol=2,frameon=False)
        ax.grid(axis='y',alpha=.22)
    fig.savefig(out/'wall.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('batch',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    draw(args.batch,args.output)
