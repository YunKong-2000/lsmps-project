"""Matched, same-scale views. Run tensor_study.py on the returned batch first."""
import argparse
import csv
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from compare_fields import plt,style
from cloud_quality import data
from wall_shift import read_json


LABELS={'base':'原方案','wall':'仅单侧','tensor':'仅张量','both':'张量＋单侧',
        'guard':'单侧＋保护','protected':'张量＋单侧＋保护'}


def cloud(ax,positions,ids,nx,walls,title,level,top):
    ax.plot([0,0],[0,top],lw=1.3,color='#465869')
    ax.plot([0,9],[0,0],lw=1.3,color='#465869')
    ax.axvline(1,ls=':',lw=.85,color='#9aa9b6',zorder=0)
    dry=cKDTree(positions).query(walls)[0]>=1.15
    ax.scatter(*walls[dry].T,color='#842e99',marker='X',s=36,zorder=5)
    for j,color,label in [(2,'#95aabc','其余流体'),(1,'#058d82','初始第二列'),(0,'#d64b23','初始第一列')]:
        keep=(np.minimum(ids%nx,2)==j)&(positions[:,0]<9.25)
        ax.scatter(*positions[keep].T,s=11,color=color,label=label,edgecolors='none')
    ax.set(xlim=(-.45,9.25),ylim=(-.4,top),aspect='equal',xticks=[0,4,8])
    ax.set_title(title+'\n'+level,pad=8,fontsize=11)
    ax.tick_params(labelsize=9)


def main(batch,output,frozen):
    style()
    rows=list(csv.DictReader((batch/'frames.csv').open()))
    cfg=read_json(batch/'base/dynamic','config.json')
    h=cfg['dp_m']
    nx=round(.6/h)
    fig=plt.figure(figsize=(13,8.8))
    gs=fig.add_gridspec(2,6,left=.068,right=.965,bottom=.085,top=.796,
                        height_ratios=[1.5,1],hspace=.47,wspace=.33)
    fig.text(.058,.933,'左壁粒子重排    /    六组独立对照',fontsize=20,weight='bold')
    fig.text(.058,.883,f'同一尺度，坐标以粒距 h 为单位    ·    h = {1000*h:g} mm    ·    虚线为 x = h    ·    紫色叉号表示下部壁样本缺少支撑',fontsize=11)
    for i,(tag,label) in enumerate(LABELS.items()):
        root=batch/tag/'dynamic'
        series=ET.parse(root/'particles.pvd').findall('Collection/DataSet')
        snap=min(series,key=lambda f:abs(float(f.get('timestep'))-.60))
        t=float(snap.get('timestep'))
        if abs(t-.60)>cfg['dt_max_s']+1e-8:
            raise ValueError('no common 0.60 s window')
        x,f=data(root/snap.get('file'))
        walls=np.genfromtxt(root/'walls.csv',delimiter=',',names=True)
        left=(walls['nx']==-1)&(walls['y']<.15)
        wall=np.c_[walls['x'][left],walls['y'][left]]/h
        ax=fig.add_subplot(gs[0,i])
        cloud(ax,x/h,f['id'].astype(int),nx,wall,label,f'{t:.4f} s',.194/h)
        if i==0:
            ax.set_ylabel('y / h')
            handles,names=ax.get_legend_handles_labels()
            fig.legend(handles,names,ncol=3,loc='center',bbox_to_anchor=(.49,.367),frameon=False)
        else:ax.tick_params(labelleft=False)
    left=fig.add_subplot(gs[1,:3])
    right=fig.add_subplot(gs[1,3:])
    for (tag,label),col in zip(LABELS.items(),['#264e85','#d97c00','#9d72ad','#008a7b','#87552d','#c43546']):
        r=[v for v in rows if v['tag']==tag]
        time=[float(v['t']) for v in r]
        left.plot(time,[float(v['nn']) for v in r],color=col,ls='--' if tag in ('tensor','guard') else '-',label=label,lw=1.7)
        right.plot(time,[float(v['band_rms']) for v in r],color=col,ls='--' if tag in ('tensor','guard') else '-',lw=1.7)
    left.set_title('贴壁层最近邻距离中位数（x < h）',loc='left',fontsize=12)
    right.set_title('左壁前四层带内的最近邻距离均方根误差',loc='left',fontsize=12)
    left.legend(frameon=False,fontsize=9,ncol=2,loc='lower left')
    for a in (left,right):
        a.set(xlabel='时间 (s)',ylabel='粒距 h 的倍数',xlim=(0,.63))
        a.grid(axis='y',alpha=.2)
    fig.savefig(output,dpi=160)
    plt.close(fig)
    if frozen:
        fig,axes=plt.subplots(1,4,figsize=(9,7))
        fig.subplots_adjust(top=.80,bottom=.12,left=.08,right=.96,wspace=.22)
        fig.text(.055,.935,'同一张点云，单独执行 120 次移位',fontsize=18,weight='bold')
        fig.text(.055,.875,'6.25 mm    ·    关闭流动推进与压力投影    ·    颜色按初始粒子 ID 分组',fontsize=11)
        for i,tag in enumerate(['base','wall','tensor','both']):
            x=np.load(frozen/(tag+'.npy'))
            near=cKDTree(x).query(x[x[:,0]<1],k=2)[0][:,1]
            cloud(axes[i],x,np.arange(len(x)),nx,wall,LABELS[tag],f'中位数 {np.median(near):.3f} h',30)
            if not i:axes[i].set_ylabel('y / h')
            else:axes[i].tick_params(labelleft=False)
        fig.legend(handles,names,ncol=3,loc='lower center',frameon=False)
        fig.savefig(frozen/'frozen.png',dpi=160)
        plt.close(fig)


def candidate(batch,output):
    style()
    rows=list(csv.DictReader((batch/'frames.csv').open()))
    fig=plt.figure(figsize=(12.6,6.5))
    gs=fig.add_gridspec(2,4,left=.06,right=.95,bottom=.145,top=.76,
                        width_ratios=(1,1,1,2.5),wspace=.45,hspace=.65)
    fig.text(.055,.92,'左壁重排与壁面支撑',fontsize=20,weight='bold')
    fig.text(.055,.852,'A100    ·    粒距 6.25 mm    ·    虚线为 x = h，紫色叉号表示下部壁样本缺少支撑    ·    坐标以 h 为单位',fontsize=11)
    keys=['base','protected','gain05']
    labels=['原方案','带保护  0.020','带保护  0.005']
    top=fig.add_subplot(gs[0,3])
    bot=fig.add_subplot(gs[1,3])
    for j,(tag,name,col) in enumerate(zip(keys,labels,['#264e85','#b55325','#157e71'])):
        root=batch/tag/'dynamic'
        assert read_json(root,'config.json')['dp_m']==.00625
        item=min(ET.parse(root/'particles.pvd').findall('Collection/DataSet'),
                 key=lambda e:abs(float(e.get('timestep'))-.625))
        t=float(item.get('timestep'))
        assert abs(t-.625)<.00051
        xy,v=data(root/item.get('file'))
        w=np.genfromtxt(root/'walls.csv',delimiter=',',names=True)
        pts=np.c_[w['x'],w['y']][(w['nx']==-1)&(w['y']<.15)]/.00625
        ax=fig.add_subplot(gs[:,j])
        cloud(ax,xy/.00625,v['id'].astype(int),96,pts,name,f'{t:.4f} s',30)
        if j==0:
            ax.set_ylabel('y / h')
            h,l=ax.get_legend_handles_labels()
            fig.legend(h,l,ncol=3,loc='center',bbox_to_anchor=(.32,.05),frameon=False)
        else:
            ax.tick_params(labelleft=False)
        r=[e for e in rows if e['tag']==tag]
        for panel,metric in [(top,'nn'),(bot,'wall_max')]:
            panel.plot([float(e['t']) for e in r],[float(e[metric]) for e in r],lw=2,c=col,label=name)
    top.legend(frameon=False,fontsize=9,ncol=1,loc='lower left')
    top.set_title('贴壁最近邻距离中位数 / h',loc='left',fontsize=11)
    bot.set_title('壁样本最大最近距离 / h',loc='left',fontsize=11)
    bot.axhline(1.15,color='#8e429d',ls=':',lw=1)
    bot.text(.005,1.17,'1.15 干湿阈值',color='#8e429d',fontsize=9)
    bot.set_ylim(.42,1.28)
    for ax in (top,bot):
        ax.set_xlim(0,.63)
        ax.grid(axis='y',alpha=.22)
        ax.set_xlabel('时间 (s)')
    fig.savefig(output,dpi=165)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--frozen',type=Path)
    parser.add_argument('--candidate',type=Path)
    args=parser.parse_args()
    main(args.batch,args.output,args.frozen)
    if args.candidate:
        candidate(args.batch,args.candidate)
