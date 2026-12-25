"""Overlay the experimental curves with two simulations without time fitting."""
import argparse
import csv
from pathlib import Path
import numpy as np
from compare_fields import plt, style
from dam_reference import REF,read,signal

INK='#243f50'
BLUE='#2d68ae'
RED='#bc4e22'
GREEN='#008072'


def plot(base,target,output,label):
    style()
    k=read(REF/'kinematics.csv')
    p=read(REF/'typical.csv')
    datasets=[signal(d) for d in (base,target)]
    fig,axes=plt.subplots(3,2,figsize=(13,11.7))
    fig.subplots_adjust(left=.084,right=.97,bottom=.066,top=.855,hspace=.54,wspace=.2)
    fig.text(.058,.94,'干床溃坝   /   实验与 A100 数值结果',fontsize=20,weight='bold')
    fig.text(.058,.903,'H = 300 mm    ·    粒距 6.25 mm    ·    时间从开闸起算    ·    实验曲线由 Lobovský 等图 12、16、17 提取',fontsize=11)
    a,b=axes[0]
    a.plot(k['t_s'],k['gate_distance_m'],color=INK,lw=1.9,label='实验')
    colors=[BLUE,RED]
    names=['原 Taylor',label]
    for (t,x,_,_),color,name in zip(datasets,colors,names):
        a.plot(t,x,lw=1.5,color=color,label=name)
    a.set(xlim=(0,.45),ylabel='距闸门距离 (m)')
    a.legend(fontsize=9,frameon=False)
    a.set_title('贴底流体前沿',loc='left')
    for j,z in enumerate((.30,.865,1.114,1.3625),1):
        b.plot(k['t_s'],1000*k[f'H{j}_m'],color=INK,lw=1.3,ls='--')
        for (t,_,height,_),color in zip(datasets,colors):
            y,wet=height[j-1]
            b.plot(t,np.where(wet,y*1000,np.nan),color=color,lw=1.2)
        b.text(.035 if j==1 else .543,[279,97,66,29][j-1],f'H{j}',fontsize=9)
    b.set(xlim=(0,.60),ylabel='水位 (mm)')
    b.set_title('四处水位，虚线为实验',loc='left')
    for j,(a,z) in enumerate(zip(axes[1:].ravel(),[3,15,30,80]),1):
        a.plot(p['t_s'],p[f'P{j}_Pa']/1000,color=INK,lw=1.8,label='典型实验')
        for (t,_,_,pressure),color in zip(datasets,colors):
            y,wet=pressure[j-1]
            a.plot(t,np.where(wet,y/1000,np.nan),color=color,lw=.82)
        a.set_title(f'P{j}    距底 {z} mm',loc='left')
        a.set(xlim=(.395,.60),ylabel='表压 (kPa)')
        a.axhline(0,lw=.5,color=INK)
    for a in axes.ravel():
        a.grid(axis='y',alpha=.22)
        a.set_xlabel('时间 (s)')
    fig.savefig(output,dpi=160)
    plt.close(fig)


def convergence(parent,output):
    data={}
    for tag in ('primary','half','quarter'):
        for row in csv.DictReader((parent/tag/'metrics.csv').open()):
            data.setdefault(Path(row['path']).name,[]).append(row)
    style()
    fig,axes=plt.subplots(2,2,figsize=(12.4,8.2))
    fig.subplots_adjust(left=.09,right=.97,top=.79,bottom=.1,hspace=.53,wspace=.23)
    fig.text(.055,.923,'步长敏感性   /   12.5 mm 主机参考试验',fontsize=19,weight='bold')
    for ax,key,title,unit in zip(axes.ravel(),['path_h_60','front_rmse_mm','P1_peak_kpa','center_pct'],
            ['每粒子平均累计移位，至 0.60 s','前沿距离 RMSE，0 至 0.40 s','P1 原始峰压，0.35 至 0.60 s','中心面积相对初值，约 0.60 s'],
            ['粒距 h 的倍数','mm','kPa','%']):
        for tag,name,color in [('taylor','原 Taylor',BLUE),('rate','仅按步长缩放',GREEN),
                               ('mechanical','仅机械能修正','#8764a7'),('combo','两项联合',RED)]:
            ax.plot([1000*float(r['dt_max']) for r in data[tag]],[float(r[key]) for r in data[tag]],
                    label=name,color=color,marker='o',ms=4,lw=1.6)
        ax.set(xticks=[.125,.25,.5],xlabel='步长上限 (ms)',ylabel=unit)
        ax.set_title(title,fontsize=11,loc='left')
        ax.grid(axis='y',alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='center',bbox_to_anchor=(.5,.865),ncol=4,frameon=False)
    fig.savefig(output,dpi=155)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('batch',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--candidate',default='combo')
    parser.add_argument('--label',default='机械能修正 + 步长缩放')
    args=parser.parse_args()
    plot(args.batch/'taylor/dynamic',args.batch/args.candidate/'dynamic',
         args.output/'benchmark.png',args.label)
    convergence(args.output,args.output/'sensitivity.png')
