"""Plot direct observations. Keep failed runs at their measured end time."""
import argparse
import csv
from pathlib import Path
import numpy as np
from compare_fields import style,plt
from dam_reference import read,signal,REF
from cloud_quality import data

BLUE='#22618a'
RED='#c94f24'
TEAL='#008673'
DARK='#18344b'


def plot_pair(root):
    tag=root/'dense'/'g30'
    a=read(tag/'trajectory.csv')
    sample=a[(a['step']>=902)&(a['step']<=925)]
    assert len(sample)==24 and np.all(sample['i']==190) and np.all(sample['j']==287)
    fig,ax=plt.subplots(1,3,figsize=(13,4.85),gridspec_kw={'width_ratios':[1.2,1.65,1.65]})
    fig.subplots_adjust(top=.74,bottom=.19,wspace=.34,left=.056,right=.98)
    fig.text(.046,.902,'高速上冲阶段的近距粒子   /   ID 190 与 287',fontsize=17,weight='bold')
    fig.text(.046,.828,'粒距 12.5 mm    ·    受光角阈值 30°    ·    第 902–925 步    ·    两个粒子连续 24 步均达到移位上限',fontsize=11)
    x,v=data(tag/'dynamic/fields/step_00000925.vtp')
    xy=np.c_[v['pre_shift_x'],v['pre_shift_y']]/.0125
    pair=np.isin(v['id'],[190,287])
    region=(xy[:,0]>1.61/.0125-6)&(abs(xy[:,1]-5)<3.5)
    ax[0].scatter(xy[region,0],xy[region,1],c=BLUE,s=55)
    ax[0].scatter(xy[pair,0],xy[pair,1],facecolors='none',edgecolors=RED,s=145,lw=2)
    ax[0].axvline(1.61/.0125,color=DARK,lw=2)
    ax[0].set(aspect='equal',xlim=(122.8,129.1),ylim=(1.6,8.1),xlabel='x / h',ylabel='y / h')
    ax[0].set_title('第 925 步移位前',loc='left',fontsize=11)
    sl=a[(a['step']>=899)&(a['step']<=937)]
    ax[1].plot(sl['step'],sl['after'],c=BLUE,marker='.',lw=1.6,label='移位后')
    ax[1].plot(sl['step'],sl['before'],c=RED,ls='--',lw=1.3,label='移位前')
    ax[1].set(xlabel='时间步',ylabel='中心距离 / h',ylim=(0,.8))
    ax[1].set_title('两粒子的实际间距',loc='left',fontsize=11)
    ax[2].plot(sample['step'],-sample['advance'],c=RED,label='推进压缩量',marker='.')
    ax[2].plot(sample['step'],sample['shift'],c=TEAL,label='移位恢复量',marker='.')
    ax[2].plot(sample['step'],2*sample['cap'],c=DARK,label='两点合计上限',ls='--')
    ax[2].set(xlabel='时间步',ylabel='每步距离变化量 / h',ylim=(0,.078))
    ax[2].set_title('分解每一步的距离变化',loc='left',fontsize=11)
    for g in ax[1:]:
        g.legend(frameon=False,fontsize=9,loc='upper right')
        g.grid(axis='y',alpha=.2)
    fig.savefig(root/'pair.png',dpi=156)
    plt.close(fig)


def plot_dam(root,batch):
    with (batch/'frozen.csv').open() as f:rows=list(csv.DictReader(f))
    tags=['verified','g30','g40','g55','g60']
    deep=[sum(int(row['deep_22']) for row in rows if row['detector']==tag) for tag in tags]
    fig,ax=plt.subplots(1,2,figsize=(12.5,5.25),gridspec_kw={'width_ratios':[1,2.05]})
    fig.subplots_adjust(left=.075,right=.98,top=.73,bottom=.18,wspace=.22)
    fig.text(.052,.9,'受光角判据与壁面压力   /   A100，7200 个流体粒子',fontsize=17,weight='bold')
    fig.text(.052,.82,'左图使用相同的 ARC 粒子坐标，深部标签仅供诊断    ·    右图为原始有效读数，纵轴在 ±10 kPa 外使用对数刻度',fontsize=10.6)
    bars=ax[0].bar(['ARC','30°','40°','55°','60°'],deep,color=[BLUE,RED,TEAL,'#9575ba','#a68531'],width=.64)
    ax[0].bar_label(bars,padding=4)
    ax[0].set(ylim=(0,max(deep)*1.16),ylabel='疑似内部零压点累计次数',xlabel='判据或受光角阈值')
    ax[0].set_title('固定点云，0.45–0.60 s 共 7 帧',fontsize=11,loc='left')
    ref=read(REF/'typical.csv')
    ax[1].plot(ref['t_s'],ref['P1_Pa']/1000,c=DARK,lw=1.7,label='典型实验',zorder=5)
    for tag,name,color in [('verified','ARC',BLUE),('g30','30°',RED),('g40','40°',TEAL),('g55','55°','#9575ba'),('paper','60°','#a68531')]:
        d=batch/tag/'dynamic'
        if not (d/'steps.csv').exists():continue
        t,_,_,p=signal(d)
        v,wet=p[0]
        if not np.any(wet):continue
        ax[1].plot(t,np.where(wet,v/1000,np.nan),lw=1,c=color,label=name)
    ax[1].set_yscale('symlog',linthresh=10)
    ticks=[-1000,-100,-10,0,10,100,1000,10000]
    ax[1].set_yticks(ticks,labels=[str(i) for i in ticks])
    ax[1].set(xlim=(.395,.60),xlabel='时间 (s)',ylabel='P1 (kPa)')
    ax[1].set_title('距底 3 mm 的测点 P1，仅显示有效读数',fontsize=11,loc='left')
    ax[1].grid(axis='y',alpha=.2)
    ax[1].legend(frameon=False,ncol=3,fontsize=9,loc='upper right')
    fig.savefig(root/'impact.png',dpi=155)
    plt.close(fig)


def plot_fine(root,batch):
    d=batch/'g55'/'dynamic'
    ref=read(REF/'typical.csv')
    t,_,_,p=signal(d)
    fig,axes=plt.subplots(2,2,figsize=(12.8,7.2),sharex=True)
    fig.subplots_adjust(left=.075,right=.973,top=.795,bottom=.12,wspace=.17,hspace=.37)
    fig.text(.05,.92,'3.125 mm 加密溃坝   /   右壁测点原始表压',fontsize=17,weight='bold')
    fig.text(.05,.86,'A100    ·    18432 个流体粒子    ·    55° 受光角阈值    ·    无时间平移，干测点留空    ·    各图纵轴范围不同',fontsize=11)
    for j,ax in enumerate(axes.ravel(),1):
        v,wet=p[j-1]
        ok=wet&(t>=.35)&(t<=.6)
        peak=v[ok].max()/1000
        ax.plot(t,np.where(wet,v/1000,np.nan),lw=.9,color=BLUE,label='模拟')
        ax.plot(ref['t_s'],ref[f'P{j}_Pa']/1000,c=RED,lw=1.4,label='典型实验')
        ax.set_title(f'P{j}    距底 {[3,15,30,80][j-1]} mm    ·    窗口峰值 {peak:.2f} kPa',loc='left',fontsize=11)
        ax.set(xlim=(.39,.60),ylabel='表压 (kPa)')
        if j>=3:ax.set_xlabel('时间 (s)')
        ax.grid(axis='y',alpha=.2)
        if j==1:ax.legend(loc='upper right',frameon=False,fontsize=9)
    fig.savefig(root/'fine.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('batch',type=Path)
    args=parser.parse_args()
    style()
    plot_pair(args.output)
    plot_dam(args.output,args.batch)
    fine=args.batch.parent/'fine'
    if (fine/'g55/dynamic/summary.json').exists():plot_fine(args.output,fine)
