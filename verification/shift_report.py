"""Collect matched runs and draw shift ablations without replacing missing windows."""
from pathlib import Path
import argparse
import csv
import numpy as np
from compare_fields import style,plt
from dam_reference import read,save,signal,REF

NAMES={'base':'原移位','pa':'预测 + 限幅','pas':'再加滑移','pasv':'再加体积项'}
COLORS=['#547692','#007869','#df8630','#ac3b46']


def collect(root,gpu):
    rows=[]
    cohorts=[('arc','ARC\n12.5 mm'),('g30','光源 30°\n12.5 mm'),('half','ARC 半步长\n12.5 mm'),
             ('mid','ARC\n10 mm')]
    if gpu:cohorts.append(('gpu','ARC · A100\n5 mm'))
    for group,label in cohorts:
        path=gpu if group=='gpu' else root/group
        with (path/'metrics.csv').open() as f:
            for row in csv.DictReader(f):
                rows.append(dict(group=group,**row))
    save(rows,root/'summary.csv')
    fig,ax=plt.subplots(1,2,figsize=(13,5.5))
    fig.subplots_adjust(left=.06,right=.98,wspace=.17,top=.72,bottom=.18)
    fig.text(.05,.915,'分步检验粒子移位   /   溃坝',weight='bold',fontsize=17)
    fig.text(.05,.84,'每组使用相同的时间步上限和自由面判据    ·    仅统计覆盖 0.35–0.60 s 的轨迹    ·    × 表示缺少完整窗口',fontsize=10.5)
    x=np.arange(len(cohorts))
    table={(r['group'],r['tag']):r for r in rows}
    for j,(name,title) in enumerate([('minimum_h','最小中心距离 / h，越大越好'),('P1_peak_kpa','测点 P1 原始峰值 (kPa)')]):
        a=ax[j]
        a.grid(axis='y',alpha=.16);a.set_axisbelow(True)
        for k,(tag,desc) in enumerate(NAMES.items()):
            v=np.array([float(table.get((g,tag),{}).get(name) or 'nan') for g,l in cohorts])
            pos=x+.185*(k-1.5)
            a.bar(pos,v,width=.17,color=COLORS[k],label=desc)
            for xx in pos[~np.isfinite(v)]:
                a.text(xx,.04,'×',color=COLORS[k],ha='center',transform=a.get_xaxis_transform())
        a.set_xticks(x,[l for g,l in cohorts],fontsize=10)
        a.set_title(title,loc='left',fontsize=11)
        if j==1:
            a.axhline(9.144,ls='--',color='#242b33',lw=1.3,label='实验峰值中位数')
    fig.legend(*ax[1].get_legend_handles_labels(),ncol=5,loc='center',bbox_to_anchor=(.5,.791),fontsize=10,frameon=False)
    fig.savefig(root/'control.png',dpi=155)
    plt.close(fig)


def timeseries(root,gpu):
    fig,ax=plt.subplots(2,2,figsize=(13,7),sharex=True)
    fig.subplots_adjust(left=.07,right=.97,top=.785,bottom=.1,wspace=.18,hspace=.31)
    fig.text(.055,.916,'A100 逐步记录   /   5 mm，7200 个流体粒子',fontsize=17,weight='bold')
    fig.text(.055,.85,'下排为非飞溅粒子移位后最小间距    ·    虚线为诊断线 0.65h    ·    上排保留压力尖峰，缺测与失败后留空',fontsize=10.5)
    ref=read(REF/'typical.csv')
    for j,indices in enumerate([(0,1),(2,3)]):
        for k in indices:
            tag=list(NAMES)[k]
            folder=gpu/tag/'dynamic'
            t,_,_,probes=signal(folder)
            y,wet=probes[0]
            s=read(folder/'steps.csv')
            win=(t>=.39)&(t<=.6)
            ax[0,j].plot(t[win],np.where(wet,y/1000,np.nan)[win],color=COLORS[k],label=NAMES[tag],lw=1.)
            ax[1,j].plot(t[win],s['min_after_h'][win],color=COLORS[k],label=NAMES[tag],lw=1.)
        ax[0,j].plot(ref['t_s'],ref['P1_Pa']/1000,color='#212c3a',lw=1.5,label='典型实验')
        ax[1,j].axhline(.65,ls='--',color='#212c3a',lw=1)
        ax[1,j].set(xlim=(.39,.60),ylim=(0,1.02),xlabel='时间 (s)')
        for i in [0,1]:
            ax[i,j].legend(frameon=False,loc='upper right',fontsize=9,ncol=3)
            ax[i,j].grid(axis='y',alpha=.18)
    ax[0,0].set_ylabel('P1 (kPa)')
    ax[1,0].set_ylabel('最小间距 / h')
    fig.savefig(root/'gpu.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--gpu',type=Path)
    args=p.parse_args()
    style()
    collect(args.root,args.gpu)
    if args.gpu:timeseries(args.root,args.gpu)
