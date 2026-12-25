"""Summarize paired operators; report short windows separately from complete impacts."""
import argparse,csv
from pathlib import Path
import numpy as np
from dam_reference import read,save,signal,REF
from compare_fields import style,plt
from corner_diagnosis import stats
from shift_compare import audit

MODES=['independent','edge','affine']
NAMES=['原散度','连线积分','仿射修正']
COLORS=['#325477','#be4a21','#008272']


def table(file):
    with file.open() as stream:return list(csv.DictReader(stream))


def short(row,folder):
    t,_,_,p=signal(folder)
    v,ok=p[0]
    if t[-1]>=.48:
        hit=(t>=.35)&(t<=.48)&ok
        if hit.any():
            row['P1_short_peak_kpa']=np.max(v[hit])/1000
            row['P1_short_min_kpa']=np.min(v[hit])/1000
        q=stats(t,v,ok,start=.42,end=.48)
        row['P1_short_coverage']=q.get('coverage',np.nan)
        row['P1_short_ripple']=q.get('ripple_kpa',np.nan)


def collect(root,gpu):
    rows=[]
    for name in ['coarse','half','mid']+(['gpu'] if gpu else []):
        folder=gpu if name=='gpu' else root/name
        for r in table(folder/'metrics.csv'):
            short(r,folder/r['tag']/'dynamic')
            rows.append(dict(batch=name,**r))
    save(rows,root/'dynamic.csv')
    rows=[]
    for f in sorted((root/'relax').glob('*/*/wet_affine/dynamic')):
        if not ((f/'summary.json').exists() or (f/'failure.json').exists()):continue
        r,_=audit(f)
        if f.parents[2].name!='long':short(r,f)
        rows.append(dict(batch=f.parents[2].name,fraction=f.parents[1].name,**r))
    if rows:save(rows,root/'relax.csv')


def growth(root):
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.25))
    fig.subplots_adjust(top=.73,left=.085,right=.974,wspace=.29,bottom=.16)
    fig.text(.055,.91,'近壁联合离散   /   扰动放大与静水稳定性',weight='bold',fontsize=17)
    fig.text(.055,.826,'同一湿壁支撑    ·    保留原有速度约束校正    ·    左图为固定几何试验，右图为实际静水积分',fontsize=11)
    s=read(root/'growth.csv')
    for j,name in enumerate(MODES):
        m=(s['mode']==j)&(s['repair']==16)
        axes[0].plot(s['step'][m],np.exp(s['log_product'][m]),color=COLORS[j],label=NAMES[j],lw=1.65)
        t=read(root/'long'/('wet_'+name)/'dynamic/steps.csv')
        axes[1].semilogy(t['t'],np.maximum(1.e-13,t['u_max']),color=COLORS[j],label=NAMES[j],lw=1.15)
    from matplotlib.ticker import FuncFormatter
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda x,_: f'{x:.0e}'))
    axes[0].axhline(1,color='#555',ls='--',lw=.9)
    axes[0].set(xlabel='重复投影次数',ylabel='速度扰动累计放大倍数')
    axes[1].set(xlabel='时间 (s)',ylabel='最大流速 (m/s)')
    for a,title in zip(axes,['固定 32 × 32 规则点云','20 秒静水，纵轴为对数尺度']):
        a.set_title(title,loc='left',fontsize=11)
        a.grid(axis='y',alpha=.15)
        a.legend(loc='upper left',frameon=False,fontsize=9)
    fig.savefig(root/'growth.png',dpi=150)
    plt.close(fig)


def curves(root,gpu):
    fig,axes=plt.subplots(2,3,figsize=(14,7.6),sharex=True)
    fig.subplots_adjust(top=.795,left=.072,right=.974,wspace=.24,hspace=.41,bottom=.105)
    fig.text(.055,.924,'单卡 A100   /   壁面测点 P1 原始表压',weight='bold',fontsize=17)
    fig.text(.055,.855,'粒距 5 mm    ·    黑线为典型实验，彩色线为模拟    ·    纵轴范围各异，缺测及停止后的曲线留空',fontsize=11)
    ref=read(REF/'typical.csv')
    for i,wall in enumerate(['wet','support']):
        for j,mode in enumerate(MODES):
            ax=axes[i,j]
            f=gpu/(wall+'_'+mode)/'dynamic'
            t,_,_,p=signal(f);v,ok=p[0]
            show=(t>=.39)&(t<=.60)
            ax.plot(t[show],np.where(ok,v/1000,np.nan)[show],c=COLORS[j],lw=1.)
            ax.plot(ref['t_s'],ref['P1_Pa']/1000,c='#142433',lw=1.35)
            if t[-1]<.6:ax.axvline(t[-1],color='#7a7a7a',ls='--',lw=.85)
            ax.set_title(('湿壁' if not i else '几何')+' · '+NAMES[j]+f'    至 {t[-1]:.3f} s',loc='left',fontsize=10.5)
            ax.grid(axis='y',alpha=.18)
            ax.set_xlim(.39,.6)
            if i==1:ax.set_xlabel('时间 (s)')
            if not j:ax.set_ylabel('表压 (kPa)')
    fig.savefig(root/'pressure.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--gpu',type=Path)
    args=p.parse_args()
    style()
    collect(args.root,args.gpu)
    growth(args.root)
    if args.gpu:curves(args.root,args.gpu)
