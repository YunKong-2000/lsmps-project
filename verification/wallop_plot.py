"""Column units and pressure windows match wallop_compare.py."""
from pathlib import Path
import argparse,csv
import numpy as np
from compare_fields import plt,style
from dam_reference import save,signal,read,REF

METHODS=['wet','support','radial','combined']
NAMES=['原方案','几何支撑','降阶备用行','两项联合']
COLORS=['#304966','#9163a0','#008271','#d77930']


def table(path):
    with path.open() as f:return list(csv.DictReader(f))


def source_plot(root):
    fig,axes=plt.subplots(1,2,figsize=(12.6,5.2))
    fig.subplots_adjust(top=.72,wspace=.28,left=.075,bottom=.195,right=.97)
    fig.text(.052,.91,'单层壁面湿干切换   /   压力矩阵和预测散度的独立影响',fontsize=16,weight='bold')
    fig.text(.052,.82,'5 mm 固定粒子轨迹    ·    左图仅改变湿干标志，右图在相同输入上更换算子',fontsize=10.5)
    data=table(root/'source/summary.csv')
    samples=[r for r in data if r['kind']!='global']
    x=np.arange(len(samples))
    a=axes[0]
    for j,(key,label) in enumerate([('L_mean','仅改变压力行'),('D_mean','仅改变预测散度')]):
        b=a.bar(x+.35*(j-.5),[float(r[key]) for r in samples],width=.33,label=label,color=COLORS[j*2])
        a.bar_label(b,fmt='%.3f',fontsize=8,padding=3)
    a.set_xticks(x,['撞击近壁','撞击 P1','上冲液层','上升 P1'])
    a.set(ylabel='平均绝对压力差 (kPa)',ylim=(0,.55))
    a.legend(ncol=2,fontsize=9,loc='upper right',frameon=False)
    a.set_title('逐步恢复上一步湿壁集合',fontsize=11,loc='left')
    a=axes[1]
    rows=table(root/'frozen/replay.csv')
    for tag,name,color in zip(METHODS,NAMES,COLORS):
        p=[float(next(r['p'] for r in rows if r['step']==str(k) and r['id']=='359' and r['mode']==tag+'_base'))/1000 for k in (1494,1495)]
        a.plot([0,1],p,'o-',label=name,color=color,lw=2,ms=5)
    a.set_xticks([0,1],['第 1494 步\n壁点 7642 未参与原方案','第 1495 步\n壁点 7642 参与原方案'])
    a.set(xlim=(-.14,1.14),ylabel='粒子表压 (kPa)',ylim=(-1.3,31))
    a.legend(ncol=2,fontsize=9,loc='upper right',frameon=False)
    a.set_title('同一组坐标与速度下的 ID 359',fontsize=11,loc='left')
    for a in axes:
        a.set_axisbelow(True);a.grid(axis='y',alpha=.2)
    fig.savefig(root/'mechanism.png',dpi=155);plt.close(fig)


def dynamic(root,gpu):
    groups=[('coarse','12.5 mm'),('half','12.5 mm\n半步长'),('mid','10 mm'),('gpu','5 mm\nA100')]
    rows=[]
    for key,name in groups:
        for r in table((gpu if key=='gpu' else root/key)/'metrics.csv'):
            rows.append(dict(group=key,**r))
    save(rows,root/'dynamic.csv')
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.45))
    fig.subplots_adjust(top=.72,wspace=.25,left=.075,bottom=.17,right=.97)
    fig.text(.045,.91,'单层壁面压力离散对照   /   固定 P+A',fontsize=17,weight='bold')
    fig.text(.045,.84,'测点 P1 距底 3 mm    ·    左为 0.35–0.60 s 有效原始峰值，右为 0.45–0.60 s 的 5 ms 分箱内波动    ·    星号表示提前停止',fontsize=10.4)
    x=np.arange(len(groups));data={(r['group'],r['tag']):r for r in rows}
    for a,field,title in zip(axes,['P1_peak_kpa','P1_ripple_kpa'],['P1 原始峰值 (kPa)','P1 波动 RMS (kPa)']):
        for j,(tag,label,col) in enumerate(zip(METHODS,NAMES,COLORS)):
            group=[data[key,tag] for key,_ in groups]
            values=[float(r.get(field) or 'nan') for r in group]
            pos=x+(j-1.5)*.195
            a.bar(pos,values,label=label,color=col,width=.18)
            for k,r in enumerate(group):
                if r['status']!='ok':
                    a.text(pos[k],values[k] if np.isfinite(values[k]) else 0,'*' if np.isfinite(values[k]) else '×',ha='center',fontsize=14)
        a.set_xticks(x,[name for key,name in groups]);a.set_title(title,loc='left',fontsize=11)
        a.set_axisbelow(True);a.grid(axis='y',alpha=.17);a.margins(y=.14)
    axes[0].axhline(9.144,ls='--',lw=1.1,color='#212e3a',label='实验峰值中位数')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='center',ncol=5,bbox_to_anchor=(.5,.789),frameon=False,fontsize=10)
    fig.savefig(root/'comparison.png',dpi=155);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12.8,7.1),sharex=True,sharey=True)
    fig.subplots_adjust(top=.795,wspace=.15,hspace=.33,left=.07,bottom=.115,right=.972)
    fig.text(.045,.92,'撞击与上升期壁面压力   /   A100，7200 个流体粒子',fontsize=17,weight='bold')
    fig.text(.045,.85,'5 mm    ·    真实时间轴    ·    黑线为典型实验，彩色为 P1 原始读数    ·    缺测留空，压力未截断',fontsize=11)
    ref=read(REF/'typical.csv')
    for a,tag,label,col in zip(axes.ravel(),METHODS,NAMES,COLORS):
        t,_,_,p=signal(gpu/tag/'dynamic')
        y,valid=p[0]
        m=(t>=.395)&(t<=.60)
        a.plot(t[m],np.where(valid,y/1000,np.nan)[m],color=col,lw=.95)
        a.plot(ref['t_s'],ref['P1_Pa']/1000,color='#18293b',lw=1.5)
        a.set_title(f'{label}    末时刻 {t[-1]:.4f} s',loc='left',fontsize=11)
        a.set_xlim(.395,.6);a.grid(axis='y',alpha=.18)
    for a in axes[:,0]:a.set_ylabel('P1 (kPa)')
    for a in axes[1]:a.set_xlabel('时间 (s)')
    fig.savefig(root/'pressure.png',dpi=155);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--gpu',type=Path)
    args=p.parse_args()
    style()
    source_plot(args.root)
    if args.gpu:dynamic(args.root,args.gpu)
