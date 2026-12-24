"""Plot raw point classifications from two VTK runs, without interpolating frames."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from cloud_quality import data, quality


def style():
    for font in ['/System/Library/Fonts/Hiragino Sans GB.ttc','/System/Library/Fonts/STHeiti Medium.ttc']:
        if Path(font).exists():
            fontManager.addfont(font)
            plt.rcParams['font.family']=[FontProperties(fname=font).get_name(),'DejaVu Sans']
            break
    plt.rcParams.update({'font.size':11,'text.color':'#18344b','axes.labelcolor':'#18344b',
        'axes.spines.top':False, 'axes.spines.right':False,'axes.edgecolor':'#9aabb8',
        'xtick.color':'#486377','ytick.color':'#486377','axes.unicode_minus':False})


def frame(folder, name, time):
    root=folder/name/'dynamic'
    cfg=json.loads((root/'config.json').read_text())
    items=ET.parse(root/'pressure.pvd').findall('Collection/DataSet')
    closest=min(items,key=lambda item:abs(float(item.get('timestep'))-time))
    xy,a=data(root/closest.get('file'))
    t=float(closest.get('timestep'))
    if abs(t-time)>.025:
        raise ValueError(f'no nearby snapshot for {time}')
    return xy, a['surface']>0, t, cfg['dp_m']


def compare(roots, out):
    style()
    fig=plt.figure(figsize=(13.2,9.6),facecolor='white')
    fig.text(.05,.946,'自由面判定与粒子分布',fontsize=20,weight='bold')
    fig.text(.05,.907,'同一粒距与步长上限   /   预测坐标上的原始粒子，无空间插值',fontsize=11)
    for at, color, label in [(.72,'#246088','内部粒子'),(.844,'#dd432f','自由面标签')]:
        fig.text(at,.942,'●',color=color,fontsize=15)
        fig.text(at+.021,.942,label,fontsize=11)
    gs=fig.add_gridspec(3,2,top=.838,bottom=.055,left=.068,right=.97,wspace=.13,hspace=.28,
                        height_ratios=[.72,.68,1.4])
    for col,root in enumerate(roots):
        fig.text(.068+col*.479,.862,['原方案','近距移位 + 扩大半径复核'][col],fontsize=14,weight='bold')
        for row,(name,t) in enumerate([('dam_break',.6),('rotating_square',1.5),('rotating_square',3.)]):
            xy,s,actual,h=frame(root,name,t)
            metrics=quality(xy/h,s,1.61/h if row==0 else None)
            print(root.name,name,round(actual,6),metrics)
            ax=fig.add_subplot(gs[row,col])
            if row==0:
                ax.set(xlim=(-.012,1.622),ylim=(-.015,.405))
                ax.plot([0,0,1.61,1.61],[.42,0,0,.42],lw=1,c='#18344b')
                title=f'溃坝   {actual:.4f} s    ·    近底疑似内点标签 {metrics["bottom_deep_tags"]}'
            elif row==1:
                ax.set(xlim=(-.55,.16),ylim=(.165,.355))
                title='方块鞍部局部   1.5 s'
            else:
                ax.set(xlim=(-1.05,1.05),ylim=(-.68,.68))
                title='方块中心与液臂根部   3.0 s'
            for use,color in [(~s,'#246088'),(s,'#dd432f')]:
                ax.scatter(*xy[use].T,c=color,s=[4,20,5][row],linewidths=0)
            ax.set_aspect('equal')
            ax.set_title(title,fontsize=10.5,pad=7,loc='left',color='#18344b')
            ax.tick_params(labelsize=8)
            if col==0:ax.set_ylabel('y (m)',fontsize=9)
            if row==2:ax.set_xlabel('x (m)',fontsize=9)
    fig.savefig(out,dpi=148)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('before',type=Path)
    p.add_argument('after',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    compare([args.before,args.after],args.output)
