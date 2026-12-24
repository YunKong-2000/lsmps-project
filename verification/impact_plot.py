"""Plot event and pressure diagnostics on the exact recorded trajectory."""
import argparse
import csv
from pathlib import Path
import numpy as np
from compare_fields import plt, style


def load(folder):
    return np.genfromtxt(folder/'trace.csv',names=True,delimiter=',',ndmin=1)


def history(root,output):
    style()
    fig,axes=plt.subplots(2,2,figsize=(13,8.3))
    fig.subplots_adjust(top=.83,bottom=.085,left=.083,right=.97,hspace=.52,wspace=.24)
    fig.text(.057,.928,'溃坝前缘的局部不稳定性',weight='bold',fontsize=20)
    fig.text(.057,.879,'原方案关闭速度滤波    /    粒距 12.5 mm    /    仅显示前 100 步的首次尝试',fontsize=11)
    tr=load(root)
    tr=tr[(tr['retry']==0)&(tr['step']<=100)]
    colors=['#21679a','#e56436','#623da2']
    for k,idx in enumerate((94,46,143)):
        a=tr[tr['id']==idx]
        for i,key in enumerate(('div_corrected','p_pa')):
            ax=axes[0,i]
            y=np.where(a['surface']==0,a[key],np.nan) if i==0 else a[key]*.001
            ax.plot(a['step'],y,color=colors[k],label=f'ID {idx}',lw=2)
            ax.set_xlim(0,101)
    for ax,title,unit in zip(axes[0],['内点校正后散度（表层时段留空）','压力行切换与负压突变'],['散度 (1/s)','表压 (kPa)']):
        ax.grid(alpha=.2)
        ax.axvline(96,color='#8195a4',lw=.8,ls='--')
        ax.set(title=title,xlabel='步号',ylabel=unit)
        ax.legend(loc='lower left' if ax is axes[0,1] else 'upper left',frameon=False)
    ed=np.genfromtxt(root/'edges.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
    for ax,(step,idx) in zip(axes[1],[(29,94),(99,143)]):
        center=tr[(tr['step']==step)&(tr['id']==idx)][0]
        e=ed[(ed['step']==step)&(ed['id']==idx)&(ed['retry']==0)]
        for s,color,shape,label in [(0,'#21679a','o','内点'),(1,'#e56436','o','表面'),(-1,'#697a85','s','壁点')]:
            pts=e[e['surface']==s]
            ax.scatter(pts['x']*1000,pts['y']*1000,c=color,s=35,marker=shape,label=label,zorder=3)
        for p in e:
            if p['kind']=='fluid' and p['neighbor'] in [46,47,94,95,143,191]:
                ax.annotate(str(p['neighbor']),(1000*p['x'],1000*p['y']),xytext=(4,3),
                            textcoords='offset points',fontsize=8)
        x,y=center['x']*1000,center['y']*1000
        ax.scatter([x],[y],marker='*',s=164,c='#91143e',zorder=5)
        ax.set_aspect('equal')
        ax.axhline(0,color='#516475')
        ax.set_xlim(x-44,x+44)
        ax.set_ylim(-5,59)
        ax.set(title=f'第 {step} 步    /    ID {idx} 的有效邻域',xlabel='x (mm)',ylabel='y (mm)')
        ax.legend(fontsize=9,frameon=False,bbox_to_anchor=(.99,.95),loc='upper left')
    fig.savefig(output,dpi=148)
    plt.close(fig)


def compare(runs,output):
    style()
    fig,axs=plt.subplots(2,2,figsize=(13,8.3))
    fig.subplots_adjust(top=.82,bottom=.1,left=.08,right=.96,hspace=.43,wspace=.22)
    fig.text(.057,.935,'首轮冲击与面积漂移',fontsize=20,weight='bold')
    colors=['#8995a3','#008276','#d45a28']
    for root,color,label in zip(runs,colors,['原滤波 0.25','低滤波 0.05 + 配对耗散','原滤波 0 + 配对耗散']):
        with (root/'probes.csv').open() as stream:
            data=np.array([(float(r['t']),float(r['value']) if r['wet']=='1' else np.nan)
                           for r in csv.DictReader(stream) if r['quantity']=='wall_Pa' and float(r['position'])==.003])
        t,v=data.T
        axs[0,0].plot(t,v/1e3,c=color,label=label,lw=1.25)
        a=np.genfromtxt(root/'steps.csv',delimiter=',',names=True)
        axs[0,1].plot(a['t'],np.cumsum(a['impulse_Ns_m']),c=color,lw=1.6)
        areas=np.genfromtxt(root/'area.csv',delimiter=',',names=True)
        for k,field in enumerate(['center15','offset15']):
            axs[1,k].plot(areas['t'],areas[field]*100,c=color,lw=1.8)
    axs[0,0].set_xlim(.41,.55)
    axs[0,0].axhspan(7.506,13.098,color='#a9cde3',alpha=.24)
    axs[0,0].axhline(9.144,ls='--',lw=1,color='#345977')
    axs[0,0].set(title='底部 3 mm 测点（虚线为实验峰值中位数）',ylabel='压力 (kPa)')
    axs[0,1].set(title='累计壁面修正冲量模',ylabel='冲量 (N·s/m)')
    for ax,title in zip(axs[1],['粒子中心覆盖面积','加半粒距边带的面积估计']):
        ax.set(title=title,ylabel='相对初始值变化 (%)')
        ax.axhline(0,c='#8093a2',ls='--',lw=.7)
    for ax in axs.flat:
        ax.set_xlabel('时间 (s)')
        ax.grid(alpha=.2)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper left',
               bbox_to_anchor=(.05,.92),frameon=False,ncol=3)
    fig.savefig(output,dpi=148)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('raw',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--compare',type=Path,nargs=3)
    args=parser.parse_args()
    if args.compare:compare(args.compare,args.output)
    else:history(args.raw,args.output)
