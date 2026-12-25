"""Show a tracked finite cluster using accepted frames and first-attempt traces."""
import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from compare_fields import plt, style
from cloud_quality import data
import numpy as np


def draw(root, output, target):
    with (root/'trace.csv').open() as f:
        track=[row for row in csv.DictReader(f) if int(row['id'])==target and int(row['retry'])==0]
    first=next(r for r in track if int(r['splash_size'])>0)
    t=float(first['t_trial'])
    items=ET.parse(root/'particles.pvd').findall('Collection/DataSet')
    times=np.array([float(it.get('timestep')) for it in items])
    j=np.searchsorted(times,t)
    if not 0<j<len(items):
        raise ValueError('need saved particle frames bracketing first detachment')
    geom=json.loads((root/'config.json').read_text())['geometry']
    right,top=1000*geom['width_m'],1000*geom['height_m']
    style()
    fig,axes=plt.subplots(1,2,figsize=(10.5,6))
    fig.subplots_adjust(top=.76,bottom=.19,left=.09,right=.96,wspace=.25)
    fig.text(.065,.91,'右壁顶端的飞溅粒子判定',fontsize=19,weight='bold')
    fig.text(.065,.842,f"第 {first['step']} 步   /   ID {target} 首次归入 {first['splash_size']} 粒子团   /   t = {t:.6f} s",fontsize=11)
    colors=['#185583','#18a096','#d34a18']
    for ax,k in zip(axes,[j-1,j]):
        x,values=data(root/items[k].get('file'))
        idx=np.flatnonzero(values['id']==target)[0]
        xy=x*1000
        group=np.where(values['splash_size']>0,2,values['surface']).astype(int)
        ax.plot([right,right],[0,top],color='#506575',lw=2)
        ax.axhline(top,color='#a1aab0',lw=.8,ls='--')
        for flag,name in enumerate(['内点','自由面','飞溅']):
            use=group==flag
            ax.scatter(*xy[use].T,s=40,color=colors[flag],label=name,zorder=3)
        ax.annotate(f'ID {target}',xy[idx],xytext=(-60,9),textcoords='offset points',
                    arrowprops=dict(arrowstyle='->',color='#152d46'),fontsize=11)
        ax.set(aspect='equal',xlim=(right-109,right+30),ylim=(top-80,top+29),xlabel='x (mm)',ylabel='y (mm)')
        ax.set_title(f'第 {int(Path(items[k].get("file")).stem.split("_")[-1])} 步     {times[k]:.6f} s',loc='left')
        ax.ticklabel_format(useOffset=False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.savefig(output,dpi=160)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dynamic',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--id',type=int,default=190)
    args=parser.parse_args()
    draw(args.dynamic,args.output,args.id)
