"""Show physical time, pressure on accepted predictors and discarded replay separately."""
import argparse
from pathlib import Path
import numpy as np
from compare_fields import plt,style
from dam_reference import REF,read,signal


def load(path):
    return np.genfromtxt(path,names=True,delimiter=',',dtype=None,encoding='utf8',ndmin=1)


def plot(batch,folder):
    style()
    ref=read(REF/'kinematics.csv')
    typical=read(REF/'typical.csv')
    old=batch/'shadow/dynamic'
    t,x,_,_=signal(old)
    cases=[('shadow','原方案','#326192'),('check','复核标签','#bd5528'),
           ('support','补壁面支撑','#8450a8'),('both','两项联合','#008374')]
    fig,axes=plt.subplots(2,2,figsize=(13.3,8.2))
    fig.subplots_adjust(left=.08,right=.969,top=.807,bottom=.094,wspace=.225,hspace=.48)
    fig.text(.055,.925,'右壁冲击   /   前沿、标签与压力时程',fontsize=20,weight='bold')
    fig.text(.055,.867,'A100    ·    6.25 mm    ·    P1 距底 3 mm    ·    实验取 Lobovský 等图 12、17    ·    原始表压，无时间平移',fontsize=11)
    a,b,c,d=axes.ravel()
    a.plot(ref['t_s'],ref['gate_distance_m'],color='#1f323a',label='实验',lw=2)
    a.plot(t,x,label='原方案',color=cases[0][2],lw=1.6)
    a.set(xlim=(0,.45),ylabel='距闸门距离 (m)',xlabel='时间 (s)')
    a.set_title('前沿先滞后，约 0.15 s 后领先',loc='left')
    a.legend(frameon=False,fontsize=10)
    b.plot(typical['t_s'],typical['P1_Pa']/1000,color='#1f323a',lw=1.8,label='典型实验',zorder=3)
    for tag,label,col in cases:
        r=load(folder/(tag+'_steps.csv'))
        if tag in ('shadow','both'):
            if tag=='both':
                missing=(r['probe_valid']==0)&(r['t']>=.45)&(r['t']<=.60)
                b.fill_between(r['t'],0,1,where=missing,color='#ced4dc',alpha=.65,transform=b.get_xaxis_transform(),label='联合缺测')
            b.plot(r['t'],r['P1']/1000,color=col,lw=.95,label=label)
    b.set(xlim=(.4,.6),ylabel='P1 (kPa)',xlabel='时间 (s)')
    b.set_title('首次受压与最大尖峰分开比较',loc='left')
    b.legend(frameon=False,fontsize=9)
    r=load(folder/'shadow_steps.csv')
    z=read(folder/'replay.csv')
    z=z[z['probe']==1]
    c.plot(r['t'],r['P1']/1000,color=cases[0][2],label='原压力')
    c.scatter(z['t'],z['base']/1000,c=cases[1][2],s=14,label='封闭空隙 / 原压力',zorder=4)
    c.scatter(z['t'],z['alternate']/1000,c=cases[3][2],s=15,marker='x',label='同一步重解',zorder=4)
    c.set(xlim=(.466,.477),xlabel='时间 (s)',ylabel='P1 (kPa)')
    c.set_title('局部放大，叉号未参与后续推进',loc='left')
    c.legend(frameon=False,ncol=3,fontsize=8,loc='upper left')
    c.set_ylim(-6,38)
    for tag,label,col in cases:
        r=load(folder/(tag+'_steps.csv'))
        use=(r['t']>=.45)&(r['t']<=.60)&(r['probe_valid']>0)
        data=np.flatnonzero(use)
        # Distribution of raw readings. Independent runs have unequal adaptively sampled counts.
        vals=r['P1'][data]/1000
        w=r['dt'][data]
        order=np.argsort(vals)
        d.plot(vals[order],np.cumsum(w[order])/w.sum(),lw=1.6,color=col,label=label)
    d.set(xlim=(-5,16),xlabel='P1 (kPa)',ylabel='有效时间累计占比')
    d.set_title('0.45–0.60 s 压力分布，横轴截至 16 kPa',loc='left')
    d.legend(frameon=False,fontsize=9,loc='lower right')
    for a in axes.ravel():
        a.grid(axis='y',alpha=.22)
    fig.savefig(folder/'impact.png',dpi=165)
    plt.close(fig)

    # The three panels document exact events from the 6.25 mm GPU run.
    logged=load(folder/'shadow_steps.csv')
    points=read(old/'corner.csv')
    if not np.any((points['step']==1365)&(points['id']==285)&(points['enclosed']==1)):
        return
    fig,axes=plt.subplots(1,3,figsize=(12.6,4.65))
    fig.subplots_adjust(left=.064,right=.971,top=.74,bottom=.19,wspace=.22)
    fig.text(.047,.913,'角区压力跳变    /    同一测点的三帧',weight='bold',fontsize=18)
    fig.text(.047,.836,'实线为固壁，蓝色为内点，红色为空隙复核命中的零压点。标注为粒子 ID，坐标以粒距 h 为单位。',fontsize=10)
    for ax,k in zip(axes,[1365,1458,1459]):
        a=points[points['step']==k]
        v=a[(a['dx_h']<4.4)&(a['y_h']<4.4)]
        pr=logged['P1'][logged['step']==k][0]
        ax.vlines(0,0,4.4,color='#213447',lw=2)
        ax.hlines(0,0,4.4,color='#213447',lw=2)
        if np.any(v['fs']>v['enclosed']):
            raise ValueError('unexpected open label in the selected reference panel')
        ax.scatter(v['dx_h'],v['y_h'],s=44,c=np.where(v['enclosed'],'#e85321',np.where(v['fs'],'#24836f','#286292')))
        for i in v:
            if i['dx_h']<3 and i['y_h']<2.4:
                ax.annotate(str(int(i['id'])),(i['dx_h'],i['y_h']),xytext=(-3,6),textcoords='offset points',fontsize=9)
        ax.scatter(0,.003/.00625,marker='s',s=35,c='#8a429b',zorder=3)
        ax.set(xlim=(4.45,-.25),ylim=(-.15,4.45),aspect='equal',xlabel='距右壁距离 / h')
        ax.set_title(f"第 {k} 步    P1 = {pr/1000:.2f} kPa",loc='left',fontsize=11)
    axes[0].set_ylabel('距底壁高度 / h')
    fig.savefig(folder/'corner.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch',type=Path)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    plot(args.batch,args.folder)
