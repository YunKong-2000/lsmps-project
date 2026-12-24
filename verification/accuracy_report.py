"""Read a stress batch, compare to analytic references, and plot the errors."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from compare_fields import style, plt
from cloud_quality import data


def steps(folder):
    a = np.genfromtxt(folder/'steps.csv', names=True, delimiter=',', ndmin=1)
    assert np.isfinite(a.view(float)).all() and np.all(np.diff(a['t'])>0)
    assert np.all(a['true_residual']<=a['tolerance']) and np.all(a['gap_m']>=0)
    return a


def channel(folder):
    a = steps(folder)
    cfg=json.loads((folder/'config.json').read_text())
    g=cfg['geometry']
    H,L,U=g['height_m'],g['width_m'],g['inlet_mean_m_s']
    nu=cfg['nu_m2_s']
    decay=g.get('decay_mode_m_s',0.)
    exact_drop=12*cfg['rho_kg_m3']*nu*U*L/H**2
    def exact(y,t):
        s=y/H
        return 6*U*s*(1-s)+decay*np.sin(np.pi*s)*np.exp(-nu*t*(np.pi/H)**2)
    xy,fields=data(folder/'final.vtp')
    reference=exact(xy[:,1],a['t'][-1])
    l2=np.hypot(np.linalg.norm(fields['u']-reference),np.linalg.norm(fields['v']))/np.linalg.norm(reference)
    p=np.genfromtxt(folder/'pressure.csv',names=True,delimiter=',')
    # steps.csv samples the corrected flow before port compaction. final.vtp
    # includes newborn particles. Recompute on matching IDs if none exited.
    common=np.isin(fields['id'],p['id'])
    if common.sum()==len(p):
        before=np.hypot(np.linalg.norm((fields['u']-reference)[common]),
                        np.linalg.norm(fields['v'][common]))/np.linalg.norm(reference[common])
        assert np.isclose(before,a['profile_L2'][-1],atol=1e-12)
    target=g['outlet_pa']+exact_drop*(1-p['x_star']/L)
    perr=np.linalg.norm(p['p_pa']-target)/np.linalg.norm(target-g['outlet_pa'])
    rms=np.sqrt(np.average(a['drop_rel']**2,weights=a['dt']))
    return dict(n0=int(a['n_before'][0]),time=a['t'][-1],h=cfg['dp_m'],
                profile_last=l2,profile_max=a['profile_L2'].max(),pressure_last=perr,
                drop_max=a['drop_rel'].max(),drop_rms=rms,flux_balance=a['slot_error'].max(),
                added=int(a['injected'][-1]),removed=int(a['removed'][-1])),exact,H


def plot(base,out):
    style()
    fig,axes=plt.subplots(2,2,figsize=(13.8,8.8))
    fig.subplots_adjust(top=.855,bottom=.09,left=.084,right=.97,wspace=.25,hspace=.42)
    fig.text(.054,.935,'独立精度检查    /    A100 · FP64',fontsize=20,weight='bold')
    colors=['#176392','#db6525','#00836e']
    mms=np.genfromtxt(base/'mms.csv',names=True,delimiter=',')
    ax=axes[0,0]
    irregular=mms[mms['jitter']>0]
    for col,name,color in zip(['gradient_l2','laplacian_l2','pressure_l2'],['梯度','拉普拉斯','PPE 压力'],colors):
        ax.loglog(irregular['n'],irregular[col],'-o',label=name,c=color)
    ax.set_xticks([16,32,64,128],labels=['16','32','64','128'])
    ax.minorticks_off()
    ax.set(xlabel='每边粒子数',ylabel='相对 L2 误差')
    ax.set_title('扰动点云上的制造解    /    位移上限 0.12 倍粒距',loc='left',fontsize=12)
    ax.legend(frameon=False,fontsize=9)
    ax=axes[0,1]
    a=steps(base/'kick/dynamic')
    ax.semilogy(a['t'],a['u_max'],lw=1,color=colors[0])
    ax.set(xlabel='时间 (s)',ylabel='最大速度 (m/s)')
    ax.set_title('静水    /    顶部中央粒子施加一次速度扰动',loc='left',fontsize=12)
    ax=axes[1,0]
    folder=base/'decay/dynamic'
    info,exact,H=channel(folder)
    print('channel',info)
    seq=ET.parse(folder/'particles.pvd').findall('Collection/DataSet')
    for i,(t,color) in enumerate(zip([.5,2.5,5.5],colors)):
        item=min(seq,key=lambda x:abs(float(x.get('timestep'))-t))
        xy,a=data(folder/item.get('file'))
        time=float(item.get('timestep'))
        h=info['h']
        y=np.linspace(0,H,201)
        mask=np.abs(xy[:,0]-.1)<1.5*h
        ax.plot(y/H,exact(y,time),color=color,label=f'{time:.2f} s',lw=1.5)
        ax.scatter(xy[mask,1]/H,a['u'][mask],facecolor='white',edgecolor=color,s=15,linewidth=.8,zorder=3)
    ax.set(xlabel='相对高度 y/H',ylabel='水平速度 (m/s)')
    ax.set_title('非稳态通道    /    实线为解析解，圆点为中心截面附近的粒子',loc='left',fontsize=11)
    ax.legend(frameon=False,fontsize=9)
    ax=axes[1,1]
    a=steps(folder)
    ax.plot(a['t'],a['drop_rel']*100,lw=.65,c=colors[1])
    ax.axhline(100*info['drop_rms'],linestyle='--',c=colors[0],lw=1.2,
               label=f"时间加权 RMS  {100*info['drop_rms']:.2f}%")
    ax.set(xlabel='时间 (s)',ylabel='压降相对误差 (%)',ylim=(0,None))
    ax.set_title('同一通道    /    瞬时压降仍有尖峰',loc='left',fontsize=12)
    ax.legend(frameon=False,fontsize=10)
    for ax in axes[0]:
        ax.yaxis.set_major_formatter(lambda y,_: f'{y:.0e}')
    for ax in axes.flat:
        ax.grid(True,alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(out,dpi=145)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    plot(args.base,args.output)
