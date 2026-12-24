"""Compare matched trajectories and the fixed-geometry replay separately."""
import argparse
import json
from pathlib import Path
import numpy as np
from compare_fields import plt, style
from impact_metrics import audit


def read(path):
    return np.genfromtxt(path,delimiter=',',names=True,ndmin=1)


def report(base):
    style()
    fig,axes=plt.subplots(2,2,figsize=(13,8.5))
    fig.subplots_adjust(left=.085,right=.965,bottom=.09,top=.83,wspace=.25,hspace=.53)
    fig.text(.06,.93,'溃坝试验   /   压力投影与速度校正',weight='bold',fontsize=20)
    fig.text(.06,.882,'粒距 12.5 mm     步长上限 1 ms     关闭速度滤波、体积反馈和压力过渡     下排仅比较完整运行',fontsize=11)
    a,b,c,d=axes.ravel()
    frozen=read(base/'defect.csv')
    blue,green,orange='#24659c','#008377','#ca4d26'
    for key,color,name in [('rms_after',orange,'原投影'),('repair_div_rms',green,'追加校正')]:
        a.semilogy(range(len(frozen)),frozen[key],marker='o',color=color,label=name)
    a.set_xticks(range(len(frozen)),frozen['step'].astype(int))
    a.set(xlabel='原轨迹步号（非等间隔）',ylabel='内点散度 RMS  (1/s)')
    a.set_title('固定原轨迹的点云，逐帧重算',loc='left')
    raw='raw' if (base/'raw').exists() else 'standard'
    for tag,color,name in [(raw,orange,'原投影'),('pair',blue,'人工耗散'),('compatible',green,'追加校正')]:
        root=base/tag/'dynamic'
        cfg=json.loads((root/'stabilization.json').read_text())
        settings=json.loads((root/'config.json').read_text())
        assert settings['dp_m']==.0125 and settings['dt_max_s']==.001
        assert cfg['filter']==cfg['volume_gain']==cfg['reentry']==0
        assert cfg['pair_viscosity']==(1.1 if tag=='pair' else 0)
        assert cfg['projection']==('compatible' if tag=='compatible' else 'standard')
        s=read(root/'steps.csv')
        assert s['t'][-1]>=.35
        w=np.clip(.35-s['t']+s['dt'],0,s['dt'])
        rms=np.sqrt(np.average(s['div_after_rms']**2,weights=w))
        print(f'{tag}  0–0.35 s  RMS = {rms:.6f} /s')
        selected=s['t']<=.35
        b.semilogy(s['t'][selected],s['div_after_rms'][selected],color=color,label=name,lw=1.25)
        if audit(root)['status']!='completed':
            continue
        p=np.genfromtxt(root/'probes.csv',names=True,encoding='utf8',dtype=None,delimiter=',')
        p=p[(p['quantity']=='wall_Pa')&(p['position']==.003)]
        c.plot(p['t'],np.where(p['wet'],p['value']/1000,np.nan),color=color,label=name,lw=1.2)
        area=read(root/'area.csv')
        d.plot(area['t'],area['center15']*100,color=color,label=name)
    b.set(xlim=(0,.35),xlabel='时间 (s)',ylabel='内点散度 RMS  (1/s)')
    b.set_title('各自推进，比较撞壁前的散度',loc='left')
    c.set(xlim=(.415,.56),xlabel='时间 (s)',ylabel='壁面表压 (kPa)')
    c.set_title('首轮冲击，测点距底 3 mm',loc='left')
    d.set(xlim=(0,1.5),xlabel='时间 (s)',ylabel='相对初值变化 (%)')
    d.set_title('粒子中心围成的面积，外接圆半径上限 1.5ℓ',loc='left')
    for ax in (a,b):
        ax.yaxis.set_major_formatter(lambda x,pos: f'{x:g}')
    for ax in axes.ravel():
        ax.grid(axis='y',alpha=.22)
        ax.legend(frameon=False,fontsize=10)
    fig.savefig(base/'comparison.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    report(parser.parse_args().base)
