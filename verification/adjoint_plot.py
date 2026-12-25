"""Plot frozen spectra, measured responses, and the static-gravity defect."""
from pathlib import Path
import argparse
import numpy as np
from compare_fields import plt,style
from pressure_report import table
from dam_reference import save,read

BLUE,TEAL,RED,GOLD='#215786','#038570','#c34d27','#a87521'


def plot(root):
    folder=root/'spectra/n32_j0'
    vals=table(folder/'eigenvalues.csv')
    fig,axes=plt.subplots(1,3,figsize=(13.5,5.3),gridspec_kw={'width_ratios':[1,1,1.35]})
    fig.subplots_adjust(top=.74,bottom=.19,wspace=.32,left=.066,right=.978)
    fig.text(.05,.916,'冻结点云的投影谱与扰动演化   /   32 × 32 静水几何',fontsize=16,weight='bold')
    fig.text(.05,.836,'左、中放大单位圆右缘，虚线为单位圆    ·    右图独立运行实际迭代，纵轴为速度范数与初值之比',fontsize=10.5)
    for col,(s,title) in enumerate([('','仅压力步'),('_exact_repair','叠加精确校正')]):
        ax=axes[col]
        y=np.linspace(-.06,.06,241)
        ax.plot(np.sqrt(1-y*y),y,color='#445563',ls='--',lw=1)
        for mode,name,color in [('edge','连线积分',GOLD),('affine','仿射修正',RED),('independent','原散度',BLUE)]:
            z=np.array([complex(float(r['real']),float(r['imag'])) for r in vals if r['operator']==mode+s])
            ax.scatter(z.real,z.imag,color=color,s=14,alpha=.76,label=name)
        ax.set(xlim=(.965,1.024),ylim=(-.035,.035),xlabel='实部',ylabel='虚部' if not col else '')
        ax.set_xticks([.97,.99,1.,1.02])
        ax.set_title(title,loc='left',fontsize=11)
        ax.grid(alpha=.18)
        if col==1:ax.legend(frameon=False,fontsize=8,loc='upper left')
    ax=axes[-1]
    it=table(root/'iterations.csv')
    for tag,name,color,ls in [('independent_0_seed','原压力步',BLUE,'--'),('independent_16_seed','原方法 + 校正',BLUE,'-'),
        ('edge_16_seed','连线积分 + 校正',GOLD,'-'),('affine_16_seed','仿射修正 + 校正',RED,'-'),
        ('adjoint_16_seed','负伴随 + 校正',TEAL,':')]:
        ratio=np.r_[1.,np.exp([float(r['log_product']) for r in it if r['name']==tag])]
        ax.plot(ratio,label=name,c=color,lw=1.7,ls=ls)
    ax.set(xlabel='重复投影次数',ylabel='速度增益',xlim=(0,180),ylim=(0,6))
    ax.legend(frameon=False,fontsize=8,loc='upper left')
    ax.set_title('同一输入，保留原 16 次校正上限',loc='left',fontsize=11)
    ax.grid(alpha=.2)
    fig.savefig(root/'spectrum.png',dpi=155)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12.9,5.1))
    fig.subplots_adjust(top=.745,bottom=.15,wspace=.26,left=.052,right=.975)
    fig.text(.045,.91,'哪些扰动会被放大？',fontsize=16,weight='bold')
    fig.text(.045,.825,'每点显示两分量的合成幅值，各图按自身峰值归一化    ·    上缘为自由面，其余三边为单层固壁',fontsize=10.5)
    measures=[]
    for ax,(name,field,title) in zip(axes,[('independent','worst','原压力步 · 最大单步增益输入'),
            ('independent','lead','原压力步 · 主特征向量'),
            ('edge_exact_repair','lead','连线积分加精确校正 · 主特征向量')]):
        d=np.load(folder/(name+'.npz'))
        x,y=d['xy']; mag=np.linalg.norm(d[field].reshape(2,-1),axis=0)
        z=mag[np.lexsort((x,y))].reshape(32,32)
        ax.imshow(z/z.max(),cmap='magma',vmin=0,vmax=1,origin='lower',interpolation='nearest',extent=(0,1,0,1))
        ax.set_title(title,loc='left',fontsize=10.3)
        ax.set(xlabel='x (m)',ylabel='y (m)',xticks=[0,.5,1],yticks=[0,.5,1])
        top=y>1-2/32; wall=(x<2/32)|(x>1-2/32)|(y<2/32)
        measures.append(dict(name=name,field=field,top_energy=sum(mag[top]**2)/sum(mag**2),
              wall_energy=sum(mag[wall]**2)/sum(mag**2)))
    save(measures,root/'localization.csv')
    fig.savefig(root/'modes.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    style()
    plot(p.parse_args().root)
