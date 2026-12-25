"""Plots, exact one-point tests, ParaView incident series and follow-up summaries."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET
import subprocess
import numpy as np
from pressure_events import load
from pressure_report import table
from dam_reference import save
from compare_fields import plt,style

INCIDENTS=[(1495,359,7642),(1502,119,7642),(1770,116,7642),(1906,235,7521),(1907,235,7521),(2389,836,7698)]

def follow_summary(out,follow):
    tests=table(follow/'follow.csv')
    keyed={(int(r['step']),int(r['id']),r['mode']):r for r in tests}
    events=table(out/'events.csv')
    assert events==table(follow/'events.csv')
    assert all(float(r['p_error'])<.01 for r in tests if r['mode']=='base')
    rows=[]
    for phase in ('impact','rise'):
        for kind in ('wall','probe','global','control'):
            selected=[(int(r['step']),int(r['id'])) for r in events if r['phase']==phase and r['kind']==kind]
            for mode in ('none','taylor','repair0','repair32'):
                field='p1' if kind=='probe' else 'p'
                diff=[abs(float(keyed[k,i,mode][field])-float(keyed[k,i,'base'][field]))/1000 for k,i in selected]
                valid=np.array(diff)[np.isfinite(diff)]
                rows.append(dict(phase=phase,kind=kind,mode=mode,n=len(valid),
                                 mean_abs_kpa=np.mean(valid),max_abs_kpa=max(valid)))
    save(rows,out/'follow_summary.csv')


def comparison(out):
    s={(r['phase'],r['kind'],r['mode']):100*float(r['abs_reduction'])
       for r in table(out/'summary.csv') if r['sample']=='all'}
    groups=[('impact','wall'),('impact','probe'),('rise','wall'),('rise','probe')]
    names=['撞击期近壁','撞击期 P1','上升期上冲层','上升期 P1']
    tests=[('wet','仅沿用湿壁集合'),('flux','仅沿用壁面法向速度'),
           ('wall','同时沿用两项壁面数据'),('labels','仅沿用自由面标签'),
           ('joint','同时沿用壁面与标签'),('no_remap','撤去移位速度增量'),
           ('defect','追加一次 L 缺陷校正')]
    a=np.array([[s[p,k,m] for p,k in groups] for m,_ in tests])
    fig,ax=plt.subplots(figsize=(10,5.7))
    fig.subplots_adjust(left=.27,right=.96,bottom=.09,top=.735)
    fig.text(.047,.91,'单步条件变化对压力跳变的影响   /   5 mm 溃坝',fontsize=16,weight='bold')
    fig.text(.047,.831,'相对原始轨迹的平均绝对跳变降幅    ·    蓝绿色为减小，红色为增大    ·    各行独立比较，不能相加',fontsize=10.5)
    from matplotlib.colors import LinearSegmentedColormap
    ax.imshow(a,aspect='auto',vmin=-80,vmax=80,cmap=LinearSegmentedColormap.from_list('impact',['#ab362b','#f4f5f3','#007166']))
    for y,x in np.ndindex(a.shape):
        val=a[y,x]
        ax.text(x,y,f'{val:+.2f}%' if abs(val)<1 else f'{val:+.1f}%',ha='center',va='center',
                color='white' if abs(val)>43 else '#162d41',fontsize=11)
    ax.set_xticks(range(len(names)),names)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(tests)),[s for _,s in tests])
    ax.tick_params(length=0,pad=9)
    fig.savefig(out/'effects.png',dpi=150)
    plt.close(fig)


def series(a,out):
    first=int(a[0]['step'])
    fig,axes=plt.subplots(2,2,figsize=(12,7.4))
    fig.subplots_adjust(left=.08,right=.968,top=.78,bottom=.11,hspace=.50,wspace=.23)
    fig.text(.052,.92,'沿粒子 ID 追踪单点变化   /   A100，7200 个流体粒子',fontsize=16,weight='bold')
    fig.text(.052,.85,'实线为粒子表压    ·    橙色圆点为自由面    ·    空心菱形为仅恢复一个壁面点或流体标签后的重算值',fontsize=10.5)
    results={(int(r['step']),r['mode']):float(r['p'])/1000 for r in table(out/'single.csv')}
    for ax,(k,i,mode,note) in zip(axes.ravel(),[(1495,359,'one_wet','右壁点 7642 刚参与'),(1770,116,'one_label','自由面转为内部'),
            (1906,235,'one_wet','底壁点 7521 参与一帧'),(2389,836,'one_wet','上冲层，右壁点 7698 刚参与')]):
        j=k-first
        sl=a[j-7:j+8]
        x=sl['step'].astype(int)
        p=sl['p'][:,i]/1000
        m=sl['fs'][:,i]>0
        ax.plot(x,p,'o-',color='#306990',lw=1.55,ms=3.6)
        ax.scatter(x[m],p[m],c='#dc6b27',s=32,zorder=4)
        ax.axvline(k,ls=':',color='#6f8994')
        ax.scatter(k,results[k,mode],s=83,facecolors='none',edgecolors='#04705f',marker='D',lw=2,zorder=6)
        ax.set_title(f'ID {i}    ·    {note}',loc='left',fontsize=11)
        ax.set(ylabel='表压 (kPa)',xlabel='接受步')
        ax.set_xticks([k-6,k-3,k,k+3,k+6])
        ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'events.png',dpi=150)
    plt.close(fig)


def export(frames,out):
    directory=out/'vtk'
    directory.mkdir(exist_ok=True)
    def array(node,name,values,kind='Float64',n=1):
        item=ET.SubElement(node,'DataArray',type=kind,Name=name,format='ascii',NumberOfComponents=str(n))
        item.text=' '.join(map(str,np.ravel(values)))
    first=int(frames[0]['step'])
    for k,i,_ in INCIDENTS:
        if k==1907:continue
        root=ET.Element('VTKFile',type='Collection',version='0.1',byte_order='LittleEndian')
        coll=ET.SubElement(root,'Collection')
        for j in range(k-first-7,k-first+8):
            f=frames[j];prior=frames[j-1];n=len(f['p']);ids=np.arange(n)
            vtk=ET.Element('VTKFile',type='PolyData',version='0.1',byte_order='LittleEndian')
            piece=ET.SubElement(ET.SubElement(vtk,'PolyData'),'Piece',NumberOfPoints=str(n),NumberOfVerts=str(n),
                                NumberOfLines='0',NumberOfStrips='0',NumberOfPolys='0')
            pd=ET.SubElement(piece,'PointData',Scalars='jump_kPa')
            for key,val in [('id',ids),('focus',ids==i),('surface',f['fs']),('ppe_active',1-f['fs']),('switch',f['fs']-prior['fs']),
                            ('splash',f['spray']),('order',f['order'])]:
                array(pd,key,val.astype(int),'Int32')
            array(pd,'pressure_kPa',f['p']/1000)
            array(pd,'jump_kPa',(f['p']-prior['p'])/1000)
            for key in ['div','dp','dr','da']:
                array(pd,key,np.where(f['fs'],0.,f[key]))
            array(pd,'prior_remap_speed',np.hypot(prior['u']-prior['bu'],prior['v']-prior['bv']))
            array(ET.SubElement(piece,'Points'),'position',np.c_[f['xp'],f['yp'],np.zeros(n)],n=3)
            verts=ET.SubElement(piece,'Verts')
            array(verts,'connectivity',ids,'Int64');array(verts,'offsets',ids+1,'Int64')
            filename=f"step_{f['step']}.vtp"
            ET.ElementTree(vtk).write(directory/filename,encoding='utf-8',xml_declaration=True)
            ET.SubElement(coll,'DataSet',timestep=str(f['t']),group='',part='0',file='vtk/'+filename)
        ET.ElementTree(root).write(out/f'id_{i}.pvd',encoding='utf-8',xml_declaration=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('follow',type=Path)
    p.add_argument('--vtk',action='store_true')
    p.add_argument('--exe',type=Path,default=Path('build/mac/pressure_replay'))
    args=p.parse_args()
    a,h=load(args.root)
    assert h==.005
    tasks=''.join(f'{k} 1 {i} {j}\n' for k,i,j in INCIDENTS)
    subprocess.run([args.exe,'cases',str(h),args.root/'pressure_steps.bin',args.out/'single','single'],
                   input=tasks,text=True,check=True)
    follow_summary(args.out,args.follow)
    style()
    comparison(args.out)
    series(a,args.out)
    if args.vtk:export(a,args.out)
