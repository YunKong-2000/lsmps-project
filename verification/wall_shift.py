"""Separate advection from actual PST for the two initial leftmost dam columns.

Requires --trace-ids for those stable IDs, predictor without velocity filtering
or pair damping, and regular VTK snapshots. Does not modify solver inputs.
"""
import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from cloud_quality import data


def read_json(root, name):
    return json.loads((root/name).read_text())


def csv_out(path, rows):
    with path.open('w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def tracked(nx, ny):
    return (np.arange(ny)[:,None]*nx + np.arange(2)).ravel()


def reconstruct(folder):
    cfg = read_json(folder,'config.json')
    opt = read_json(folder,'stabilization.json')
    h, geom = cfg['dp_m'],cfg['geometry']
    if cfg['case']!='dam_break' or opt['filter'] or opt['pair_viscosity']:
        raise ValueError('expected dam break without predictor filter or pair dissipation')
    nx,ny = (round(geom[k]/h) for k in ('column_width_m','water_depth_m'))
    ids = tracked(nx,ny)
    steps = np.genfromtxt(folder/'steps.csv', delimiter=',', names=True,ndmin=1)
    assert np.array_equal(steps['step'],np.arange(1,len(steps)+1))
    with (folder/'trace.csv').open() as fp:
        header = next(csv.reader(fp))
    names = 'step t_trial dt id x y u_star v_star u_project v_project u_final v_final predictor_guard wall_dv surface'.split()
    tab = np.loadtxt(folder/'trace.csv',delimiter=',',skiprows=1,
                     usecols=[header.index(k) for k in names],ndmin=2)
    # Match accepted dt. Attempts with the same step but a different dt can
    # exist in trace.csv, including failed trials at the end.
    tab = tab[(tab[:,0]<=len(steps)) & np.isin(tab[:,3],ids)]
    tab = tab[tab[:,2]==steps['dt'][tab[:,0].astype(int)-1]]
    tab = tab[np.lexsort((tab[:,3],tab[:,0]))].reshape(len(steps),len(ids),len(names))
    assert np.all(tab[:,:,3]==ids) and np.all(tab[:,:,0]==steps['step'][:,None])
    assert np.allclose(tab[:,:,1],steps['t'][:,None],atol=1.e-12,rtol=0)
    if tab[:,:,12].any():
        raise ValueError('clipped predictor: previous positions cannot be inferred')
    dt = steps['dt'][:,None,None]
    old = tab[:,:,4:6]-dt*tab[:,:,6:8]
    # u_project already incorporates any physical wall contact. The dam
    # uses corrected velocity to advance, before shifting and remapping.
    adv = tab[:,:,8:10]*dt
    last = folder/('final.vtp' if (folder/'summary.json').exists() else 'last_accepted.vtp')
    x,fields = data(last)
    assert np.array_equal(fields['id'][ids],ids)
    new = np.concatenate((old[1:],x[ids][None,:,:]))
    shift = new-old-adv
    assert (np.linalg.norm(shift,axis=2).max(axis=1)<=steps['shift_max_m']+1.e-12*h).all()
    if cfg['shift']['mode']=='off':
        assert np.max(abs(shift))/h<1.e-11
    # Validate position recovery and time indexing at every saved frame.
    frames=[]
    for item in ET.parse(folder/'particles.pvd').findall('Collection/DataSet'):
        t=float(item.get('timestep'))
        x,f=data(folder/item.get('file'))
        assert np.array_equal(f['id'],np.arange(nx*ny))
        k=0 if t==0 else int(np.argmin(abs(steps['t']-t)))+1
        assert k==0 or abs(steps['t'][k-1]-t)<1.e-12
        np.testing.assert_allclose(old[0] if not k else new[k-1],x[ids],rtol=0,atol=h*1.e-11)
        frames.append((k,t,x/h))
    return cfg,steps,frames,old/h,adv/h,shift/h,tab[:,:,10:12]-tab[:,:,8:10],tab[:,:,14]


def geometry(x, nx):
    wall=x[::nx]
    other=x[np.arange(len(x))%nx!=0]
    dist,js=cKDTree(other).query(wall)
    dy=np.diff(wall[:,1])
    dx=other[js,0]-wall[:,0]
    return dict(wall_x=np.median(wall[:,0]),dy=np.median(dy),dy_min=dy.min(),
                dy_max=dy.max(),dy_mean=dy.mean(),dy_std=np.std(dy),
                dx=np.median(dx),dx_max=dx.max(),other_dist=np.median(dist),
                xpair_mean=np.mean(x[1::nx,0]-wall[:,0]),span=np.ptp(wall[:,1]))


def audit(folder,out,time=.625):
    cfg,s,frames,old,adv,shift,remap,fs=reconstruct(folder)
    nx=round(cfg['geometry']['column_width_m']/cfg['dp_m'])
    # Use x/y components in spacings h. A sum of norms is travelled
    # distance, not the net displacement. Keep the signed budgets separate.
    out.mkdir(parents=True,exist_ok=True)
    pre=old[:,::2]+adv[:,::2]
    before_std=np.std(np.diff(pre[:,:,1],axis=1),axis=1)
    after_std=np.std(np.diff(pre[:,:,1]+shift[:,::2,1],axis=1),axis=1)
    records=[]
    for k,t,x in frames:
        row=dict(step=k,time=t,**geometry(x,nx))
        row.update(std_improved_steps=np.count_nonzero(after_std[:k]<before_std[:k]-1.e-10),
                   max_x_before=pre[:k,:,0].max(initial=0),
                   peak_abs_pst_x=np.abs(shift[:k,::2,0]).max(initial=0),
                   peak_abs_pst_y=np.abs(shift[:k,::2,1]).max(initial=0),
                   peak_abs_pst_end_y=np.abs(shift[:k,[0,-2],1]).max(initial=0))
        for col in range(2):
            pst=shift[:k,col::2]
            movement=adv[:k,col::2]
            before=old[:k,col::2]+movement
            path=np.sqrt(np.sum(pst*pst,axis=2))
            prefix='c%d_'%(col+1)
            fields=dict(active=(path>1.e-10).sum(),total=path.size,
                        in_wall_band=((before[:,:,0]<1)&(before[:,:,1]<=cfg['geometry']['height_m']/cfg['dp_m'])).sum(),path_mean=path.sum(axis=0).mean(),
                        dx_phys=movement[:,:,0].sum(axis=0).mean(),
                        dx_pst=pst[:,:,0].sum(axis=0).mean(),
                        dx_abs=np.abs(pst[:,:,0]).sum(axis=0).mean(),
                        dy_abs=np.abs(pst[:,:,1]).sum(axis=0).mean(),
                        dy_max_net=np.max(np.abs(pst[:,:,1].sum(axis=0))),
                        dy_bottom=pst[:,0,1].sum(),dy_top=pst[:,-1,1].sum(),
                        span_adv=(movement[:,-1,1]-movement[:,0,1]).sum(),
                        span_pst=(pst[:,-1,1]-pst[:,0,1]).sum(),
                        max_remap=np.abs(remap[:k,col::2]).max(initial=0.))
            row.update({prefix+key:val for key,val in fields.items()})
        row.update(pair_pst=row['c2_dx_pst']-row['c1_dx_pst'],
                   pair_adv=row['c2_dx_phys']-row['c1_dx_phys'])
        np.testing.assert_allclose(1+row['pair_adv']+row['pair_pst'],row['xpair_mean'],atol=1.e-9,rtol=0)
        np.testing.assert_allclose(len(x)//nx-1+row['c1_span_adv']+row['c1_span_pst'],
                                   x[nx*(-1),1]-x[0,1],atol=1.e-9,rtol=0)
        records.append(row)
    csv_out(out/'frames.csv',records)
    # Sample only inside the accepted trajectory. Linear interpolation gives
    # both runs the same comparison times despite different adaptive steps.
    common=[]
    for t in np.arange(1,1+int((s['t'][-1]+1.e-12)/.025))*.025:
        k=min(np.searchsorted(s['t'],t),len(s)-1)
        w=(t-(s['t'][k-1] if k else 0.))/s['dt'][k]
        assert -1.e-8<=w<=1+1.e-8
        x=old[k]+w*(adv[k]+shift[k])
        dy=np.diff(x[::2,1])
        common.append(dict(t=t,dy_mean=dy.mean(),dy_std=dy.std(),dy_min=dy.min(),
                           xpair_mean=np.mean(x[1::2,0]-x[::2,0])))
    if common:
        csv_out(out/'intervals.csv',common)
    # Per-ID budgets at the saved frame nearest the requested time.
    target=min(records,key=lambda r:abs(r['time']-time))
    k=target['step']
    per=[]
    for m,idx in enumerate(tracked(nx,len(old[0])//2)):
        delta=shift[:k,m]
        per.append(dict(id=idx,step=k,time=target['time'],adv_x=adv[:k,m,0].sum(),
                        adv_y=adv[:k,m,1].sum(),pst_x=delta[:,0].sum(),pst_y=delta[:,1].sum(),
                        pst_abs_x=np.abs(delta[:,0]).sum(),pst_abs_y=np.abs(delta[:,1]).sum(),
                        pst_active=np.sum(np.linalg.norm(delta,axis=1)>1.e-10),
                        pressure_surface_steps=fs[:k,m].sum()))
    csv_out(out/'particles.csv',per)
    print(folder, 'frame',k,*(f'{key}={target[key]:.6g}' for key in
          ('time','dy','dy_std','dx','pair_adv','pair_pst','c1_span_adv','c1_span_pst')))
    return records,frames


def compare(runs,output,time,nx):
    from compare_fields import plt,style
    style()
    fig=plt.figure(figsize=(12,7.6))
    gs=fig.add_gridspec(2,3,left=.065,right=.968,top=.80,bottom=.185,
                        width_ratios=[1.05,1.25,1.25],hspace=.52,wspace=.33)
    cloud=fig.add_subplot(gs[:,0])
    panels=[fig.add_subplot(gs[i,j]) for i in range(2) for j in [1,2]]
    records,frames=runs['regular']
    k,t,x=min(frames,key=lambda item:abs(item[1]-time))
    row=next(r for r in records if r['step']==k)
    fig.text(.05,.914,'溃坝左壁第一列   /   移位效果核查',fontsize=20,weight='bold')
    fig.text(.05,.854,f'左图为开启移位的第 {k} 步，t = {t:.6f} s。右图按实际保存时间比较，曲线终点为各组最后保存帧。',fontsize=11)
    first='#cb451c'
    # IDs are row-major in the initial dam column.
    for n,name,color in [(0,'初始第一列',first),(1,'初始第二列','#157c71'),(2,'其他粒子','#9baec0')]:
        keep=(np.arange(len(x))%nx)
        keep=(keep==n if n<2 else keep>=2)&(x[:,0]<11)
        cloud.scatter(*x[keep].T,s=16,label=name,color=color,edgecolors='none')
    cloud.axvline(0,lw=2,color='#213b55')
    cloud.axhline(0,lw=2,color='#213b55')
    cloud.set(xlim=(-.35,10.5),ylim=(-.4,max(30,x[x[:,0]<11,1].max()+1)),
              aspect='equal',xlabel='x / h',ylabel='y / h')
    cloud.set_title('左壁局部，按初始 ID 分组',fontsize=12,pad=14)
    cloud.legend(frameon=False,fontsize=9,ncol=1,loc='upper center',bbox_to_anchor=(.5,-.115))
    for ax,key,title in zip(panels[:3],['dy_mean','dy_std','dx'],
        ['第一列平均竖向间距','第一列竖向间距标准差','最近外列邻点的横向间距中位数']):
        for tag,ls,col,label in [('off','--','#c37412','关闭'),('regular','-','#126694','开启')]:
            vals=runs[tag][0]
            ax.plot([r['time'] for r in vals],[r[key] for r in vals],ls,lw=2,color=col,label=label)
        ax.set_title(title,loc='left',fontsize=11.5,pad=11)
        ax.legend(loc='best',frameon=False,fontsize=9)
    a=panels[3]
    for key,label,color in [('pair_adv','推进贡献','#126694'),('pair_pst','移位贡献',first)]:
        a.plot([r['time'] for r in records],[r[key] for r in records],label=label,color=color,lw=2)
    a.set_title('前两列平均横向间距增量分解',loc='left',fontsize=11.5,pad=11)
    a.axhline(0,color='#88989f',lw=.6)
    a.legend(frameon=False,fontsize=9)
    for a in panels:
        a.set(xlim=(0,records[-1]['time']),xlabel='时间 (s)',ylabel='粒距 h 的倍数')
        a.grid(axis='y',alpha=.24)
    fig.savefig(output/'wall_shift.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch',type=Path,help='contains regular/dynamic and off/dynamic')
    p.add_argument('output',type=Path)
    p.add_argument('--time',type=float,default=.625)
    args=p.parse_args()
    runs={}
    for name in ('regular','off'):
        directory=args.batch/name/'dynamic'
        cfg=read_json(directory,'config.json')
        assert cfg['shift']['mode']==name
        del cfg['shift']['mode']
        if name=='regular':
            ref=cfg
            opt=read_json(directory,'stabilization.json')
        else:
            assert cfg==ref and opt==read_json(directory,'stabilization.json')
        runs[name]=audit(directory,args.output/name,args.time)
    nx=round(ref['geometry']['column_width_m']/ref['dp_m'])
    compare(runs,args.output,args.time,nx)
