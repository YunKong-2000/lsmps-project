"""Split separation into physical advance (including wall contact) and realized shift."""
import argparse
from pathlib import Path
import numpy as np
import json
from scipy.spatial import cKDTree
from light_study import frames
from dam_reference import read,save
from cloud_quality import data


def audit(folder,reference,pair):
    assert (folder/'probes.csv').read_bytes()==(reference/'probes.csv').read_bytes()
    cfg=json.loads((folder/'config.json').read_text())
    h=cfg['dp_m']
    s=read(folder/'steps.csv')
    t=read(reference/'steps.csv')
    for key in s.dtype.names:
        if key!='step_ms':np.testing.assert_array_equal(s[key],t[key])
    items=frames(folder,'particles')
    assert len(items)==len(s)+1
    events=[];tracked=[]
    for k,(time,path) in enumerate(items):
        if time<.34:continue
        x,a=data(path)
        np.testing.assert_array_equal(a['id'],np.arange(len(x)))
        x=x/h
        if time>=.35-1.e-10:
            pre=np.c_[a['pre_shift_x'],a['pre_shift_y']]/h
            move=np.linalg.norm(x-pre,axis=1)
            u=np.c_[a['pre_shift_u'],a['pre_shift_v']]
            cap=cfg['shift']['limit_over_dp']*min(1.,s['dt'][k-1]/.0005)
            assert move.max()<=cap+1.e-10
            sel=(a['splash_size']==0)
            i,j=cKDTree(pre).query_pairs(.68,output_type='ndarray').T
            use=sel[i]&sel[j]
            i,j=i[use],j[use]
            i=np.r_[i,pair[0]];j=np.r_[j,pair[1]]
            prev=np.linalg.norm(old[j]-old[i],axis=1)
            adv=np.linalg.norm(pre[j]-pre[i],axis=1)
            post=np.linalg.norm(x[j]-x[i],axis=1)
            for p,(l,r) in enumerate(zip(i,j)):
                row=dict(step=k,t=time,dt=s['dt'][k-1],cap=cap,i=l,j=r,previous=prev[p],before=adv[p],after=post[p],
                         u_i=u[l,0],v_i=u[l,1],u_j=u[r,0],v_j=u[r,1],
                         speed_jump=np.linalg.norm(u[l]-u[r]),
                         advance=adv[p]-prev[p],shift=post[p]-adv[p],move_i=move[l],move_j=move[r],
                         surface_i=int(a['surface'][l]),surface_j=int(a['surface'][r]),
                         splash=int(not (sel[l] and sel[r])),x=pre[l,0]*h,y=pre[l,1]*h)
                if p==len(i)-1:tracked.append(row)
                elif min(adv[p],post[p])<.65:events.append(row)
        old=x
    for name,table in [('trajectory',tracked),('events',events)]:
        if table:save(table,folder.parent/(name+'.csv'))
    if not events:
        print(folder,'no close pairs')
        return
    e=[r for r in events if r['before']<.65]
    t=min(e,key=lambda r:r['before'])
    print(folder,len(e),sum(r['shift']>1.e-10 for r in e),sum(r['shift']< -1.e-10 for r in e),
          sum(max(r['move_i'],r['move_j'])<1.e-10 for r in e),t)
    if (t['i'],t['j'])==tuple(pair) and any(r['step']<=t['step'] and r['before']>=.65 for r in tracked):
        q=[r for r in tracked if r['step']<=t['step'] and r['before']>=.65][-1]
        part=[r for r in tracked if q['step']<r['step']<=t['step']]
        print('before closest',q,'steps',len(part),'advance',sum(r['advance'] for r in part),
              'shift',sum(r['shift'] for r in part))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('--pair',type=int,nargs=2,default=(190,287))
    args=p.parse_args()
    root=args.base
    for tag in ('g30','verified'):
        audit(root/'dense'/tag/'dynamic',root/'coarse'/tag/'dynamic',args.pair)
