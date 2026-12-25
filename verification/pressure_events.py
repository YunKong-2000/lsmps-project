"""Select separated pressure excursions from accepted P+A steps before any intervention."""
import argparse,csv,json,struct
from pathlib import Path
import numpy as np
from dam_reference import read,signal,save

def load(root):
    path=root/'pressure_steps.bin'
    with path.open('rb') as f:magic,n,nw=struct.unpack('<8sQQ',f.read(24))
    assert magic==b'LSMPSP01'
    fields=[('step','<u8'),('t','<f8'),('dt','<f8')]
    fields+=[(key,'<f8',n) for key in 'xp yp up vp p div dp dr da du dv bu bv x y u v'.split()]
    fields+=[(key,'<i4',n) for key in ['fs','spray','order','guard']]
    fields.append(('q','<f8',nw))
    a=np.memmap(path,dtype=np.dtype(fields),mode='r',offset=24)
    s=read(root/'steps.csv')
    cfg=json.loads((root/'config.json').read_text())
    opt=json.loads((root/'stabilization.json').read_text())
    assert opt['predict_shift'] and opt['adaptive_cap']==.04 and not opt['slide_shift'] and opt['volume_shift']==0
    assert opt['projection']=='compatible' and opt['splash_enabled'] and opt['remap']=='kinetic'
    assert cfg['spatial']['surface_mode']=='verified' and cfg['shift']['mode']=='tensor'
    assert n==s['n_before'][0] and nw==len(read(root/'walls.csv'))
    assert np.all(np.diff(a['step'])==1) and a['step'][-1]==s['step'][-1]
    np.testing.assert_array_equal(a['t'],s['t'][-len(a):])
    np.testing.assert_array_equal(a['dt'],s['dt'][-len(a):])
    np.testing.assert_allclose(a['p'].max(axis=1),s['p_max'][-len(a):])
    np.testing.assert_array_equal(a['fs'].sum(axis=1),s['surface'][-len(a):])
    return a,cfg['dp_m']


def choose(root,out,num):
    a,h=load(root)
    times,_,_,p=signal(root)
    v,ok=[x[-len(a):] for x in p[0]]
    events=[];allsteps=[]
    for phase,lo,hi in [('impact',.41,.45),('rise',.45,.60)]:
        valid=np.where((a['t']>=lo)&(a['t']<hi))[0]
        scores={key:[] for key in ('wall','global','probe')}
        for k in valid:
            assert k>=2
            curr=a[k];prev=a[k-1]
            jump=abs(curr['p']-prev['p'])
            fluid=(curr['spray']==0)&(prev['spray']==0)
            near=fluid&(curr['xp']>=1.61-4*h)
            if phase=='rise':near&=curr['yp']>=.06
            ip=int(np.argmax(np.where(near,jump,-1))) if any(near) else -1
            ig=int(np.argmax(np.where(fluid,jump,-1)))
            region=fluid&(curr['xp']>=1.61-3*h)&(abs(curr['yp']-.003)<.0021+1.5*h)
            iq=int(np.argmax(np.where(region,jump,-1))) if any(region) else ip
            dp1=abs(v[k]-v[k-1]) if ok[k] and ok[k-1] else np.nan
            for kind,val,i in [('wall',jump[ip] if ip>=0 else np.nan,ip),('global',jump[ig],ig),('probe',dp1,iq)]:
                if i>=0 and np.isfinite(val):scores[kind].append((val,k,i))
            allsteps.append(dict(phase=phase,step=int(curr['step']),time=curr['t'],wall_id=ip,wall_jump=jump[ip] if ip>=0 else np.nan,
                                 global_id=ig,global_jump=jump[ig],p1_jump=dp1))
        # Controls cover the same phase on an evenly spaced time grid.
        for key in ('wall','global','probe','control'):
            pool=sorted(scores['wall' if key=='control' else key],reverse=True)
            if not pool:continue
            if key=='control':
                pool=[min(pool,key=lambda e:abs(a[e[1]]['t']-t)) for t in np.linspace(lo,hi,num+2)[1:-1]]
            chosen=[]
            for val,k,i in pool:
                t=a[k]['t']
                if any(abs(t-u)<.001 for u in chosen):continue
                chosen.append(t)
                events.append(dict(phase=phase,kind=key,rank=len(chosen),step=int(a[k]['step']),time=t,id=i,
                    jump_pa=val,x=a[k]['xp'][i],y=a[k]['yp'][i],p_old=a[k-1]['p'][i],p=a[k]['p'][i],
                    fs_old=a[k-1]['fs'][i],fs=a[k]['fs'][i],order=a[k]['order'][i]))
                if len(chosen)>=num:break
    out.mkdir(exist_ok=True,parents=True)
    save(events,out/'events.csv');save(allsteps,out/'timeline.csv')
    for r in events:
        if r['rank']<=2:print(r['phase'],r['kind'],r['step'],r['id'],round(r['jump_pa']/1000,2),round(r['y'],4))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--num',type=int,default=10)
    args=p.parse_args()
    choose(args.root,args.out,args.num)
