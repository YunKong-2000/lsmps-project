"""Dam-break comparisons. Never substitute a failed run's last samples for a completed impact."""
import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial import Delaunay
from cloud_quality import data

# Lobovsky et al. (2014), table 2. H=300 mm. Sensor 1 at z=3 mm.
# mb -> Pa. Sensor 4's maximum may be on the secondary wave.
PEAK_PA = np.array([91.44,57.49,43.76,30.15])*100


def volume(points,h,radius):
    tri=Delaunay(points/h)
    a,b,c=np.moveaxis(points[tri.simplices],1,0)
    def norm(x):
        return np.linalg.norm(x,axis=1)
    area=abs((a[:,0]-b[:,0])*(a[:,1]-c[:,1])-(a[:,0]-c[:,0])*(a[:,1]-b[:,1]))/2
    use=norm(a-b)*norm(b-c)*norm(c-a)<=4*radius*h*area
    perimeter=0.
    for i in range(3):
        j=tri.neighbors[:,i]
        ids=tri.simplices[use&((j==-1)|~use[j])]
        perimeter+=norm(points[ids[:,(i+1)%3]]-points[ids[:,(i+2)%3]]).sum()
    raw=area[use].sum()
    # Nominal half-cell correction, exact for the initially rectangular center
    # cloud. This is a sensitivity check, not a conserved volume definition.
    return raw,raw+.5*h*perimeter+h*h


def volume_history(root,h):
    records=[]
    for item in ET.parse(root/'particles.pvd').findall('Collection/DataSet'):
        x,values=data(root/item.get('file'))
        records.append((float(item.get('timestep')),*volume(x,h,1.5),*volume(x,h,2.),
                        values['area'].sum()))
    vals=np.array(records)
    assert np.allclose(vals[:,-1],vals[0,-1],rtol=1e-12,atol=0)
    assert np.all(np.diff(vals[:,0])>0)
    drift=vals[:,1:]/vals[0,1:]-1.
    np.savetxt(root/'area.csv',np.c_[vals[:,0],drift],delimiter=',',comments='',
               header='t,center15,offset15,center20,offset20,weight')
    stats={}
    for i,name in enumerate(['center15','offset15','center20','offset20','weight']):
        stats[name+'_end']=drift[-1,i]
        stats[name+'_mae']=np.average((abs(drift[1:,i])+abs(drift[:-1,i]))/2,weights=np.diff(vals[:,0]))
    return stats


def probe_details(root):
    p=np.genfromtxt(root/'probes.csv',names=True,encoding='utf8',dtype=None,delimiter=',')
    stats={}
    for k,z in enumerate((.003,.015,.030,.080)):
        a=p[(p['position']==z)&(p['quantity']=='wall_Pa')]
        window=(a['t']>=.35)&(a['t']<=.60)&(a['wet']==1)
        if not window.any():continue
        vals=a['value'][window]
        times=a['t'][window]
        pk=vals.argmax()
        stats[f'peak{k+1}_Pa']=vals[pk]
        stats[f'peak{k+1}_s']=times[pk]
        if k!=0:continue
        stats['supported_s']=times[0]
        stats['peak1_rel_error']=abs(vals[pk]/PEAK_PA[0]-1)
        # A fixed 88 ms comparison window based on median experimental rise
        # plus decay times. Integrate only intervals with two supported endpoints.
        t0=times[0]
        stop=t0+.088
        x=a['t']
        v=a['value']
        dt=np.maximum(0,np.minimum(stop,x[1:])-np.maximum(t0,x[:-1]))
        dt*=a['wet'][1:]*a['wet'][:-1]
        end=v[:-1]+np.diff(v)*dt/np.diff(x)
        stats['J88_Pa_s']=np.sum(.5*(v[:-1]+end)*dt)
        stats['coverage88']=dt.sum()/.088
    return stats


def audit(root):
    root=Path(root)
    cfg=json.loads((root/'config.json').read_text())
    assert cfg['case']=='dam_break'
    a=np.genfromtxt(root/'steps.csv',names=True,delimiter=',',ndmin=1)
    out=dict(path=str(root),dp=cfg['dp_m'],dt_max=cfg['dt_max_s'],time=a['t'][-1],steps=int(a['step'][-1]))
    if not (root/'summary.json').exists():
        out.update(status='failed',reason=json.loads((root/'failure.json').read_text())['message'])
        return out
    summary=json.loads((root/'summary.json').read_text())
    if not np.isclose(summary['time_s'],cfg['end_s']):
        out.update(status='incomplete')
        return out
    assert np.isfinite(a.view(float)).all() and np.all(a['true_residual']<=a['tolerance'])
    out['status']='completed'
    out.update({k:summary.get(k,0) for k in ['filter','pair_viscosity','volume_gain','max_speed',
          'contacts','total_contact_impulse','pair_energy_loss','graph_rows','ballistic','rejected']})
    out['kinetic_end']=a['kinetic_J_m'][-1]
    out['mean_div_after']=np.average(a['div_after_rms'],weights=a['dt'])
    out.update(probe_details(root))
    out.update(volume_history(root,cfg['dp_m']))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('directories',type=Path,nargs='+')
    args=parser.parse_args()
    rows=[audit(root) for root in args.directories]
    with args.output.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r['path'],r['status'],*(round(r.get(k,float('nan')),5) for k in
             ('time','peak1_Pa','J88_Pa_s','coverage88','center15_end','center15_mae','offset15_end','offset15_mae')))
