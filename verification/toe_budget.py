"""Accepted-step impulse ledger for the initially leading bottom particle."""
import argparse
import json
from pathlib import Path
import numpy as np
from dam_reference import read,save,signal
from corner_diagnosis import crossings


def budget(root):
    cfg=json.loads((root/'config.json').read_text())
    options=json.loads((root/'stabilization.json').read_text())
    assert not any(options[k] for k in ['filter','pair_viscosity','coupled_gradient','ddc','surface_smooth'])
    h=cfg['dp_m']
    tag=round(cfg['geometry']['column_width_m']/h)-1
    s=read(root/'steps.csv')
    rows=read(root/'trace.csv')
    a=rows[(rows['id']==tag)&(rows['step']<=len(s))]
    a=a[a['dt']==s['dt'][a['step'].astype(int)-1]]
    np.testing.assert_array_equal(a['step'],s['step'])
    assert s['t'][-1]>=.4
    result=[]
    for start,end in [(0,.15),(.15,.25),(.25,.35),(.35,.4),(0,.4)]:
        b=a[(s['t']>start)&(s['t']<=end)]
        visc=b['u_star']-b['u0']
        press=b['dt']*b['accel_x']
        correct=b['repair_du']
        contact=b['u_project']-b['u_star']-press-correct
        transfer=b['u_final']-b['u_project']
        np.testing.assert_allclose(contact[b['wall_dv']==0],0,atol=1.e-10)
        np.testing.assert_allclose(sum(visc+press+correct+contact+transfer),b['u_final'][-1]-b['u0'][0],atol=1.e-9)
        result.append(dict(run=root.parent.name,id=tag,start=start,stop=end,last_step_time=b['t_trial'][-1],
                           visc=visc.sum(),pressure=press.sum(),correction=correct.sum(),contact=contact.sum(),
                           transfer=transfer.sum(),initial=b['u0'][0],final=b['u_final'][-1],
                           max_positive_visc=visc.max(),steps=len(b),surface=int(sum(b['surface']))))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('directories',nargs='+',type=Path)
    args=parser.parse_args()
    ledgers=[]
    for root in args.directories:
        ledgers.extend(budget(root))
        t,x,_,_=signal(root)
        print(root,'front at .4 s',np.interp(.4,t,x),'arrival at 1 m',crossings(t,x,[1.]))
    save(ledgers,args.output)
