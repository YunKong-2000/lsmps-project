"""Compare net pressure source formulae on the same fixed trajectory."""
import argparse
import numpy as np
from pathlib import Path
from wallop_frozen import run,table,save

def summarize(out):
    rows=table(out/'replay.csv')
    data={(int(r['step']),int(r['id']),r['mode']):r for r in rows}
    assert all(int(r['ok']) and float(r['residual'])<=float(r['tolerance']) for r in rows)
    print('Maximum baseline error in Pa',max(float(r['dp_error']) for r in rows if r['mode']=='wet_independent_base'))
    for r in table(out/'coefficients.csv'):
        if float(r['diag'])<=0:continue
        p=float(data[int(r['step']),int(r['id']),r['mode']]['p'])
        assert abs(sum(float(r[k]) for k in ('div_pa','flux_pa','neighbor_pa'))-p)<.05
    summary=[]
    timeline=table(out/'timeline.csv')
    for method in ['wet','support']:
        for form in ['independent','edge','affine']:
            tag=method+'_'+form
            for phase in ['impact','rise']:
                for kind in ['wall','global','probe']:
                    samples=[]
                    for r in timeline:
                        if phase!=r['phase']:continue
                        k=int(r['step']);i=int(r['global_id' if kind=='probe' else kind+'_id'])
                        if i<0 or (kind=='probe' and not np.isfinite(float(r['p1_jump']))):continue
                        field='p1' if kind=='probe' else 'p'
                        def get(s,j=k):return float(data[j,i,tag+'_'+s][field])/1000
                        p=get('base')
                        samples.append([abs(p-get('base',k-1)),abs(p-get('wet')),abs(p-get('zero_q')),
                                        float(data[k,i,tag+'_base']['div_pressure_rms'])])
                    jump,wet,q,div=np.array(samples).T
                    assert np.isfinite(samples).all()
                    summary.append(dict(tag=tag,phase=phase,kind=kind,n=len(jump),mean_jump=jump.mean(),
                           max_jump=max(jump),mean_wet_effect=wet.mean(),max_wet_effect=max(wet),
                           max_Q_effect=max(q),post_rms=np.mean(div*div)**.5))
                    if kind!='global':print(tag,phase,kind,*[round(v,5) for v in
                        (jump.mean(),wet.mean(),max(q),np.mean(div*div)**.5)])
    save(summary,out/'summary.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--exe',type=Path,default=Path('build/mac/pressure_replay'))
    p.add_argument('--jobs',type=int,default=6)
    p.add_argument('--summary-only',action='store_true')
    opts=p.parse_args()
    opts.source=False
    if not opts.summary_only:run(opts,paired=True)
    summarize(opts.out)
