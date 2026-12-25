"""Compare pressure wall operators on identical P+A predictor clouds and prescribed labels."""
from concurrent.futures import ThreadPoolExecutor
import argparse
from pathlib import Path
import subprocess
from collections import defaultdict
import numpy as np
from pressure_events import load,choose
from pressure_report import table
from dam_reference import save

METHODS=['wet','radial','support','combined']


def run(opts,paired=False):
    root,out=opts.root,opts.out
    a,h=load(root)
    choose(root,out,10)
    by_step=defaultdict(set)
    for row in table(out/'timeline.csv'):
        for key in ('wall_id','global_id'):
            i=int(row[key])
            if i<0:continue
            for k in (int(row['step']),int(row['step'])-1):by_step[k].add(i)
    if h==.005:
        for k,i in [(1495,359),(1502,119),(1770,116),(1906,235),(1907,235),(2389,836)]:
            by_step[k].add(i)
    tasks=[f'{k} {len(v)} '+ ' '.join(map(str,sorted(v)))+'\n' for k,v in sorted(by_step.items())]
    parts=out/'parts'
    parts.mkdir(exist_ok=True)
    def worker(j):
        path=parts/str(j)
        with path.with_suffix('.log').open('w') as log:
            code=subprocess.run([opts.exe,'cases',str(h),root/'pressure_steps.bin',path,'paired' if paired else 'source' if opts.source else 'wallops'],
                                input=''.join(tasks[j::opts.jobs]),text=True,stderr=log).returncode
        if code:raise RuntimeError(path.with_suffix('.log').read_text()[-500:])
    with ThreadPoolExecutor(opts.jobs) as pool:list(pool.map(worker,range(opts.jobs)))
    for ext,file in [('csv','replay.csv'),('rows','coefficients.csv'),('log','invalid.log')]:
        if opts.source and ext=='rows':continue
        with (out/file).open('w') as target:
            for j in range(opts.jobs):
                with (parts/f'{j}.{ext}').open() as f:
                    if j and ext!='log':next(f)
                    target.writelines(f)


def source_summary(out):
    rows=table(out/'replay.csv')
    assert all(int(t['ok']) and float(t['residual'])<=float(t['tolerance']) for t in rows)
    data={(int(t['step']),int(t['id']),t['mode']):t for t in rows}
    summary=[]
    for phase in ('impact','rise'):
        for key in ('global','wall','probe'):
            values=[]
            for t in table(out/'timeline.csv'):
                if phase!=t['phase']:continue
                k=int(t['step']);i=int(t['global_id' if key=='probe' else key+'_id'])
                if i<0 or (key=='probe' and not np.isfinite(float(t['p1_jump']))):continue
                field='p1' if key=='probe' else 'p'
                vals=[float(data[k,i,m][field])/1000 for m in ('base','lag_l','lag_d','wet')]
                values.append(vals)
            base,L,D,both=np.array(values).T
            r=dict(phase=phase,kind=key,steps=len(base))
            for name,delta in [('L',base-L),('D',base-D),('both',base-both),('interaction',base-L-D+both)]:
                r[name+'_mean']=np.mean(abs(delta))
                r[name+'_max']=np.max(abs(delta))
            summary.append(r)
            print(r)
    save(summary,out/'summary.csv')


def summarize(out):
    rows=table(out/'replay.csv')
    data={(int(t['step']),int(t['id']),t['mode']):t for t in rows}
    assert all(float(t['residual'])<=float(t['tolerance']) for t in rows if int(t['ok']))
    print('Failed rows',sum(1-int(t['ok']) for t in rows))
    print('Maximum pressure error of control',max(float(t['dp_error']) for t in rows if t['mode']=='wet_base'))
    for t in table(out/'coefficients.csv'):
        p=float(data[int(t['step']),int(t['id']),t['mode']]['p'])
        if float(t['diag'])>0:
            assert abs(sum(float(t[key]) for key in ('div_pa','flux_pa','neighbor_pa'))-p)<.05
    result=[];per_step=[]
    for phase in ('impact','rise'):
        for key in ['global','wall','probe']:
            records=[]
            for t in table(out/'timeline.csv'):
                if phase!=t['phase']:continue
                k=int(t['step']);i=int(t['global_id' if key=='probe' else key+'_id'])
                if i<0 or (key=='probe' and not np.isfinite(float(t['p1_jump']))):continue
                s='p1' if key=='probe' else 'p'
                r=dict(phase=phase,kind=key,step=k,id=i)
                for m in METHODS:
                    def value(test,step=k):
                        return float(data[step,i,m+'_'+test][s])/1000
                    current=value('base')
                    r[m+'_jump']=abs(current-value('base',k-1))
                    r[m+'_L']=abs(current-value('lag_l'))
                    r[m+'_LD']=abs(current-value('wet'))
                records.append(r)
            per_step.extend(records)
            common=[r for r in records if all(np.isfinite(r[m+'_'+a]) for m in METHODS for a in ('jump','L','LD'))]
            for m in METHODS:
                r=dict(phase=phase,kind=key,method=m,total=len(records),valid=len(common))
                for a in ['jump','L','LD']:
                    values=np.array([s[m+'_'+a] for s in common])
                    r[a+'_mean']=np.mean(values);r[a+'_max']=np.max(values)
                print(phase,key,m,r['valid'],*[round(r[x],5) for x in ['jump_mean','L_mean','LD_mean']])
                result.append(r)
    save(result,out/'summary.csv');save(per_step,out/'increments.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--exe',type=Path,default=Path('build/mac/pressure_replay'))
    p.add_argument('--jobs',type=int,default=5)
    p.add_argument('--source',action='store_true')
    p.add_argument('--summary-only',action='store_true')
    a=p.parse_args()
    if not a.summary_only:run(a)
    if a.source:source_summary(a.out)
    else:summarize(a.out)
