"""Drive isolated comparisons on matched consecutive steps, including a third step for lagged data."""
import argparse,csv,subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from pressure_events import load,choose


def batch(root,out,num,exe,jobs,all_steps=False):
    choose(root,out,num)
    a,h=load(root)
    by_step=defaultdict(set)
    with (out/'events.csv').open() as f:
        for r in csv.DictReader(f):
            for step in (int(r['step']),int(r['step'])-1):
                by_step[step].add(int(r['id']))
    if all_steps:
        with (out/'timeline.csv').open() as stream:
            for row in csv.DictReader(stream):
                for field in ('wall_id','global_id'):
                    i=int(row[field])
                    if i<0:continue
                    for step in (int(row['step'])-1,int(row['step'])):by_step[step].add(i)
    tasks=[f'{k} {len(v)} '+ ' '.join(map(str,sorted(v)))+'\n' for k,v in sorted(by_step.items())]
    jobs=min(jobs,len(tasks))
    print(len(tasks),'unique frames',flush=True)
    raw=out/'parts'
    raw.mkdir(exist_ok=True)
    def run(k):
        path=raw/str(k)
        with path.with_suffix('.log').open('w') as log:
            code=subprocess.run([exe,'cases',str(h),root/'pressure_steps.bin',path],
                  input=''.join(tasks[k::jobs]),text=True,stderr=log).returncode
        if code:raise RuntimeError(path.with_suffix('.log').read_text()[-500:])
    with ThreadPoolExecutor(jobs) as pool:list(pool.map(run,range(jobs)))
    for ext,target in (('csv','replay.csv'),('detail','detail.csv'),('log','invalid.log')):
        with (out/target).open('w') as w:
            for k in range(jobs):
                with (raw/f'{k}.{ext}').open() as f:
                    if k and ext!='log':next(f)
                    w.writelines(f)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--num',type=int,default=10)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--exe',type=Path,default=Path('build/mac/pressure_replay'))
    p.add_argument('--all-steps',action='store_true')
    args=p.parse_args()
    batch(args.root,args.out,args.num,args.exe,args.jobs,args.all_steps)
