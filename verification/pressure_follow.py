"""Recompute a full intervening step at each selected event, without forcing any tag."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path
import argparse,subprocess
from pressure_events import load
from pressure_report import table
from dam_reference import save
import csv

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--exe',type=Path,default=Path('build/mac/pressure_follow'))
    parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args()
    events=table(args.out/'events.csv')
    steps=defaultdict(set)
    for e in events:steps[int(e['step'])].add(int(e['id']))
    _,h=load(args.root)
    tasks=[f'{k} {len(v)} '+ ' '.join(map(str,sorted(v)))+'\n' for k,v in sorted(steps.items())]
    def run(j):
        proc=subprocess.run([args.exe,'cases',str(h),args.root/'pressure_steps.bin'],
                       input=''.join(tasks[j::args.jobs]),capture_output=True,text=True,check=True)
        return list(csv.DictReader(proc.stdout.splitlines())),proc.stderr
    with ThreadPoolExecutor(args.jobs) as pool:parts=list(pool.map(run,range(args.jobs)))
    rows=[r for data,_ in parts for r in data]
    save(rows,args.out/'follow.csv')
    (args.out/'follow.log').write_text(''.join(s for _,s in parts))
    base=[r for r in rows if r['mode']=='base']
    print(len(base),'of',sum(map(len,steps.values())),'baseline records, max pressure error',
          max(float(r['p_error']) for r in base),'Pa')
if __name__=='__main__':main()
