"""Replay matched dam-test controls. No remote access. Use a new output directory."""
import argparse
from pathlib import Path
import subprocess
import json
import csv
import sys

from impact_metrics import audit

CONFIGS = {
    'legacy': (.25,0,0,0),
    'raw': (0,0,0,0),
    'pair': (0,1.1,0,0),
    'no_reentry': (0,1.1,.03,0),
    'reduced': (.05,1.5,.07,1),
    'no_filter': (0,1.1,.03,1),
    'no_bulk': (.05,1.5,0,1),
}
TRACE = ['--trace-ids','45,46,47,93,94,95,142,143,191,235',
         '--trace-steps','1,29,60,78,85,95,96,98,99,100,173,322,545,595,820,823,824']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--variant', action='append',choices=CONFIGS)
    parser.add_argument('--dp',type=float,default=.0125)
    parser.add_argument('--dt-max',type=float,default=.001)
    args=parser.parse_args()
    args.base.mkdir(parents=True,exist_ok=True)
    results=[]
    for tag in args.variant or CONFIGS:
        filt,pair,gain,penalty=CONFIGS[tag]
        out=args.base/tag
        if (out/'dynamic').exists():
            raise FileExistsError(out/'dynamic')
        cmd=[str(args.exe.resolve()),'--case','dam_break','--dp',str(args.dp),
             '--dt-max',str(args.dt_max),'--end','1.5','--field-period','.025',
             '--steps','10000','--filter',str(filt),'--pair-viscosity',str(pair),
             '--volume-gain',str(gain),'--reentry',str(penalty),'--output',str(out)]
        if args.dp==.0125:cmd.extend(TRACE)
        with (args.base/(tag+'.log')).open('w') as log:
            code=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
        if code and not (out/'dynamic/failed_step.json').exists():
            raise RuntimeError(f'{tag}: unexpected termination, exit {code}')
        record=audit(out/'dynamic')
        record.update(variant=tag,exit_code=code)
        results.append(record)
        print(tag,record['status'],record['time'],flush=True)
    with (args.base/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in results for k in row)))
        w.writeheader()
        w.writerows(results)
    if any(r['status']!='completed' and r['variant']!='raw' for r in results):
        sys.exit(1)


if __name__=='__main__':
    main()
