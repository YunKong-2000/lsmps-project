"""Replay matched dam-test controls. No remote access. Use a new output directory."""
import argparse
from pathlib import Path
import subprocess
import csv
import sys

from impact_metrics import audit

CONFIGS = {
    'raw': ['--projection','standard'],
    'pair': ['--projection','standard','--pair-viscosity','1.1'],
    'compatible': ['--projection','compatible'],
    'interior': ['--projection','compatible','--interior-only'],
    'no_wall_rows': ['--projection','compatible','--wall-weight','0'],
}
LOCAL = ['--splash','--rank-repair']
ALL_OPS = ['--coupled-gradient','--type-b','--ddc','--surface-smooth']
CONFIGS.update({
    'splash': ['--projection','compatible','--splash'],
    'rank': ['--projection','compatible','--rank-repair'],
    'both': ['--projection','compatible',*LOCAL],
    'coupled': ['--projection','compatible',*LOCAL,'--coupled-gradient'],
    'typeB': ['--projection','compatible',*LOCAL,'--type-b'],
    'ddc': ['--projection','compatible',*LOCAL,'--ddc'],
    'smooth': ['--projection','compatible',*LOCAL,'--surface-smooth'],
    'full': ['--projection','compatible',*LOCAL,*ALL_OPS],
    'local': ['--projection','standard',*LOCAL,*ALL_OPS],
})
TRACE = ['--trace-ids','45,46,47,93,94,95,142,143,191,235',
         '--trace-steps','1,29,60,78,85,95,96,98,99,100,173,322,545,595,820,823,824']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--variant', action='append',choices=CONFIGS)
    parser.add_argument('--dp',type=float,default=.0125)
    parser.add_argument('--dt-max',type=float,default=.001)
    parser.add_argument('--end',type=float,default=1.5)
    args=parser.parse_args()
    args.base.mkdir(parents=True,exist_ok=True)
    results=[]
    for tag in args.variant or ('raw','pair','compatible'):
        out=args.base/tag
        if (out/'dynamic').exists():
            raise FileExistsError(out/'dynamic')
        cmd=[str(args.exe.resolve()),'--case','dam_break','--dp',str(args.dp),
             '--dt-max',str(args.dt_max),'--end',str(args.end),'--field-period','.025',
             '--steps','10000','--filter','0',*CONFIGS[tag],'--output',str(out)]
        if args.dp==.0125:cmd.extend(TRACE)
        if args.dp==.00625:
            cmd.extend(['--trace-ids','190,765,958,1054','--trace-steps','2089,2090,2091,2092,2096,2097'])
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
