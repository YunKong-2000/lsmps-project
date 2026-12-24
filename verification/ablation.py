"""Matched controls for the geometric surface test and short-range shift.

python3 verification/ablation.py results/ablation --exe build/mac/lsmps_reference
Omit --exe to audit an existing complete batch.
"""
import argparse
import csv
from pathlib import Path
import subprocess
import numpy as np
from series import audit
from cloud_quality import audit as sample_cloud

RUNS = {'dam_break': (.0125,.001,1.5,.015), 'rotating_square': (.02,.002,3.,.03)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('--exe',type=Path)
    args=parser.parse_args()
    rows=[]
    for case,(h,dt,end,interval) in RUNS.items():
        for surface in ('legacy','verified'):
            for shift in ('zoned','regular'):
                path=args.base/(surface+'-'+shift)/case
                if args.exe:
                    subprocess.run([str(args.exe.resolve()),'--case',case,'--dp',str(h),
                                  '--dt-max',str(dt),'--end',str(end),'--field-period',str(interval),
                                  '--surface',surface,'--shift',shift,'--output',str(path)],check=True)
                data=audit(path)
                points=sample_cloud(path/'dynamic')
                assert len(points)==101
                row=dict(case=case,detector=surface,shift=shift,frames=len(points))
                for k in ('close_fraction','interior_stripes'):
                    row['mean_'+k]=np.mean([p[k] for p in points])
                for k in ('deep_tags','bottom_deep_tags','isolated'):
                    row['total_'+k]=sum(p[k] for p in points)
                for k in ('surface_changes','contacts','total_contact_impulse','area15_change','area20_change'):
                    row[k]=data[k]
                rows.append(row)
                print(case,surface,shift,'deep tags:',row['total_deep_tags'])
    with (args.base/'ablation.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
