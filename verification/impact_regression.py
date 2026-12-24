"""Checks the dam incident records and the exact accounting of the pressure row."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import math

ROOT=Path(__file__).resolve().parents[1]


def check(exe):
    with tempfile.TemporaryDirectory() as tmp:
        def run(name,*more):
            path=Path(tmp)/name
            subprocess.run([str(exe),'--case','dam_break','--steps','101','--dp','.0125',
                            '--dt-max','.001','--filter','0','--output',str(path),*more],
                           cwd=ROOT,check=True,stdout=subprocess.DEVNULL,timeout=120)
            return path/'dynamic'
        trace=['--trace-ids','46,94,143,191','--trace-steps','29,78,99']
        a=run('raw',*trace)
        b=run('control')
        assert (a/'final.vtp').read_bytes()==(b/'final.vtp').read_bytes()
        c=run('dissipation',*trace,'--pair-viscosity','1.5','--volume-gain','.07','--reentry','1')
        d=run('reentry',*trace,'--reentry','1')
        for path in (a,c,d):
            with (path/'trace.csv').open() as stream:
                rows=list(csv.DictReader(stream))
            with (path/'edges.csv').open() as stream:
                edges=list(csv.DictReader(stream))
            assert {int(row['step']) for row in edges}=={29,78,99}
            for row in rows:
                if int(row['surface']):
                    assert float(row['p_pa'])==0
                    continue
                lhs=float(row['diag'])*float(row['p_pa'])
                rhs=sum(float(row[k]) for k in ['source_div_pa','source_bulk_pa','source_flux_pa','neighbor_pa'])
                assert math.isclose(lhs,rhs,rel_tol=1e-7,abs_tol=1e-5)
                assert float(row['true_residual'])<=float(row['tolerance'])
                if int(row['step']) in (29,78,99):
                    incidences=[e for e in edges if all(e[k]==row[k] for k in ('step','retry','id'))]
                    assert len(incidences)==int(row['neighbors'])+int(row['wall_flux_rows'])
                    for key in ('accel_x','accel_y'):
                        assert math.isclose(sum(float(e[key]) for e in incidences),float(row[key]),abs_tol=1e-9)
            if path==d:
                assert any(float(row['reentry_diag'])>0 for row in rows)
            if path==c:
                stat=json.loads((path/'summary.json').read_text())
                assert stat['pair_energy_loss']>0
                with (path/'steps.csv').open() as stream:
                    steps=list(csv.DictReader(stream))
                assert max(float(step['pair_delta_E']) for step in steps)<=1e-10
                assert any(float(step['bulk_source_rms'])>0 for step in steps)
            if path==a:
                hit=next(r for r in rows if int(r['events'])&8 and abs(float(r['div_corrected']))>=1)
                assert (int(hit['step']),int(hit['id']))==(29,94)
        print('PASS: trace invariance, earliest threshold, PPE row budget, edge sum, return penalty, dissipation')


if __name__=='__main__':
    check(Path(sys.argv[1]).resolve())
