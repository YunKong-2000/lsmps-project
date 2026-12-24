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
        a=run('raw','--projection','standard',*trace)
        b=run('control','--projection','standard')
        assert (a/'final.vtp').read_bytes()==(b/'final.vtp').read_bytes()
        c=run('dissipation',*trace,'--pair-viscosity','1.1')
        d=run('compatible',*trace,'--projection','compatible')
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
            assert all(float(row['reentry_diag'])==0 and float(row['source_bulk_pa'])==0 for row in rows)
            with (path/'steps.csv').open() as stream:
                steps=list(csv.DictReader(stream))
            cfg=json.loads((path/'stabilization.json').read_text())
            assert cfg['volume_gain']==cfg['reentry']==0
            if path==d:
                assert all(float(r['linear_after']) <= float(r['linear_before'])+1e-10 for r in steps)
                assert all(float(r['repair_delta_E'])<=1e-10 and float(r['pair_delta_E'])==0 for r in steps)
                assert max(abs(float(r['repair_du'])) for r in rows)>0
                assert max(float(s['div_after_rms']) for s in steps)<.1
                assert json.loads((path/'summary.json').read_text())['filter']==0
            if path==c:
                stat=json.loads((path/'summary.json').read_text())
                assert stat['pair_energy_loss']>0
                assert max(float(step['pair_delta_E']) for step in steps)<=1e-10
                assert all(int(step['repair_iters'])==0 for step in steps)
            if path==a:
                hit=next(r for r in rows if int(r['events'])&8 and abs(float(r['div_corrected']))>=1)
                assert (int(hit['step']),int(hit['id']))==(29,94)
        for opt in ['--volume-gain','--reentry','--filter']:
            proc=subprocess.run([str(exe),'--case','dam_break','--steps','2',opt,'0.05','--check'],
                                capture_output=True,cwd=ROOT,timeout=30)
            assert proc.returncode==2
        print('PASS: trace invariance, first threshold, PPE budget, compatible correction, control isolation')


if __name__=='__main__':
    check(Path(sys.argv[1]).resolve())
