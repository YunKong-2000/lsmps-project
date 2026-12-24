"""Regression for the multi-step CLI, snapshot chronology and failure rollback."""
from pathlib import Path
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def frames(path, kind):
    items = ET.parse(path/(kind+'.pvd')).findall('Collection/DataSet')
    times = [float(item.get('timestep')) for item in items]
    assert times and all(t<u for t,u in zip(times,times[1:]))
    for item in items:
        vtk = ET.parse(path/item.get('file'))
        name = 'velocity' if kind=='particles' else 'p_pa'
        field = vtk.find(f".//PointData/DataArray[@Name='{name}']")
        n = int(vtk.find('.//Piece').get('NumberOfPoints'))
        assert len(field.text.split()) == n*(3 if kind=='particles' else 1)
    return times


def verify(exe):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def run(name, *args, code=0):
            dst = root/name
            cmd = [str(exe), '--output', str(dst), *args]
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=60)
            if r.returncode != code:
                raise RuntimeError(f'{cmd}: {r.returncode} != {code}\n{r.stdout}\n{r.stderr}')
            return dst/'dynamic'

        base = ['--case','rotating_square','--dp','0.05','--dt-max','0.005',
                '--end','0.113','--steps','100']
        a = run('normal', *base)
        b = run('fields', *base, '--field-period','0.013')
        assert len(list((b/'fields').glob('*.vtp'))) == 8
        for path in (a, b):
            with (path/'steps.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == 23 and float(rows[-1]['t']) == .113
        assert (a/'final.vtp').read_bytes() == (b/'final.vtp').read_bytes()
        assert frames(a,'particles') == [0.,.113]
        assert frames(a,'pressure') == [.113]
        t = [float(row['t']) for row in rows]
        sampled = [next(x for x in t if x+1e-13>=i*.013) for i in range(1,9)]
        assert frames(b,'particles') == [0., *sampled, .113]
        assert frames(b,'pressure') == [t[0], *sampled, .113]
        run('normal', *base, code=7)
        run('invalid', '--case','dam_break','--steps','-2', code=2)
        run('badfilter', '--case','dam_break','--filter','nan', code=2)

        cfg = root/'inputs'
        shutil.copytree(ROOT/'cases', cfg)
        defaults = cfg/'defaults.json'
        settings = json.loads(defaults.read_text())
        settings['ppe']['max_iterations']=1
        settings['time']['max_retries']=2
        defaults.write_text(json.dumps(settings))
        fail = run('failed', '--case-dir',str(cfg),*base,code=5)
        with (fail/'attempts.csv').open() as stream:
            attempts = list(csv.DictReader(stream))
        assert len(attempts)==3 and all(float(r['t'])==0 for r in attempts)
        assert float(attempts[-1]['dt']) == float(attempts[0]['dt'])/4
        assert (fail/'initial.vtp').read_bytes()==(fail/'last_accepted.vtp').read_bytes()
        assert not (fail/'summary.json').exists()
        assert json.loads((fail/'failure.json').read_text())['code']==5

        flow = run('channel','--case','channel','--dp','0.002','--dt-max','0.015','--steps','40',
                   '--field-period','0.015')
        report = json.loads((flow/'summary.json').read_text())
        assert report['injected'] and report['removed']
        vtk = ET.parse(flow/'final.vtp')
        ids = [int(i) for i in vtk.find(".//DataArray[@Name='id']").text.split()]
        assert len(set(ids)) == report['particles_final'] and max(ids) >= report['particles']
        assert list(map(int, vtk.find('.//Verts/DataArray').text.split())) == list(range(len(ids)))
        assert len(frames(flow,'particles')) == 41
        assert len(frames(flow,'pressure')) == 40
        files=ET.parse(flow/'pressure.pvd').findall('Collection/DataSet')
        pressure=ET.parse(flow/files[-1].get('file'))
        with (flow/'pressure.csv').open() as stream:
            pts=list(csv.DictReader(stream))
        for vtk_name,key in [('id','id'),('p_pa','p_pa')]:
            field=pressure.find(f".//PointData/DataArray[@Name='{vtk_name}']")
            assert field.text.split()==[row[key] for row in pts]
        coords=pressure.find('.//Points/DataArray').text.split()
        assert coords[::3]==[row['x_star'] for row in pts]
        assert coords[1::3]==[row['y_star'] for row in pts]
    print('PASS: exact end, independent output cadence, input errors, non-overwrite, retry rollback, stable IDs')


if __name__=='__main__':
    verify(Path(sys.argv[1]).resolve())
