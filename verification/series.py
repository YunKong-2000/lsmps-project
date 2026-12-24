"""Run or audit the six small transient fixtures. No invocation contacts a server."""
import argparse
import csv
import json
import math
import subprocess
from pathlib import Path
from xml.etree import ElementTree
import numpy as np
from scipy.signal import find_peaks
from scipy.spatial import Delaunay

# dp, dt_max, end in SI. Each solve keeps one fixed resolution.
CASES = {
    'hydrostatic': (.03125, .005, 6.4),
    'rotating_square': (.02, .002, 3.),
    'standing_wave': (.025, .004, 13.),
    'dam_break': (.0125, .001, 1.5),
    'channel': (.002, .015, 22.),
    'sloshing': (.025, .004, 15.)
}


def shape(path, h):
    piece = ElementTree.parse(path).find('.//Piece')
    xyz = np.fromstring(piece.find('Points/DataArray').text, sep=' ').reshape(-1, 3)
    ids = np.fromstring(piece.find("PointData/DataArray[@Name='id']").text, dtype=np.uint64, sep=' ')
    conn = np.fromstring(piece.find("Verts/DataArray[@Name='connectivity']").text, dtype=int, sep=' ')
    assert len(np.unique(ids)) == len(xyz) == int(piece.get('NumberOfPoints'))
    assert np.isfinite(xyz).all() and np.array_equal(conn, np.arange(len(xyz)))
    pts = xyz[:, :2]/h
    # Alpha-area of the center cloud. This omits half-cell edges and thin spray.
    tri = pts[Delaunay(pts).simplices]
    a, b = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
    twice = abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])
    prod = np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)*np.linalg.norm(a-b, axis=1)
    return np.array([twice[prod <= 2*r*twice].sum()*h*h/2 for r in (1.5, 2.)])


def audit(folder):
    path = folder/'dynamic'
    summary = json.loads((path/'summary.json').read_text())
    cfg = json.loads((path/'config.json').read_text())
    case = summary['case']
    a = np.genfromtxt(path/'steps.csv', names=True, delimiter=',', ndmin=1)
    assert np.isfinite(a.view(float)).all()
    assert np.all(np.diff(a['t']) > 0) and np.all(a['dt'] > 0)
    assert a['step'][-1] == summary['accepted'] and np.all(a['true_residual'] <= a['tolerance'])
    assert np.all(a['gap_m'] >= 0)
    assert np.all(a['n_after'] == summary['particles'] + a['injected'] - a['removed'])
    assert np.all(a['shift_max_m'] <= cfg['dp_m']*(cfg['shift']['limit_over_dp']+1e-10))
    assert math.isclose(summary['time_s'], cfg['end_s'], abs_tol=1e-10)
    row = {k: summary[k] for k in ['case','backend','time_s','particles','particles_final',
            'accepted','rejected','contacts','max_speed','max_risk','total_contact_impulse',
            'min_wall_gap_m','surface_changes','total_iterations','elapsed_s']}
    row.update(dp=cfg['dp_m'], dt_max=cfg['dt_max_s'], p95_ms=np.percentile(a['step_ms'], 95))
    if (path/'final.vtp').exists():
        area = shape(path/'final.vtp', row['dp']) / shape(path/'initial.vtp', row['dp'])
        row.update(area15_change=area[0]-1, area20_change=area[1]-1)
    if case == 'hydrostatic':
        row['discrete_pressure_error'] = summary['max_discrete_pressure_error']
        assert summary['surface_changes'] == 0 and summary['max_speed'] < 1e-5
        assert row['discrete_pressure_error'] < 1e-4
    elif case == 'rotating_square':
        row['energy_change'] = a['kinetic_J_m'][-1]/a['kinetic_J_m'][0]-1
        row['angular_change'] = a['angular_momentum'][-1]/a['angular_momentum'][0]-1
        assert a['center_p'][0] < 0 and row['surface_changes'] > 0
    elif case == 'channel':
        row.update({k:summary[k] for k in ['peak_profile_relative_l2','peak_drop_relative_error',
                                            'injected','removed','slot_area_error']})
        assert row['injected'] and row['removed'] and row['peak_profile_relative_l2'] < .01
        assert row['peak_drop_relative_error'] < .02
    else:
        p = np.genfromtxt(path/'probes.csv', names=True, delimiter=',', dtype=None, encoding='utf8')
        def signal(name, station):
            return p[(p['quantity']==name) & np.isclose(p['position'],station) & (p['wet']==1)]
        if case=='dam_break':
            for kind in ['wall_Pa','wall_flux_Pa']:
                sensor=signal(kind, cfg['geometry']['probe_y_m'][0])
                if len(sensor):
                    row[kind+'_first_s']=sensor['t'][0]
                    row[kind+'_max']=sensor['value'].max()
            assert 'wall_Pa_first_s' in row
        else:
            signal1 = signal('surface_m',cfg['geometry']['gauge_x_m'][0])
            depth = cfg['geometry']['water_depth_m']
            eta = signal1['value']-depth
            row['gauge_peak_m'] = np.max(abs(eta))
            if case=='standing_wave':
                k=math.pi/cfg['geometry']['width_m']
                theory=2*math.pi/math.sqrt(-cfg['gravity_m_s2'][1]*k*math.tanh(k*depth))
                peaks=find_peaks(eta,prominence=.3*np.ptp(eta))[0]
                assert len(peaks) >= 10
                row['period_s']=np.mean(np.diff(signal1['t'][peaks[:10]]))
                row['period_error']=abs(row['period_s']/theory-1)
                row['amplitude_change']=eta[peaks[9]]/eta[0]-1
                assert row['period_error'] < .01 and abs(row['amplitude_change']) < .05
    return row


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('base', type=Path)
    parser.add_argument('--exe',type=Path,help='run new cases instead of auditing existing files')
    parser.add_argument('--case',choices=list(CASES),action='append')
    parser.add_argument('--refine',type=int,default=1)
    parser.add_argument('--time-refine',type=int,default=1)
    args=parser.parse_args()
    if min(args.refine,args.time_refine)<1:
        parser.error('refinement must be positive')
    rows=[]
    for name in args.case or CASES:
        h,dt,end=CASES[name]
        folder=args.base/name
        if args.exe:
            subprocess.run([str(args.exe.resolve()),'--case',name,'--dp',str(h/args.refine),
                            '--dt-max',str(dt/args.time_refine),'--end',str(end),
                            '--output',str(folder)],check=True)
        data = audit(folder)
        print(name,data['accepted'],'steps,',data['time_s'],'s,',data['contacts'],'contacts')
        rows.append(data)
    with (args.base/'metrics.csv').open('w', newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
