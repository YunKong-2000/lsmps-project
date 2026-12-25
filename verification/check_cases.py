"""Validate the v1 design fixtures and compute independent SI reference values."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'cases'


def unique(items):
    doc = dict(items)
    if len(doc) != len(items):
        raise ValueError('duplicate JSON key')
    return doc


def read(name):
    return json.loads((ROOT / (name+'.json')).read_text(), object_pairs_hook=unique)


def count(length, dp):
    n = round(length/dp)
    if n < 1 or not math.isclose(length/dp, n, abs_tol=1e-9, rel_tol=0):
        raise ValueError(f'non-integral seed count {length}/{dp}')
    return n


def check(name):
    cfg = read('defaults')
    case = read(name)
    assert cfg['schema'] == 1 and case['case'] == name
    for key, value in case.items():
        if key in cfg:
            assert key in ('time', 'ppe', 'spatial', 'shift', 'output')
            assert value.keys() <= cfg[key].keys()
            cfg[key].update(value)
        else:
            assert key in ('case', 'geometry', 'wall', 'dp_m', 'rho_kg_m3',
                           'nu_m2_s', 'gravity_m_s2', 'dt_max_s', 'end_s')
            cfg[key] = value
    dp, rho, nu = cfg['dp_m'], cfg['rho_kg_m3'], cfg['nu_m2_s']
    assert min(dp, rho, cfg['dt_max_s'], cfg['end_s']) > 0 and nu >= 0
    assert cfg['shift']['mode'] in ('off', 'zoned', 'regular', 'tensor')
    assert cfg['shift']['wall'] in ('locked','unilateral','guarded','clearance')
    assert 0 <= cfg['shift']['tensor_gain'] <= .2
    assert cfg['wall'] in ('slip', 'no_slip', 'none')
    s = cfg['spatial']
    assert s['surface_mode'] in ('legacy','verified','count','cone','disk','sector')
    assert 1 < s['scan_radius_over_dp'] <= s['retry_support_over_dp']
    assert 0 < s['count_ratio'] <= 1 and 0 < s['cone_half_angle_deg'] <= 90
    assert 1 <= s['disk_run'] <= 32
    assert s['arc_bins'] == 32 and 0 < s['arc_run'] <= 32
    assert s['retry_support_over_dp'] > s['support_over_dp'] >= 2*max(s['arc_radii_over_dp'])
    g = -cfg['gravity_m_s2'][1]
    geom = cfg['geometry']
    if name == 'rotating_square':
        assert cfg['wall'] == 'none' and g == nu == 0
        side, omega = geom['side_m'], geom['omega_rad_s']
        n = (count(side, dp)+1)**2
        ref = f'p_scale={rho*(omega*side)**2:g} Pa'
    else:
        L, H = geom['width_m'], geom['height_m']
        depth = geom.get('water_depth_m', H)
        width = geom.get('column_width_m', L)
        assert 0 < depth <= H and 0 < width <= L
        n = count(width, dp)*count(depth, dp)
        for key in ('gauge_x_m', 'section_x_m'):
            assert all(0 < x < L for x in geom.get(key, []))
        if name == 'hydrostatic':
            ref = f'p_bed={rho*g*depth:g} Pa, center_BC_bias={rho*g*dp/2:g} Pa'
            assert cfg['end_s'] >= 20*math.sqrt(depth/g)
        elif name == 'dam_break':
            assert all(0 < y < H for y in geom['probe_y_m'])
            ref = f'diameter/dp={geom["probe_diameter_m"]/dp:.3f}'
        elif name == 'channel':
            u = geom['inlet_mean_m_s']
            assert cfg['end_s'] >= L/u
            ref = f'Q={u*H:g} m2/s, drop={12*rho*nu*u*L/H**2:g} Pa'
        elif name in ('standing_wave', 'sloshing'):
            k = math.pi/L
            omega = math.sqrt(g*k*math.tanh(k*depth))
            if name == 'standing_wave':
                assert geom['amplitude_m'] < min(depth, H-depth)
                assert cfg['end_s'] >= 10*2*math.pi/omega
            else:
                omega *= geom['omega_ratio']
            ref = f'period={2*math.pi/omega:.8f} s'
        else:
            raise ValueError(name)
    print(f'{name:18} particles={n:6d}  {ref}')


if __name__ == '__main__':
    for name in ('hydrostatic', 'rotating_square', 'dam_break',
                 'standing_wave', 'sloshing', 'channel'):
        check(name)
