"""Compare C++ or CUDA first-projection dumps with independent NumPy QR / SciPy LU."""
import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
import numpy as np
from scipy.io import mmread
from scipy.spatial import cKDTree
from scipy.sparse.linalg import spsolve
from first_projection import assemble
from hydrostatic import operators
from stability import lattice


def compare(path):
    summary = json.loads((path/'summary.json').read_text())
    cfg = json.loads((path/'config.json').read_text())
    table = np.genfromtxt(path/'projection.csv', delimiter=',', names=True)
    q = np.c_[table['x_star'], table['y_star']]
    u = np.c_[table['u_star'], table['v_star']]
    h, dt, rho = cfg['dp_m'], summary['dt_s'], cfg['rho_kg_m3']
    p0 = summary['pressure_scale_pa']
    n = round(np.sqrt(len(table)))
    assert n*n == len(table)
    np.testing.assert_array_equal(table['id'], np.arange(n*n))
    hydro = cfg['case'] == 'hydrostatic'
    if hydro:
        g = -cfg['gravity_m_s2'][1]
        ref, gx, gy, lap, known = operators(n, center_bc=True, fluid_dy=-g*dt*dt)
        expected_u = np.zeros_like(ref)
        expected_u[:, 1] = -g*dt
        surface = np.arange(n*n) >= n*(n-1)
        A = -h*h*lap[~surface][:, ~surface]
        b = h*h*known[~surface, 2]*rho*g/p0
    else:
        assert cfg['case'] == 'rotating_square'
        old = (lattice(n)-n/2)*h
        expected_u = np.c_[old[:, 1], -old[:, 0]]*cfg['geometry']['omega_rad_s']
        ref = old+dt*expected_u
        surface = np.isclose(np.abs(old).max(axis=1), cfg['geometry']['side_m']/2)
        A, div_dt, _ = assemble(ref, expected_u, h, dt, surface)
        b = -h*h*rho*div_dt/p0
    np.testing.assert_allclose(q, ref, atol=1e-13, rtol=0)
    np.testing.assert_allclose(u, expected_u, atol=1e-13, rtol=0)
    np.testing.assert_array_equal(table['row'][~surface], np.arange(A.shape[0]))
    np.testing.assert_array_equal(table['row'][surface], -1)
    np.testing.assert_array_equal(table['p_pa'][surface], 0)
    # The search list includes dry walls, the pressure rows must not.
    from scipy.spatial import cKDTree
    points = q
    if hydro:
        walls = np.genfromtxt(path/'walls.csv', delimiter=',', names=True)
        points = np.vstack([q, np.c_[walls['x'], walls['y']]])
    rows, cols = np.loadtxt(path/'neighbors.csv', delimiter=',', dtype=int,
                            skiprows=1, unpack=True)
    factor = cfg['spatial']['retry_support_over_dp']
    tree = cKDTree(points)
    starts = np.searchsorted(rows, np.arange(len(points)+1))
    for i, loc in enumerate(points):
        js = sorted(j for j in tree.query_ball_point(loc, factor*h)
                    if i != j and np.linalg.norm(points[j]-loc) < factor*h)
        assert sorted(cols[starts[i]:starts[i+1]]) == js, f'neighbors of point {i}'
    a = mmread(path/'A.mtx').tocsr()
    rhs = np.loadtxt(path/'rhs.csv', skiprows=1)
    np.testing.assert_allclose(rhs, b, atol=1e-12, rtol=1e-10)
    assert a.nnz == summary['nnz'] and a.shape == A.shape
    delta = abs(a-A).max()
    assert delta < 1e-10, delta
    p = np.zeros(n*n)
    p[~surface] = spsolve(A, b)*p0
    err = abs(table['p_pa']-p).max()/p0
    assert err < 1e-6, err
    residual = np.linalg.norm(a@(table['p_pa'][~surface]/p0)-rhs)
    assert residual <= 1.01*summary['tolerance']
    if hydro:
        grad = np.c_[gx@p, gy@p] + known[:, :2]*(rho*g)
    else:
        grad = np.zeros_like(ref)
        for i, ids in enumerate(tree.query_ball_point(ref, 3.1*h)):
            ids = np.array([j for j in ids if j != i])
            x, y = ((ref[ids]-ref[i])/h).T
            B = np.c_[x, y, x*x, x*y, y*y]
            w = np.maximum(1-np.hypot(x, y)/3.1, 0.)
            grad[i] = np.linalg.lstsq(B*w[:, None], w*(p[ids]-p[i]), rcond=None)[0][:2]/h
    corrected = expected_u-dt*grad/rho
    np.testing.assert_allclose(np.c_[table['u'], table['v']], corrected, atol=1e-8, rtol=1e-7)
    np.testing.assert_allclose(np.c_[table['x'], table['y']], ref-dt**2*grad/rho, atol=1e-10, rtol=0)
    for f in ['initial.vtp', 'step_000001.vtp']:
        assert int(ElementTree.parse(path/f).find('.//Piece').get('NumberOfPoints')) == n*n
    print(f'{summary["backend"]} {cfg["case"]} n={n} rows={len(rhs)} '
          f'max|dA|={delta:.3e} max|db|={abs(b-rhs).max():.3e} '
          f'max|dp|/P0={err:.3e} residual={residual:.3e}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--exe', type=Path)
    group.add_argument('--dump', type=Path)
    args = parser.parse_args()
    if args.dump:
        compare(args.dump)
    else:
        with TemporaryDirectory() as root:
            for name, h in [('hydrostatic', .03125), ('rotating_square', .02)]:
                out = Path(root)/name
                subprocess.run([str(args.exe.resolve()), '--case', name, '--dp', str(h),
                                '--steps', '1', '--dump-ppe', '--output', str(out)],
                               check=True, stdout=subprocess.DEVNULL)
                compare(out/'m0m2')
