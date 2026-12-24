"""Controlled 2D FP64 checks. Run with python3 verification/stability.py.

Only the pressure experiment solves a PDE (one fixed-cloud pressure equation).
All lengths except in that experiment are given in initial particle spacings.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.linalg import spsolve
from hydrostatic import operators


RE = 3.1


def weight(d):
    return np.maximum(1-d/RE, 0.)**2


def lattice(n):
    x, y = np.meshgrid(np.arange(n)+.5, np.arange(n)+.5)
    return np.c_[x.ravel(), y.ravel()]


def pairs(x, radius=RE):
    a, b = cKDTree(x).query_pairs(radius, output_type='ndarray').T
    i, j = np.r_[a, b], np.r_[b, a]
    r = x[j]-x[i]
    d = np.linalg.norm(r, axis=1)
    if np.any(d < 1.e-10):
        raise ValueError('Duplicate particle centers')
    return i, r, d


N0 = weight(np.linalg.norm(lattice(9)-4.5, axis=1)).sum()-1


def classify(x, tank=None, radius=1., bins=32):
    """Reference angular test with an open top and optional three planar walls."""
    i, r, d = pairs(x, max(RE, 2*radius))
    pnd = np.bincount(i, weight(d), minlength=len(x))/N0
    directions = np.arange(bins)*2*np.pi/bins
    unit = np.c_[np.cos(directions), np.sin(directions)]
    open_arc = np.ones((len(x), bins), dtype=bool)
    # A probe on i's circle belongs to j's disk iff dot(r,unit)>=|r|²/(2R).
    hit = r[:, :1]*unit[:, 0] + r[:, 1:]*unit[:, 1] >= d[:, None]**2/(2*radius)-1.e-12
    np.logical_and.at(open_arc, i, ~hit)
    if tank is not None:
        px = x[:, 0:1]+radius*unit[:, 0]
        py = x[:, 1:2]+radius*unit[:, 1]
        open_arc &= (px > 0) & (px < tank) & (py > 0)
    # Circular run of at least three unoccluded probes.
    arc = (open_arc & np.roll(open_arc, 1, axis=1) & np.roll(open_arc, 2, axis=1)).any(axis=1)
    return pnd, arc


def biased(x, i, width):
    """Pressure-stencil warning for ambiguous points. Unit spacing, three walls."""
    r = x-x[i]
    d = np.linalg.norm(r, axis=1)
    a, b = r[(d > 0) & (d < RE)].T
    basis = np.c_[a, b, a*a, a*b, b*b]
    w = weight(np.hypot(a, b))
    nf = len(w)
    line = np.arange(width)+.5
    for wall, (nx, ny) in [(np.c_[line, line*0], (0, -1)),
                           (np.c_[line*0, line], (-1, 0)),
                           (np.c_[line*0+width, line], (1, 0))]:
        r = wall-x[i]
        a, b = r[np.linalg.norm(r, axis=1) < RE].T
        basis = np.vstack([basis, np.c_[a*0+nx, b*0+ny, 2*a*nx, b*nx+a*ny, 2*b*ny]])
        w = np.r_[w, weight(np.hypot(a, b))]
    root = np.sqrt(w)
    fit, _, rank, _ = np.linalg.lstsq(root[:, None]*basis, np.diag(root), rcond=None)
    if rank < 5:
        raise ValueError("Singular row requires separate resolution")
    g = fit[:2, :nf]
    lap = 2*(fit[2, :nf]+fit[4, :nf])
    # Diagnostic subset, not a reproduction of Duan et al. Eq. (66).
    return (RE*np.linalg.norm(g.sum(axis=1)) > 2 or
            lap.sum() <= .25*np.abs(lap).sum())


def classification():
    print('A  counts FP/FN | PND<0.90 | ARC | ARC+wall | PND gate then ARC+wall')
    n = 24
    x = lattice(n)
    top = x[:, 1] == n-.5
    edge = (np.abs(x-n/2).max(axis=1) == n/2-.5)
    rng = np.random.default_rng(42)
    noise = rng.uniform(-1, 1, x.shape)
    a = np.deg2rad(17)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    def row(name, points, truth, width=None):
        pnd, raw = classify(points)
        arc = raw if width is None else classify(points, width)[1]
        tests = [pnd < .9, raw, arc, (pnd < .9) & arc]
        errors = [(np.count_nonzero(mask & ~truth), np.count_nonzero(~mask & truth))
                  for mask in tests]
        print(f'{name:23s}', ' '.join(f'{i:4}/{j:<3}' for i, j in errors))
        return errors
    assert row('tank', x, top, n)[2] == (0, 0)
    for amp in (.1, .2, .3):
        row(f'tank jitter {amp}', x+amp*noise, top, n)
    row('square 17 degrees', x@rot.T, edge)
    row('square compressed', (x*[.75, 1.])@rot.T, edge)
    # Two material columns facing one another, with no wall. A finite gas
    # gap remains even when the center spacing is only slightly above one.
    for gap in (1.2, 1.6, 2.1):
        row(f'two blocks gap {gap}', np.vstack([x, x+[n-1+gap, 0]]), np.tile(edge, 2))
    print('B  ARC sensitivity: 20 seeds each | R | jitter 0.2 FP/FN | jitter 0.3 FP/FN')
    for radius in (.85, .95, 1., 1.1, 1.2):
        counts = []
        for amp in (.2, .3):
            fp = fn = 0
            for seed in range(20):
                jitter = np.random.default_rng(seed).uniform(-amp, amp, x.shape)
                arc = classify(x+jitter, n, radius)[1]
                fp += np.count_nonzero(arc & ~top)
                fn += np.count_nonzero(~arc & top)
            counts.append(f'{fp}/{fn}')
        print(f'{radius:.2f}', *counts)
    print('B2 seeds 20..39 | jitter | R=.95 | R=.85 | dual radius + stencil (FP/FN) | flagged misses in dual')
    for amp in (.2, .3):
        counts = np.zeros((3, 2), dtype=int)
        flagged = 0
        for seed in range(20, 40):
            points = x+np.random.default_rng(seed).uniform(-amp, amp, x.shape)
            strong = classify(points, n, .95)[1]
            weak = classify(points, n, .85)[1]
            dual = strong.copy()
            for i in np.flatnonzero(weak & ~strong):
                dual[i] = biased(points, i, n)
            flagged += sum(biased(points, i, n) for i in np.flatnonzero(top & ~dual))
            for k, m in enumerate([strong, weak, dual]):
                counts[k] += [(m & ~top).sum(), (~m & top).sum()]
        print(amp, *(f'{fp}/{fn}' for fp, fn in counts), flagged)


def pressure():
    print('C  fixed 32² | max pressure error vs top-center reference | max acceleration/g | residual infinity norm')
    n = 32
    xy, gx, gy, L, known = operators(n, center_bc=True)
    nf = len(xy)
    p0 = xy[:, 1].max()-xy[:, 1]
    fs = np.arange(nf) >= nf-n
    mid = nf-n+n//2
    gains = {}
    for name, add, remove in [('correct', [], []), ('false bottom', [n//2], []),
                              ('false sublayer', [mid-n], []), ('miss one', [], [mid]),
                              ('miss three', [], [mid-1, mid, mid+1])]:
        mask = fs.copy()
        mask[add] = True
        mask[remove] = False
        A = L.tolil()
        rhs = -known[:, 2].copy()
        for i in np.flatnonzero(mask):
            A.rows[i], A.data[i], rhs[i] = [i], [1.], 0.
        A = A.tocsr()
        p = spsolve(A, rhs)
        acc = np.hypot(gx@p+known[:, 0], gy@p+known[:, 1]+1)
        err = abs(p-p0).max()
        resid = abs(A@p-rhs).max()
        print(f'{name:17s} {err:.4e} {acc.max():.4e} {resid:.4e}')
        assert resid < 1.e-8
        if add:
            assert err >= p0[add[0]]-1.e-10
        if not add and not remove:
            assert err < 1.e-9
        if not add:
            # Linear perturbation on frozen coordinates. Use the same G as
            # divergence rows, homogeneous normal derivatives for perturbations.
            # This isolates the discrete projection, not the full wall model.
            u, v = np.zeros((2, nf))
            v[mid] = 1.e-8
            gains[name] = []
            for _ in range(5):
                div = gx@u + gy@v
                div[mask] = 0.
                phi = spsolve(A, div)
                u -= gx@phi
                v -= gy@phi
                gains[name].append(np.hypot(u, v).max()/1.e-8)
    print('C2 amplified velocity perturbation after 1..5 frozen projections')
    for name, gain in gains.items():
        print(f'{name:17s}', *(f'{g:.5g}' for g in gain))
    assert gains['correct'][-1] < 1. < gains['miss one'][-1]
    print('D  unmodified fluid stencil at three locations | |b| c R Lratio')
    for name, i in [('center', n*n//2+n//2), ('top-1', mid-n), ('top', mid)]:
        b = RE/n*np.hypot(gx[i, i], gy[i, i])
        c = -RE/n**2*L[i, i]
        off = L.getrow(i)
        off = off.data[off.indices != i]
        ratio = off.sum()/abs(off).sum()
        print(f'{name:9s} {b:.4f} {c:.4f} {b*b/c if c>0 else np.nan:.4f} {ratio:.4f}')


def shifting():
    # Isolate the fluid-only part of the OPS sum, with no velocity advection.
    n = 16
    ref = lattice(n)
    top = ref[:, 1] == n-.5
    x0 = ref + np.random.default_rng(7).uniform(-.18, .18, ref.shape)
    print('E  fixed labels, 200 shifts | min wall distance | min pair distance | top mean change | raw crossings')
    for mode in ('off', 'raw', 'wall+top', 'wall+two layers'):
        x = x0.copy()
        crossings = 0
        for step in range(200):
            if mode == 'off':
                break
            i, r, d = pairs(x)
            delta = np.zeros_like(x)
            np.add.at(delta, i, -(.01*2/N0*weight(d)/d**2)[:, None]*r)
            if mode != 'raw':
                band = .5 if mode == 'wall+top' else 1.5
                delta[abs(ref[:, 0]-n/2) >= n/2-band, 0] = 0.
                delta[abs(ref[:, 1]-n/2) >= n/2-band, 1] = 0.
            old = x.copy()
            x += delta
            def distance(y):
                return np.minimum.reduce([y[:, 0], n-y[:, 0], y[:, 1]])
            crossings += np.sum((distance(old) >= 0) & (distance(x) < 0))
        min_pair = cKDTree(x).query(x, k=2)[0][:, 1].min()
        wall_min = min(x[:, 0].min(), n-x[:, 0].max(), x[:, 1].min())
        drift = np.mean(x[top, 1]-x0[top, 1])
        print(f'{mode:18s} {wall_min:.5f} {min_pair:.5f} {drift:.5f} {crossings}')
        if mode.startswith('wall'):
            assert crossings == 0 and abs(drift) < 1.e-12


def segment_intersections(p, dp, a, b):
    """Moving point vs a static finite segment, excluding parallel paths."""
    def cross(u, v):
        return u[..., 0]*v[..., 1]-u[..., 1]*v[..., 0]
    den = cross(dp, b-a)
    if abs(den) < 1.e-12:
        raise ValueError('Parallel paths need a separate contact check')
    t, s = cross(a-p, b-a)/den, cross(a-p, dp)/den
    return (0 <= t) & (t <= 1) & (0 <= s) & (s <= 1)


def wall():
    # Wall segment [0,1] at y=0. Endpoint particle exclusion disks of
    # radius 0.45 leave a hole. Test a line swept by a fluid center.
    print('F  gap between wall samples | cases | crosses | missed by endpoint disks | segment hits')
    x = np.arange(-.1995, 1.2, .001)
    y0, y1 = .55, -.55
    tau = y0/(y0-y1)
    for tangent in (0., .3):
        hit_x = x+tau*tangent
        actual = (hit_x >= 0) & (hit_x <= 1)
        # Minimum distance of the swept path to each point obstacle.
        disk = np.zeros_like(actual)
        for a in (0., 1.):
            t = np.clip(((a-x)*tangent-y0*(y1-y0))/(tangent**2+(y1-y0)**2), 0., 1.)
            disk |= np.hypot(x+t*tangent-a, y0+t*(y1-y0)) <= .45
        seg = segment_intersections(np.c_[x, x*0+y0], np.array([tangent, y1-y0]),
                                    np.array([0., 0.]), np.array([1., 0.]))
        np.testing.assert_array_equal(seg, actual)
        print(f'dx={tangent:.1f} {len(x)} {actual.sum()} {(actual & ~disk).sum()} {seg.sum()}')
        assert 0 < tau < 1 and (actual & ~disk).any()


if __name__ == '__main__':
    classification()
    pressure()
    shifting()
    wall()
