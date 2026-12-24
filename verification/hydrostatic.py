"""Frozen 2D LSMPS pressure check. Requires NumPy and SciPy, no GPU.

Unit tank with rho = g = 1. The exact gauge pressure is p = 1-y.
The top boundary is known here. This does not test surface detection or dynamics.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def operators(n, jitter=0., center_bc=False, bottom_flux=1., fluid_dy=0.):
    """Assemble on all fluid centers before replacing any Dirichlet rows."""
    h = 1. / n
    line = (np.arange(n) + 0.5) * h
    xy = np.array(np.meshgrid(line, line)).reshape(2, -1).T
    xy += np.random.default_rng(42).uniform(-jitter*h, jitter*h, xy.shape)
    xy[:, 1] += fluid_dy
    # One quadrature point per wall segment. The flat surface gets value samples.
    z = np.zeros(n)
    one = np.ones(n)
    walls = np.vstack([np.c_[line, z], np.c_[z, line], np.c_[one, line]])
    normals = np.repeat([[0., -1.], [-1., 0.], [1., 0.]], n, axis=0)
    fluxes = np.r_[bottom_flux*one, z, z]
    surface = np.empty((0, 2)) if center_bc else np.c_[line, one]
    nf = len(xy)
    nw = nf + len(walls)
    points = np.vstack([xy, walls, surface])
    neighbors = cKDTree(points).query_ball_point(xy, 3.1*h)
    rows, cols, values = [], [], []
    known = np.zeros((nf, 3))
    for i, ids in enumerate(neighbors):
        ids = np.array([j for j in ids if j != i])
        wall = (ids >= nf) & (ids < nw)
        iw = ids[wall] - nf
        x, y = ((points[ids] - xy[i]) / h).T
        radius = np.hypot(x, y)
        basis = np.c_[x, y, x*x, x*y, y*y]
        a, b = normals[iw].T
        basis[wall] = np.c_[a, b, 2*a*x[wall], a*y[wall]+b*x[wall], 2*b*y[wall]]
        # Square root of the compact quadratic weight. Solve via thin QR.
        w = np.maximum(0., 1. - radius/3.1)
        Q, R = np.linalg.qr(w[:, None]*basis, mode="reduced")
        if np.linalg.matrix_rank(R) < 5:
            raise ValueError(f"Rank-deficient stencil at {i}")
        coeff = np.linalg.solve(R, Q.T) * w
        op = np.vstack([coeff[:2]/h, 2*(coeff[2]+coeff[4])/h**2])
        known[i] = op[:, wall] @ (h*fluxes[iw])
        # Dirichlet samples have p=0 and contribute to the diagonal.
        liquid = ids < nf
        rows.extend([i]*(1+liquid.sum()))
        cols.extend([i, *ids[liquid]])
        values.extend(np.column_stack([-op[:, ~wall].sum(axis=1), op[:, liquid]]).T)
    gx, gy, lap = [coo_matrix((v, (rows, cols)), shape=(nf, nf)).tocsr()
                   for v in np.asarray(values).T]
    return xy, gx, gy, lap, known


def solve(n, jitter=0., center_bc=False, bottom_flux=1.):
    xy, gx, gy, lap, known = operators(n, jitter, center_bc, bottom_flux)
    nf = len(xy)
    rhs = -known[:, 2]
    if center_bc:
        # The comparison case sets pressure zero at the top row of liquid centers.
        lap = lap.tolil()
        for i in range(nf-n, nf):
            lap.rows[i], lap.data[i], rhs[i] = [i], [1.], 0.
        lap = lap.tocsr()
    p = spsolve(lap, rhs)
    # Norm of residual acceleration after pressure correction, scaled by g.
    acc = np.hypot(gx @ p + known[:, 0], gy @ p + known[:, 1] + 1.)
    return np.max(np.abs(p - (1.-xy[:, 1]))), np.max(acc)


if __name__ == "__main__":
    print("N  configuration              max|dp|/(rho*g*H)    max|a|/g")
    for n in (16, 32, 64):
        for case, params, expected in [
            ("surface", {}, (0., 0.)),
            ("surface, jitter 0.1h", {"jitter": 0.1}, (0., 0.)),
            ("top center p=0", {"center_bc": True}, (0.5/n, 0.)),
            ("bottom flux=0", {"bottom_flux": 0.}, (1.-0.5/n, 1.)),
        ]:
            err, acc = solve(n, **params)
            print(f"{n} {case:25s} {err:16.8e} {acc:16.8e}")
            np.testing.assert_allclose([err, acc], expected, atol=1.e-9, rtol=0)
