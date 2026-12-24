"""FP64 CPU reference for the first pressure solve on a spinning square and still water.

Use the same particles with velocity u=(y,-x) and two different geometries.
All quantities are nondimensional: rho=omega=side=1. Deliberately uses
directly fitted L and a pure divergence RHS, no surface fitting or shifting.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import bicgstab

from stability import RE, classify, lattice
from hydrostatic import operators


def exact_center():
    # Solve -Delta v=1 on (0,1)^2, v=0 on all sides, then p=-2v.
    # v = x(1-x)/2 plus a harmonic correction on the two horizontal sides.
    k = np.arange(1, 42, 2)*np.pi
    return -2*(.125 - np.sum(4*np.sin(k/2)/(k**3*np.cosh(k/2))))


def assemble(x, u, h, dt, surface):
    # Local columns for an interior-only, zero-Dirichlet pressure system.
    nodes = np.flatnonzero(~surface)
    index = np.full(len(x), -1)
    index[nodes] = np.arange(len(nodes))
    near = cKDTree(x).query_ball_point(x[nodes], RE*h)
    rowptr, col, data, source = [0], [], [], []
    for row, (i, neighbors) in enumerate(zip(nodes, near)):
        j = np.array([p for p in neighbors if p != i])
        X, Y = ((x[j]-x[i])/h).T
        B = np.c_[X, Y, X*X, X*Y, Y*Y]
        root = np.maximum(1-np.hypot(X, Y)/RE, 0.)
        q, r = np.linalg.qr(root[:, None]*B, mode='reduced')
        coeff = np.linalg.solve(r, q.T)*root
        # Dimensionless matrix A=-h^2 L. Compute diagonal before removing
        # known boundary pressures. Only the interior neighbors get columns.
        lap = 2*(coeff[2]+coeff[4])
        div = np.trace(coeff[:2] @ (u[j]-u[i]))/h
        keep = ~surface[j]
        col.extend([row, *index[j[keep]]])
        data.extend([lap.sum(), *(-lap[keep])])
        rowptr.append(len(col))
        source.append(div/dt)
    A = csr_matrix((data, col, rowptr), shape=(len(nodes), len(nodes)))
    A.sort_indices()
    return A, np.array(source), index[len(x)//2]


def run(n, predicted):
    h = 1./(n-1)
    dt = .1*h
    x = (lattice(n)-n/2)*h
    u = np.c_[x[:, 1], -x[:, 0]]
    y = x+dt*u if predicted else x
    mask = classify(y/h, radius=.95)[1]
    np.testing.assert_array_equal(mask, np.isclose(np.abs(x).max(axis=1), .5))
    A, source, mid = assemble(y, u, h, dt, mask)
    target = 2/(1+dt*dt) if predicted else 0.
    np.testing.assert_allclose(source, target, atol=2.e-9, rtol=0)
    assert np.all(A.diagonal() > 0)
    rhs = -h*h*source
    iterations = []
    p, info = bicgstab(A, rhs, M=diags(1./A.diagonal()), rtol=1.e-10,
                       atol=1.e-12*np.sqrt(len(rhs)), maxiter=1500,
                       callback=lambda _: iterations.append(1))
    residual = np.linalg.norm(A@p-rhs)/np.sqrt(len(rhs))
    assert info == 0 and residual < 2.e-12
    err = abs(p[mid]/exact_center()-1)
    mode = 'predicted' if predicted else 'old'
    print(f'{n:3d} {mode:10s} {len(rhs):6d} {A.nnz:7d} {source.mean():12.8f} '
          f'{p[mid]:14.9f} {100*err:10.5f} {len(iterations):5d} {residual:.3e}')
    return err


def still_water(n):
    # rho=g=H=1, u*=(0,-dt) everywhere including its extrapolated wall trace.
    # Consequently D*u*=0 and the RHS comes entirely from the bottom flux.
    h = 1./n
    dt = .1*np.sqrt(h)
    y, gx, gy, lap, known = operators(n, center_bc=True, fluid_dy=-dt**2)
    surface = classify(y/h, tank=n, radius=.95)[1]
    np.testing.assert_array_equal(surface, np.arange(n*n) >= n*(n-1))
    active = ~surface
    A = -h*h*lap[active][:, active]
    rhs = h*h*known[active, 2]
    p = np.zeros(n*n)
    p[active], info = bicgstab(A, rhs, M=diags(1./A.diagonal()), rtol=1.e-9,
                               atol=1.e-12*np.sqrt(len(rhs)), maxiter=1500)
    assert info == 0
    res = np.linalg.norm(A@p[active]-rhs)/np.linalg.norm(rhs)
    error = np.max(np.abs(p-(y[:, 1].max()-y[:, 1])))
    imbalance = np.hypot(gx@p+known[:, 0], gy@p+known[:, 1]+1).max()
    print(f'Still water {n}x{n}: max_dp_discrete={error:.4e} '
          f'max_accel/g={imbalance:.4e} relative_residual={res:.4e}')
    assert max(error, imbalance) < 1.e-6 and res <= 1.e-9


if __name__ == '__main__':
    print(f'Analytic center pressure at t=0: {exact_center():.12f}')
    print('N   geometry    rows     nnz  mean(div/dt)    p_center     err(%)  iter  rms_residual')
    assert run(51, False) > .99
    errors = [run(n, True) for n in (25, 51, 101)]
    assert errors[0] > errors[1] > errors[2] and errors[-1] < .001
    still_water(32)
    still_water(64)
