"""Compare LU fill and Krylov iterations on the same FP64 LSMPS pressure rows.

No GPU timing or AMG performance is inferred. Run from the project root:
    python3 verification/ppe_scaling.py
"""
from itertools import product
import numpy as np
import scipy
from scipy.sparse import diags
from scipy.sparse.linalg import bicgstab, splu
from hydrostatic import operators


def reference(n):
    # First hydrostatic prediction with top-row pressure constrained to zero.
    h = 1. / n
    y, _, _, lap, known = operators(n, center_bc=True, fluid_dy=-.01*h)
    m = n*(n-1)
    a = (-h*h*lap[:m, :m]).tocsr()
    a.eliminate_zeros()
    a.sort_indices()
    rhs = h*h*known[:m, 2]
    exact = y[:, 1].max()-y[:m, 1]
    return a, rhs, exact


def compare(n):
    a, rhs, exact = reference(n)
    asym = np.linalg.norm((a-a.T).data)/np.linalg.norm(a.data)
    lu = splu(a.tocsc(), permc_spec='COLAMD')
    lu_nnz = lu.L.nnz+lu.U.nnz
    x_lu = lu.solve(rhs)
    iterations = []
    x, info = bicgstab(a, rhs, M=diags(1./a.diagonal()), rtol=1.e-9,
                       atol=0., maxiter=1500, callback=lambda _: iterations.append(1))
    residual = np.linalg.norm(rhs-a@x)/np.linalg.norm(rhs)
    assert info == 0 and residual <= 1.e-9
    np.testing.assert_allclose(x_lu, exact, rtol=0., atol=1.e-9)
    np.testing.assert_allclose(x, x_lu, rtol=0., atol=1.e-6)
    print(f'{n:3d} {len(rhs):7d} {a.nnz:8d} {lu_nnz:10d} {lu_nnz/a.nnz:6.2f} '
          f'{asym:8.5f} {len(iterations):5d} {residual:.3e} {abs(x-x_lu).max():.3e}')


if __name__ == '__main__':
    print(f'SciPy {scipy.__version__}, hydrostatic 2D, FP64, cold start, SuperLU COLAMD and Jacobi-BiCGSTAB')
    print('  n    rows   nnz(A)  nnz(L+U)*  ratio     asym  iter   true_relres   max_diff')
    for n in (16, 32, 64, 128):
        compare(n)
    print('* Count nnz(L) + nnz(U), diagonal counted in each factor. asym=||A-A.T||_F/||A||_F.')
    for dim in (2, 3):
        k = sum(sum(i*i for i in r) < 3.1**2 for r in product(range(-3, 4), repeat=dim))
        print(f'{dim}D regular interior, support=3.1h: {k} entries/row, '
              f'{(12*k+4)*1_000_000+4:,} CSR bytes per million unknowns (FP64, int32)')
