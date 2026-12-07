"""Regression tests: exterior Neumann problem on a unit sphere.

The exact solution is phi = h_n(kr) Y_n (n = 0 monopole, n = 1 dipole). Covers
the direct and the Burton-Miller formulation for continuous and discontinuous
P1 elements.
"""
import numpy as np
import pytest
import pyvista as pv
from scipy.special import spherical_jn, spherical_yn

from sdypy.model.acoustic_external import (AcousticExternalProblem, BEMSolver, Body,
                                           ContinuousAssembler,
                                           ContinuousP1Mesh, DiscontinuousAssembler,
                                           DiscontinuousP1Mesh, ElementIntegratorCollocation,
                                           Field, Mesh)

C0 = 343.0
FREQ = 150.0          # ka = 2.75 for a = 1 m


def icosphere(levels):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
                  [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    V /= np.linalg.norm(V, axis=1)[:, None]
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
                  [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                  [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for _ in range(levels):
        V = list(V)
        cache = {}
        newF = []

        def mid(i, j):
            key = (min(i, j), max(i, j))
            if key not in cache:
                m = (V[i] + V[j]) / 2
                V.append(m / np.linalg.norm(m))
                cache[key] = len(V) - 1
            return cache[key]

        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            newF += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        V = np.array(V)
        F = np.array(newF)
    return V, F


def hn(n, x, derivative=False):
    return (spherical_jn(n, x, derivative)
            + 1j * spherical_yn(n, x, derivative))


def Y(n, pts):
    if n == 0:
        return np.ones(len(pts))
    return pts[:, 2] / np.linalg.norm(pts, axis=1)


def setup(kind, levels, backend="numpy"):
    V, F = icosphere(levels)
    body = Body(V, F, Neumann_BC=np.ones(len(V), complex), Dirichlet_BC=None,
                freq=FREQ)
    mesh = Mesh(body, None, Field(c0=C0))
    integ = ElementIntegratorCollocation(k=mesh.k)
    if kind in ("C", "C_off_node"):
        colloc = "vertex" if kind == "C" else "off_node"
        asm = ContinuousAssembler(ContinuousP1Mesh(mesh, colloc), integ,
                                  backend=backend)
        dof_pts = mesh.mesh_nodes
    else:
        em = DiscontinuousP1Mesh(mesh)  # default shift 0.4 (BM O(h²))
        asm = DiscontinuousAssembler(em, integ, backend=backend)
        dof_pts = em.dof_coordinates
    solver = BEMSolver(asm)
    M = solver.assemble_matrices(ops=("S", "D", "Kp", "NReg"), verbose=False)
    return mesh, solver, M, dof_pts


def rel_errors(kind, levels=2, backend="numpy"):
    mesh, solver, M, dof_pts = setup(kind, levels, backend)
    ka = mesh.k
    errs = {}
    for n in (0, 1):
        phi_ex = hn(n, ka) * Y(n, dof_pts)
        mesh.Neumann_BC = ka * hn(n, ka, True) * Y(n, mesh.mesh_nodes)
        sols = {
            "direct": solver.solve_direct(M, verbose=False),
            "bm_1j": solver.solve_burton_miller(M, alpha=1j, verbose=False),
            "bm_ik": solver.solve_burton_miller(M, alpha=1j / ka,
                                                verbose=False),
        }
        for name, phi in sols.items():
            errs[(n, name)] = (np.linalg.norm(phi - phi_ex)
                               / np.linalg.norm(phi_ex))
    return errs


@pytest.fixture(scope="module")
def dc_errors():
    return rel_errors("DC")


@pytest.fixture(scope="module")
def c_errors():
    return rel_errors("C")


def test_jump_coefficient_exterior():
    """Exterior CBIE free term at convex vertices is 1 - Ω_int/4π > 0.5."""
    V, F = icosphere(2)
    body = Body(V, F, Neumann_BC=np.ones(len(V)), Dirichlet_BC=None,
                freq=FREQ)
    mesh = Mesh(body, None, Field(c0=C0))
    assert np.all(mesh.jump_coefficients > 0.5)
    assert np.all(mesh.jump_coefficients < 0.6)


@pytest.mark.parametrize("n", [0, 1])
@pytest.mark.parametrize("method", ["direct", "bm_1j", "bm_ik"])
def test_discontinuous(dc_errors, n, method):
    tol = {"direct": 0.015, "bm_1j": 0.02, "bm_ik": 0.015}[method]
    assert dc_errors[(n, method)] < tol


@pytest.mark.parametrize("kind", ["DC", "C_off_node"])
def test_bm_convergence_rate(kind):
    """Burton-Miller (alpha = i/k) converges O(h²).

    The error drops by about 4 from level 2 to level 3 (h halves). DC with
    shift 0.5 and continuous elements collocated at the vertices reach only ~2.
    """
    errs = {}
    for lv in (2, 3):
        mesh, solver, M, dof_pts = setup(kind, lv, backend="auto")
        ka = mesh.k
        for n in (0, 1, 2):
            pn = np.polynomial.legendre.Legendre.basis(n)(
                dof_pts[:, 2] / np.linalg.norm(dof_pts, axis=1))
            pn_nodes = np.polynomial.legendre.Legendre.basis(n)(
                mesh.mesh_nodes[:, 2] / np.linalg.norm(mesh.mesh_nodes, axis=1))
            mesh.Neumann_BC = ka * hn(n, ka, True) * pn_nodes
            phi = solver.solve_burton_miller(M, alpha=1j / ka, verbose=False)
            phi_ex = hn(n, ka) * pn
            errs[(lv, n)] = (np.linalg.norm(phi - phi_ex)
                             / np.linalg.norm(phi_ex))
    for n in (0, 1, 2):
        assert errs[(2, n)] / errs[(3, n)] > 3.3, (n, errs[(2, n)], errs[(3, n)])
        assert errs[(3, n)] < 0.006, (n, errs[(3, n)])


@pytest.mark.parametrize("n", [0, 1])
@pytest.mark.parametrize("method", ["direct", "bm_1j", "bm_ik"])
def test_continuous(c_errors, n, method):
    # Continuous P1 collocated at vertices: the HBIE is only approximately
    # valid at the C0 vertices, so BM is less accurate than with DC elements.
    tol = {"direct": 0.08, "bm_1j": 0.25, "bm_ik": 0.12}[method]
    assert c_errors[(n, method)] < tol


@pytest.mark.parametrize("kind", ["DC", "C_off_node"])
def test_field_close_to_surface(kind):
    """Near-singular quadrature in evaluate_field.

    At r = 1.02 (element size ~0.16) the plain rule alone gives an error above
    10 %.
    """
    mesh, solver, M, _ = setup(kind, 3, backend="auto")
    ka = mesh.k
    mesh.Neumann_BC = ka * hn(1, ka, True) * Y(1, mesh.mesh_nodes)
    solver.solve_burton_miller(M, alpha=1j / ka, verbose=False)
    d = np.random.default_rng(0).normal(size=(100, 3))
    pts = 1.02 * d / np.linalg.norm(d, axis=1)[:, None]
    exact = hn(1, 1.02 * ka) * Y(1, pts)

    def err(**kw):
        u = solver.evaluate_field(pts, verbose=False, **kw)
        return np.linalg.norm(u - exact) / np.linalg.norm(exact)

    assert err() < 0.01
    assert err(near_threshold=0) > 0.05
    # batching does not change the result
    assert np.isclose(err(batch_size=7), err(), rtol=1e-10)


@pytest.mark.parametrize("kind", ["continuous", "discontinuous"])
def test_problem_default_settings(kind):
    """AcousticExternalProblem is accurate with its default Burton-Miller.

    Continuous elements collocated at the vertices give an error above 20 %.
    """
    a = 0.15
    V, F = icosphere(2)
    k = 1.374 / a
    prob = AcousticExternalProblem(
        pv.PolyData.from_regular_faces(a * V, F), density=1.225, c0=C0,
        boundary_condition=Y(1, V), freq=k * C0 / (2 * np.pi),
        assembler_type=kind)
    phi, _ = prob.solve_problem(verbose=False)
    exact = hn(1, k * a) / (k * hn(1, k * a, True)) * Y(1, V)
    if kind == "discontinuous":
        exact = exact[F.ravel()]
    assert np.linalg.norm(phi - exact) < 0.03 * np.linalg.norm(exact)


def test_regularized_alpha():
    """alpha="regularized" works at low ka and at a resonance.

    It keeps BM at the direct level at low ka on an irregular mesh (i/k does
    not) and still removes the resonance at ka = pi.
    """
    V, F = icosphere(3)
    h = np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1).mean()
    V = V + 0.25 * h * np.random.default_rng(4).normal(size=V.shape) / 3**0.5
    V /= np.linalg.norm(V, axis=1)[:, None]
    mesh = Mesh(Body(V, F, Neumann_BC=np.ones(len(V), complex),
                     Dirichlet_BC=None, freq=FREQ), None, Field(c0=C0))
    asm = ContinuousAssembler(ContinuousP1Mesh(mesh, "off_node"),
                              ElementIntegratorCollocation(k=mesh.k))
    solver = BEMSolver(asm)

    def errors(ka):
        asm.set_k(ka)
        M = solver.assemble_matrices(("S", "D", "Kp", "NReg"), verbose=False)
        mesh.Neumann_BC = ka * hn(0, ka, True) * np.ones(len(V))
        sols = (solver.solve_direct(M, verbose=False),
                solver.solve_burton_miller(M, alpha="regularized",
                                           verbose=False),
                solver.solve_burton_miller(M, alpha=1j / ka, verbose=False))
        return [np.linalg.norm(s / hn(0, ka) - 1) / len(V)**0.5 for s in sols]

    direct, reg, ik = errors(0.1)
    assert reg < 1.5 * direct < ik
    direct, reg, _ = errors(np.pi)
    assert reg < 0.01 < direct
    with pytest.raises(ValueError):
        solver.solve_burton_miller({}, alpha="typo")
