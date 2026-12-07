"""Regression tests: mesh construction, units and wavenumber handling."""
import warnings

import numpy as np
import pytest

from sdypy.model.acoustic_external import (BEMSolver, Body, ContinuousAssembler,
                                           ContinuousP1Mesh, DiscontinuousAssembler,
                                           DiscontinuousP1Mesh, ElementIntegratorCollocation,
                                           Field, Mesh, box_mesh)
from tests.test_sphere_burton_miller import icosphere

OPS = ("S", "D", "Kp", "NReg")


@pytest.mark.parametrize("kind", ["C", "DC"])
def test_solution_is_independent_of_length_unit(kind):
    """Same ka, radius 1 m and 0.1 mm: φ/(a q) must not change."""
    V, F = icosphere(1)
    sol = []
    for a in (1.0, 1e-4):
        k = 2.0 / a
        mesh = Mesh(Body(a * V, F, (V[:, 2] + 1.0) / a, None,
                         freq=k * 343.0 / (2 * np.pi)), None, Field())
        integ = ElementIntegratorCollocation(mesh.k)
        asm = (ContinuousAssembler(ContinuousP1Mesh(mesh), integ) if kind == "C"
               else DiscontinuousAssembler(DiscontinuousP1Mesh(mesh), integ))
        solver = BEMSolver(asm)
        M = solver.assemble_matrices(OPS, verbose=False)
        sol.append(solver.solve_burton_miller(M, verbose=False))
    assert np.allclose(sol[0], sol[1], rtol=1e-6)


@pytest.mark.parametrize("divisions", [1, 2, 3, 5, 7])
def test_box_mesh_is_closed(divisions):
    """No duplicate nodes on shared edges (Euler: N = M/2 + 2)."""
    V, F = box_mesh((0.1, 0.2, 0.3), (0.3, 0.7, 1.1), divisions)
    assert len(F) == 12 * divisions**2
    assert len(V) == len(F) // 2 + 2


def test_peripheral_body_without_bc_is_rigid():
    V, F = icosphere(0)
    source = Body(V, F, np.ones(len(V)), None, freq=100.0)
    mesh = Mesh(source, [Body(V + 5.0, F, None, None)], Field())
    assert np.array_equal(mesh.Neumann_BC, np.repeat([1.0, 0.0], len(V)))
    source = Body(V, F, None, np.ones(len(V)), freq=100.0)
    with pytest.raises(ValueError, match="mix"):
        Mesh(source, [Body(V + 5.0, F, None, None)], Field())


def test_duplicate_nodes_warn():
    """Continuous elements warn on an unmerged mesh, and only there."""
    V, F = box_mesh((0.1, 0.2, 0.3), (0.3, 0.7, 1.1), 2)

    def mesh(V, F):
        return Mesh(Body(V, F, np.ones(len(V)), None, freq=100.0), None,
                    Field())

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ContinuousP1Mesh(mesh(V, F))
    unmerged = mesh(V[F].reshape(-1, 3), np.arange(F.size).reshape(-1, 3))
    with pytest.warns(UserWarning, match=f"{F.size - len(V)} duplicate"):
        ContinuousP1Mesh(unmerged)


def test_solution_at_nodes():
    """The solver stores φ and q and returns both at the mesh nodes."""
    V, F = icosphere(1)
    m = Mesh(Body(V, F, np.ones(len(V)), None, freq=100.0), None, Field())
    solver = BEMSolver(ContinuousAssembler(m,
                                           ElementIntegratorCollocation(m.k)))
    phi = solver.solve_direct(verbose=False)
    assert np.array_equal(solver.phi, phi)
    assert np.array_equal(solver.get_solution_at_geometric_nodes("phi"), phi)
    assert np.array_equal(solver.get_solution_at_geometric_nodes("q"),
                          m.Neumann_BC)


def test_wavenumber_mismatch_raises():
    V, F = icosphere(0)
    mesh = Mesh(Body(V, F, np.ones(len(V)), None, freq=100.0), None,
                Field())
    asm = ContinuousAssembler(mesh, ElementIntegratorCollocation(mesh.k))
    asm.integrator.k = 9.9
    with pytest.raises(ValueError, match="set_k"):
        asm.assemble("S", verbose=False)
    asm.set_k(9.9)
    asm.assemble("S", verbose=False)
