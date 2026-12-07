"""Numba assembly against the NumPy reference path."""
import numpy as np
import pytest

pytest.importorskip("numba")

from sdypy.model.acoustic_external import (                        # noqa: E402
    Body, ContinuousAssembler, ContinuousP1Mesh, DiscontinuousAssembler,
    DiscontinuousP1Mesh, ElementIntegratorCollocation, Field, Mesh)
from sdypy.model.acoustic_external import _numba_backend as nb     # noqa: E402
from sdypy.model.acoustic_external.matrix_assembly import _resolve_backend  # noqa: E402
from tests.test_sphere_burton_miller import icosphere              # noqa: E402


def rel_err(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    scale = max(np.abs(b).max(), 1e-300)
    return np.abs(a - b).max() / scale


def _dc_assembler(levels, edges):
    V, F = icosphere(levels)
    m = Mesh(Body(V, F, np.ones(len(V), complex), None, freq=300.0),
             None, Field())
    em = DiscontinuousP1Mesh(m)
    return DiscontinuousAssembler(em, ElementIntegratorCollocation(m.k),
                                  edge_terms=edges, backend="numpy")


@pytest.mark.parametrize("edges", [True, False])
def test_assemble_dc_matches_numpy(edges):
    asm = _dc_assembler(1, edges)
    ref = asm.assemble_many(nb.OP_ORDER, verbose=False)
    got = nb.assemble(asm, nb.OP_ORDER)
    for op in nb.OP_ORDER:
        r, g = ref[op], got[op]
        assert r.shape == g.shape
        assert np.all(np.isfinite(g)), op
        assert rel_err(g, r) < 1e-12, op


def _c_assembler(levels, collocation="vertex"):
    V, F = icosphere(levels)
    m = Mesh(Body(V, F, np.ones(len(V), complex), None, freq=300.0),
             None, Field())
    return ContinuousAssembler(ContinuousP1Mesh(m, collocation),
                               ElementIntegratorCollocation(m.k),
                               backend="numpy")


def test_assemble_c_matches_numpy():
    asm = _c_assembler(2)
    ref = asm.assemble_many(nb.OP_ORDER, verbose=False)
    got = nb.assemble(asm, nb.OP_ORDER)
    for op in nb.OP_ORDER:
        assert got[op].shape == ref[op].shape
        assert np.all(np.isfinite(got[op])), op
        assert rel_err(got[op], ref[op]) < 1e-12, op


def test_assemble_off_node_matches_numpy():
    """Off-node collocation: numba vs NumPy, serial vs parallel, backend."""
    asm = _c_assembler(1, "off_node")
    ref = asm.assemble_many(nb.OP_ORDER, verbose=False)
    par = nb.assemble(asm, nb.OP_ORDER)
    ser = nb.assemble(asm, nb.OP_ORDER, parallel=False)
    asm.backend = "numba"
    via_asm = asm.assemble_many(("NReg", "S"), verbose=True)
    for op in nb.OP_ORDER:
        assert np.all(np.isfinite(par[op])), op
        assert rel_err(par[op], ref[op]) < 1e-12, op
        assert np.array_equal(ser[op], par[op]), op
    for op in ("NReg", "S"):
        assert rel_err(via_asm[op], ref[op]) < 1e-12, op


def test_backend_resolution():
    assert _resolve_backend("auto") == "numba"
    assert _resolve_backend("numba") == "numba"
    assert _resolve_backend("numpy") == "numpy"
    with pytest.raises(ValueError):
        _resolve_backend("cuda")
