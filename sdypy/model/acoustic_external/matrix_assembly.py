"""Assembly of the collocation matrices."""
import threading

import numpy as np
from tqdm.auto import tqdm

from .elements import ContinuousP1Mesh, DiscontinuousP1Mesh
from .integrators import (OPERATORS, ElementIntegratorCollocation,
                          p1_gradients)
from .kernels import G, dG_dr
from .mesh import Mesh
from .quadrature import (duffy_rule,
                         gauss_legendre_1d,
                         map_to_physical_batch_rules,
                         map_to_physical_triangle_batch,
                         shape_functions_P1,
                         standard_triangle_quad)

try:
    import numba
except ImportError:                 # optional dependency
    numba = None
else:
    from . import _numba_backend as numba_backend

BACKENDS = ("auto", "numba", "numpy")


def _resolve_backend(backend: str) -> str:
    """Replace "auto" by "numba" if it is installed, else by "numpy"."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if backend == "auto":
        return "numpy" if numba is None else "numba"
    if backend == "numba" and numba is None:
        raise ImportError("backend='numba' needs numba: "
                          "pip install sdypy-model[fast]")
    return backend


def _near_elements(integrator, m, grad_N, local, ops, x, n_x, near,
                   y_reg, w_reg, N_reg, own=-1) -> None:
    """Add the near elements of one row to ``local``; ``own`` contains x."""
    res = integrator.near_block(ops, x, n_x, y_reg[near], w_reg[near], N_reg,
                                m.v0[near], m.e1[near], m.e2[near],
                                m.n_hat[near], grad_N[near],
                                in_plane=near == own)
    for op in ops:
        local[op][near] += res[op]


class _CollocationAssembler:
    """Common part of the collocation assemblers.

    Holds the options and the quadrature data, changes the frequency and
    selects the backend. ``kind`` names the row kernel: "c", "off_node" or
    "dc".
    """
    kind: str

    def __init__(self, element_mesh, integrator, quad_order, near_threshold,
                 backend, n_threads):
        self.element_mesh = element_mesh
        self.mesh = element_mesh.mesh
        self.integrator = integrator
        self.quad_order = quad_order
        self.near_threshold = near_threshold
        self.backend = _resolve_backend(backend)
        self.n_threads = n_threads
        self.num_dofs = element_mesh.num_dofs

        # Standard rule on all elements; independent of k
        m = self.mesh
        xi_eta, w = standard_triangle_quad(quad_order)
        self._N_reg = shape_functions_P1(xi_eta)                  # (Q, 3)
        self._y_reg, a2 = map_to_physical_triangle_batch(xi_eta, m.v0, m.e1,
                                                         m.e2)    # (M, Q, 3)
        self._w_reg = w[None, :] * a2[:, None]                    # (M, Q)
        self._grad_N = p1_gradients(m.v0, m.e1, m.e2)
        self._pack = None                # numba packed arrays (lazy)

    def set_k(self, k: float) -> None:
        """Set a new wavenumber and reuse the geometry (frequency sweeps).

        Parameters
        ----------
        k : float
            Wavenumber.

        Notes
        -----
        This also changes the mesh and the integrator, which other assemblers
        may share. Boundary data and matrices assembled before stay as they
        are: assemble again, and update boundary data that depend on the
        frequency.
        """
        self.integrator.k = k
        self.mesh.k = k
        self.mesh.freq = k * self.mesh.c0 / (2.0 * np.pi)

    def set_frequency(self, freq: float) -> None:
        """Set a new frequency and reuse the geometry (see ``set_k``).

        Parameters
        ----------
        freq : float
            Frequency in Hz.
        """
        self.set_k(2.0 * np.pi * freq / self.mesh.c0)

    def assemble(self, operator: str, verbose: bool = True) -> np.ndarray:
        """Assemble the matrix of one boundary operator.

        Parameters
        ----------
        operator : {"S", "D", "Kp", "NReg"}
            Operator (see ``ElementIntegratorCollocation``).
        verbose : bool, default True
            Show a progress bar.

        Returns
        -------
        ndarray, shape (num_dofs, num_dofs)
            Dense complex matrix.

        Raises
        ------
        ValueError
            See ``assemble_many``.
        """
        return self.assemble_many((operator,), verbose=verbose)[operator]

    def assemble_many(self,
                      ops: tuple[str, ...] = ("S", "D", "Kp", "NReg"),
                      verbose: bool = True) -> dict[str, np.ndarray]:
        """Assemble several operator matrices in one pass.

        r, G and dG/dr are computed once and shared by the operators.

        Parameters
        ----------
        ops : tuple of str, default ("S", "D", "Kp", "NReg")
            Operators (see ``ElementIntegratorCollocation``).
        verbose : bool, default True
            Show a progress bar.

        Returns
        -------
        dict of str to ndarray, shape (num_dofs, num_dofs)
            Dense complex matrix of each operator.

        Raises
        ------
        ValueError
            Unknown operator, or the integrator and the mesh have different
            wavenumbers.
        """
        ops = tuple(dict.fromkeys(ops))
        bad = [op for op in ops if op not in OPERATORS]
        if bad:
            raise ValueError(f"Unknown operator(s) {bad}")
        if not np.isclose(self.integrator.k, self.mesh.k, rtol=1e-9, atol=0.0):
            raise ValueError(f"integrator.k = {self.integrator.k} differs "
                             f"from mesh.k = {self.mesh.k}. Change the "
                             f"frequency with set_k or set_frequency.")
        if self.backend == "numba":
            return self._assemble_numba(ops, verbose)
        return self._assemble_numpy(ops, verbose)

    def _assemble_numba(self, ops, verbose) -> dict[str, np.ndarray]:
        """Run the numba row kernel in a worker thread.

        The kernel (compiled with ``nogil=True``) runs over all rows at once,
        and this thread polls the per-row ``done`` flags to drive tqdm.
        Splitting the rows into chunks instead would add a thread barrier per
        chunk (≈ 4 ms each on a hybrid P/E-core CPU).
        """
        if self._pack is None:
            self._pack = numba_backend.pack(self)
        n_threads = numba.get_num_threads()
        if self.n_threads is not None:
            n_threads = min(int(self.n_threads),
                            numba.config.NUMBA_NUM_THREADS)
        done = np.zeros(self.num_dofs, dtype=np.uint8)
        result, err = {}, []

        def work():
            try:
                # thread-local setting: the caller's value is not changed
                numba.set_num_threads(n_threads)
                result.update(numba_backend.assemble(self, ops, self._pack,
                                                     done=done))
            except BaseException as exc:      # re-raised below
                err.append(exc)

        worker = threading.Thread(target=work, daemon=True)
        with tqdm(total=self.num_dofs, disable=not verbose,
                  desc=f"Assembling {'/'.join(ops)} (numba)") as bar:
            worker.start()
            shown = 0
            while worker.is_alive():
                worker.join(0.1)
                n = int(np.count_nonzero(done))
                bar.update(n - shown)
                shown = n
        if err:
            raise err[0]
        return result

    def _assemble_numpy(self, ops, verbose) -> dict[str, np.ndarray]:
        """Assemble with NumPy (reference path); defined by the subclasses."""
        raise NotImplementedError


class ContinuousAssembler(_CollocationAssembler):
    """Collocation assembler for continuous P1 elements.

    Parameters
    ----------
    mesh : ContinuousP1Mesh or Mesh
        Element mesh. A bare ``Mesh`` is wrapped with the default options.
    integrator : ElementIntegratorCollocation
        Element integrator, with the same wavenumber as the mesh.
    quad_order : {1, 3, 7}, default 7
        Number of points of the standard triangle rule.
    near_threshold : float, default 2.0
        Elements whose centroid is closer than this factor times their longest
        edge are integrated with the near-singular rule.
    backend : {"auto", "numba", "numpy"}, default "auto"
        "numba" uses compiled multi-core kernels (extra
        ``sdypy-model[fast]``), "numpy" the reference path. "auto" uses numba
        if it is installed.
    n_threads : int, optional
        Number of threads of the numba backend, limited to the maximum of
        numba. By default numba's own setting (all cores).

    Attributes
    ----------
    num_dofs : int
        Number of rows and columns of the matrices.

    Raises
    ------
    ValueError
        Unknown backend.
    ImportError
        ``backend="numba"``, but numba is not installed.
    """

    def __init__(self,
                 mesh: ContinuousP1Mesh | Mesh,
                 integrator: ElementIntegratorCollocation,
                 quad_order: int = 7,
                 near_threshold: float = 2.0,
                 backend: str = "auto",
                 n_threads: int | None = None):
        if isinstance(mesh, Mesh):
            mesh = ContinuousP1Mesh(mesh)
        super().__init__(mesh, integrator, quad_order, near_threshold,
                         backend, n_threads)
        self.kind = "c"
        if mesh.off_node_mesh is not None:
            # Off-node collocation uses the discontinuous row assembly. The
            # edge terms cancel between elements for a continuous field.
            self.kind = "off_node"
            self._off_node = DiscontinuousAssembler(
                mesh.off_node_mesh, integrator, quad_order=quad_order,
                near_threshold=near_threshold, edge_terms=False,
                backend="numpy")

    def _assemble_numpy(self, ops, verbose) -> dict[str, np.ndarray]:
        """Assemble with NumPy (reference path).

        Elements around the node use the Duffy rule (K' is zero there), near
        elements the closed-form rule and all others the standard rule.
        """
        if self.kind == "off_node":
            return self._assemble_off_node(ops, verbose)
        m = self.mesh
        Nn, Ne = m.num_nodes, m.num_elements
        A = {op: np.zeros((Nn, Nn), dtype=np.complex128) for op in ops}
        conn = m.mesh_elements
        conn_flat = conn.ravel()
        thr = self.near_threshold * m.char_length
        grad_N = self._grad_N
        y_reg, w_reg, N_reg = self._y_reg, self._w_reg, self._N_reg
        duffy_ref = [duffy_rule(n_leg=10, sing_vert_int=loc)
                     for loc in range(3)]
        duffy_xi = np.stack([d[0] for d in duffy_ref])     # (3, Q, 2)
        duffy_w = np.stack([d[1] for d in duffy_ref])      # (3, Q)
        # K' on elements through x: zero with the facet normal (r_hat.n = 0);
        # the averaged nodal normal would give a log-divergent integral.
        ops_sing = tuple(op for op in ops if op != "Kp")
        local = {op: np.zeros((Ne, 3), dtype=np.complex128) for op in ops}

        for node_idx in tqdm(range(Nn), desc=f"Assembling {'/'.join(ops)}",
                             disable=not verbose):
            x = m.mesh_nodes[node_idx]
            n_x = m.node_n_hat[node_idx]
            sing = m.node_in_el[node_idx]
            d = np.linalg.norm(m.centroids - x, axis=1)
            near_mask = d < thr
            near_mask[sing] = False
            reg_mask = ~near_mask
            reg_mask[sing] = False
            near = np.flatnonzero(near_mask)
            reg = np.flatnonzero(reg_mask)
            for op in ops:
                local[op][:] = 0.0

            if reg.size:
                res = self.integrator.fused_block(ops, x, n_x, y_reg[reg],
                                                  w_reg[reg], N_reg,
                                                  m.n_hat[reg], grad_N[reg])
                for op in ops:
                    local[op][reg] = res[op]

            if near.size:
                _near_elements(self.integrator, m, grad_N, local, ops, x, n_x,
                               near, y_reg, w_reg, N_reg)

            if sing.size and ops_sing:
                locs = np.argmax(conn[sing] == node_idx, axis=1)
                y, wp, Nq = map_to_physical_batch_rules(
                    duffy_xi[locs], m.v0[sing], m.e1[sing], m.e2[sing],
                    duffy_w[locs])
                res = self.integrator.fused_block(ops_sing, x, n_x, y, wp, Nq,
                                                  m.n_hat[sing], grad_N[sing])
                for op in ops_sing:
                    local[op][sing] += res[op]

            for op in ops:
                vals = local[op].ravel()
                A[op][node_idx] = (np.bincount(conn_flat, vals.real, Nn)
                                   + 1j * np.bincount(conn_flat, vals.imag, Nn))
        return A

    def _assemble_off_node(self, ops, verbose) -> dict[str, np.ndarray]:
        """Off-node rows: mean over the interior points around each node."""
        Nn = self.num_dofs
        conn = self.mesh.mesh_elements.ravel()
        weight = 1.0 / np.bincount(conn, minlength=Nn)
        A = {op: np.zeros((Nn, Nn), dtype=np.complex128) for op in ops}
        for row, local in self._off_node.iter_rows(ops, verbose):
            node = conn[row]
            for op in ops:
                vals = local[op].ravel() * weight[node]
                A[op][node] += (np.bincount(conn, vals.real, Nn)
                                + 1j * np.bincount(conn, vals.imag, Nn))
        return A


class DiscontinuousAssembler(_CollocationAssembler):
    """Collocation assembler for discontinuous P1 elements.

    The collocation points lie inside the elements, so no Duffy rule is needed.

    Parameters
    ----------
    mesh : DiscontinuousP1Mesh
        Element mesh.
    integrator : ElementIntegratorCollocation
        Element integrator, with the same wavenumber as the mesh.
    quad_order : {1, 3, 7}, default 7
        Number of points of the standard triangle rule.
    near_threshold : float, default 2.0
        Elements whose centroid is closer than this factor times their longest
        edge are integrated with the near-singular rule.
    edge_terms : bool, default True
        Add the edge line integrals from the integration by parts to NReg. They
        do not cancel between elements for discontinuous fields.
    backend : {"auto", "numba", "numpy"}, default "auto"
        "numba" uses compiled multi-core kernels (extra
        ``sdypy-model[fast]``), "numpy" the reference path. "auto" uses numba
        if it is installed.
    n_threads : int, optional
        Number of threads of the numba backend, limited to the maximum of
        numba. By default numba's own setting (all cores).

    Attributes
    ----------
    num_dofs : int
        Number of rows and columns of the matrices.

    Raises
    ------
    ValueError
        Unknown backend.
    ImportError
        ``backend="numba"``, but numba is not installed.
    """
    kind = "dc"

    def __init__(self,
                 mesh: DiscontinuousP1Mesh,
                 integrator: ElementIntegratorCollocation,
                 quad_order: int = 7,
                 near_threshold: float = 2.0,
                 edge_terms: bool = True,
                 backend: str = "auto",
                 n_threads: int | None = None):
        super().__init__(mesh, integrator, quad_order, near_threshold,
                         backend, n_threads)
        self.edge_terms = edge_terms
        if edge_terms:
            self._build_edge_table()

    def _assemble_numpy(self, ops, verbose) -> dict[str, np.ndarray]:
        """Assemble with NumPy (reference path, see ``iter_rows``)."""
        A = {op: np.zeros((self.num_dofs, self.num_dofs),
                          dtype=np.complex128) for op in ops}
        for row, local in self.iter_rows(ops, verbose):
            for op in ops:
                A[op][row] = local[op].ravel()
        return A

    def iter_rows(self, ops: tuple[str, ...], verbose: bool = True):
        """Compute the matrix rows one by one (NumPy path).

        Near elements, including the one that contains the collocation point,
        use the closed-form rule and all others the standard rule. NReg also
        gets the edge terms if ``edge_terms`` is set.

        Parameters
        ----------
        ops : tuple of str
            Operators (see ``ElementIntegratorCollocation``).
        verbose : bool, default True
            Show a progress bar.

        Yields
        ------
        row : int
            Index of the collocation point.
        local : dict of str to ndarray, shape (M, 3)
            Element contributions of each operator. The arrays are reused:
            consume them before the next iteration.
        """
        m = self.mesh
        em = self.element_mesh
        Ne = m.num_elements
        thr = self.near_threshold * m.char_length
        grad_N = self._grad_N
        local = {op: np.zeros((Ne, 3), dtype=np.complex128) for op in ops}
        edges = "NReg" in ops and self.edge_terms

        for row in tqdm(range(self.num_dofs),
                        desc=f"Assembling {'/'.join(ops)} (discontinuous)",
                        disable=not verbose):
            x = em.collocation_points[row]
            n_x = em.collocation_normals[row]
            own = row // 3              # element containing x

            d = np.linalg.norm(m.centroids - x, axis=1)
            near_mask = d < thr
            near_mask[own] = True  # own element always handled as near
            reg = np.flatnonzero(~near_mask)
            near_all = np.flatnonzero(near_mask)
            for op in ops:
                local[op][:] = 0.0

            _near_elements(self.integrator, m, grad_N, local, ops, x, n_x,
                           near_all, self._y_reg, self._w_reg,
                           self._N_reg, own)

            # regular elements
            if reg.size:
                res = self.integrator.fused_block(ops, x, n_x,
                                                  self._y_reg[reg],
                                                  self._w_reg[reg],
                                                  self._N_reg, m.n_hat[reg],
                                                  grad_N[reg])
                for op in ops:
                    local[op][reg] = res[op]

            # edge terms (NReg)
            if edges:
                if near_all.size:
                    local["NReg"][near_all] += self._edge(x, n_x, near_all,
                                                          near=True)
                if reg.size:
                    local["NReg"][reg] += self._edge_regular_all(x, n_x)[reg]

            yield row, local

    def _build_edge_table(self, n_gauss: int = 6) -> None:
        """Unique-edge data for the edge integrals on regular elements.

        Each interior edge is shared by two elements, which traverse it in
        opposite directions. The line integral is computed once per unique edge
        (from the lower to the higher node index), and the orientation is
        applied when it is scattered to the elements.
        """
        m = self.mesh
        conn = m.mesh_elements
        start = conn
        end = np.roll(conn, -1, axis=1)
        lo = np.minimum(start, end)
        hi = np.maximum(start, end)
        keys = lo.astype(np.int64) * (m.num_nodes + 1) + hi
        uniq, edge_id = np.unique(keys.ravel(), return_inverse=True)
        self._edge_id = edge_id.reshape(conn.shape)            # (Ne, 3)
        canon = start == lo                                     # (Ne, 3)
        self._edge_sign = np.where(canon, 1.0, -1.0)
        # canonical: (E0 -> start node, E1 -> end node);
        # reversed:  (-E1 -> start node, -E0 -> end node)
        self._edge_first = np.where(canon, 0, 1)

        va = m.mesh_nodes[uniq // (m.num_nodes + 1)]
        vb = m.mesh_nodes[uniq % (m.num_nodes + 1)]
        dv = vb - va
        L = np.linalg.norm(dv, axis=1)
        t = dv / L[:, None]
        g_s, g_w = gauss_legendre_1d(n_gauss)
        y = va[:, None, :] + g_s[None, :, None] * dv[:, None, :]   # (Eu,P,3)
        self._eu_t = t
        self._eu_y = y
        self._eu_c = np.cross(y, t[:, None, :])                    # y x t
        self._eu_wL = g_w[None, :] * L[:, None]
        self._eu_s = g_s

    def _edge_regular_all(self, x: np.ndarray, n_x: np.ndarray) -> np.ndarray:
        """Edge integrals with the regular Gauss rule, shape (M, 3).

        Uses d·(t × n_x) = t·(n_x × x) - (y × t)·n_x with d = x - y.
        """
        k = self.integrator.k
        d = x[None, None, :] - self._eu_y
        r = np.sqrt(np.einsum("epi,epi->ep", d, d))
        dGr = dG_dr(r, G(r, k), k)
        proj = (self._eu_t @ np.cross(n_x, x))[:, None] - self._eu_c @ n_x
        f = -dGr / r * proj * self._eu_wL                         # (Eu, P)
        E = np.stack([f @ (1.0 - self._eu_s), f @ self._eu_s], axis=1)
        sign = self._edge_sign
        first = self._edge_first
        ca = sign * E[self._edge_id, first]                       # (Ne, 3)
        cb = sign * E[self._edge_id, 1 - first]
        out = ca.astype(np.complex128)
        out += np.roll(cb, 1, axis=1)   # end node of edge a is node a+1
        return out

    def _edge(self, x: np.ndarray, n_x: np.ndarray, elems: np.ndarray,
              near: bool) -> np.ndarray:
        """Edge integrals for the elements ``elems``, shape (K, 3)."""
        return self.integrator.edge_terms(x, n_x,
                                          self.mesh.v0[elems],
                                          self.mesh.e1[elems],
                                          self.mesh.e2[elems],
                                          near=near,
                                          n_gauss=10 if near else 6)
