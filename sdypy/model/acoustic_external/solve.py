"""Solution of the boundary integral equations and field evaluation."""
import numpy as np
from tqdm.auto import tqdm

from .._deprecation import DeprecatedAttribute
from .analytic import green_remainder, singular_part
from .kernels import G, dG_dn_y, dG_dr, r_vec
from .matrix_assembly import (ContinuousAssembler,
                              DiscontinuousAssembler)
from .quadrature import (map_to_physical_triangle_batch,
                         shape_functions_P1,
                         standard_triangle_quad)


class BEMSolver:
    """Boundary element solver for exterior acoustic problems.

    The boundary data of the mesh decide what is solved for: the pressure φ if
    Neumann data q = ∂φ/∂n are given, and q if Dirichlet data φ are given.

    Parameters
    ----------
    assembler : ContinuousAssembler or DiscontinuousAssembler
        Assembler of the operator matrices.

    Attributes
    ----------
    assembler : ContinuousAssembler or DiscontinuousAssembler
        Assembler of the operator matrices.
    element_mesh : ContinuousP1Mesh or DiscontinuousP1Mesh
        Element mesh of the assembler.
    mesh : Mesh
        Geometric mesh.
    interior_collocation : bool
        True if the collocation points lie inside the elements.
    phi : ndarray, shape (num_dofs,)
        Pressure φ at the DOFs. Set by the solve methods.
    q : ndarray, shape (num_dofs,)
        Normal derivative q = ∂φ/∂n at the DOFs. Set by the solve methods.
    """

    potential_BC = DeprecatedAttribute("phi")
    velocity_BC = DeprecatedAttribute("q")

    def __init__(self, assembler: ContinuousAssembler | DiscontinuousAssembler):
        self.assembler = assembler
        self.element_mesh = assembler.element_mesh
        self.mesh = assembler.mesh

        # Collocation points inside flat elements (not at the DOF nodes)
        self.interior_collocation = assembler.kind != "c"

    def assemble_matrices(self,
                          ops: tuple[str, ...] = ("S","D","Kp","NReg"),
                          verbose: bool = True,
                          ) -> dict[str, np.ndarray]:
        """Assemble operator matrices.

        Parameters
        ----------
        ops : tuple of str, default ("S", "D", "Kp", "NReg")
            Operators (see ``ElementIntegratorCollocation``).
        verbose : bool, default True
            Show a progress bar.

        Returns
        -------
        dict of str to ndarray, shape (num_dofs, num_dofs)
            Matrix of each operator.
        """
        # One fused pass over all operators (shared kernel evaluations).
        return self.assembler.assemble_many(tuple(ops), verbose=verbose)

    def solve_direct(self,
                     matrices: dict[str, np.ndarray] | None = None,
                     jump_coeff: float | np.ndarray | None = None,
                     verbose: bool = True) -> np.ndarray:
        """Solve the boundary integral equation (D - C) φ = S q.

        This equation fails near the fictitious resonances. Use
        ``solve_burton_miller`` there.

        Parameters
        ----------
        matrices : dict of str to ndarray, optional
            Matrices "S" and "D". Assembled if not given.
        jump_coeff : float or ndarray, shape (num_dofs,), optional
            Free-term coefficients C, one per matrix row. By default 0.5 for
            interior collocation points and ``mesh.jump_coefficients`` at
            nodes.
        verbose : bool, default True
            Show a progress bar.

        Returns
        -------
        ndarray, shape (num_dofs,)
            Unknown boundary quantity at the DOFs: φ for Neumann data, q for
            Dirichlet data.
        """
        if matrices is None:
            matrices = self.assemble_matrices(ops=("S","D"), verbose=verbose)

        C = self._build_jump_matrix(jump_coeff)
        return self._solve(matrices["D"] - C, matrices["S"])

    def solve_burton_miller(self,
                            matrices: dict[str, np.ndarray] | None = None,
                            jump_coeff: float | np.ndarray | None = None,
                            alpha: complex | str = "regularized",
                            verbose: bool = True,
                            hbie_jump: float | np.ndarray = 0.5,
                            ) -> np.ndarray:
        """Solve the Burton-Miller equation, free of fictitious resonances.

        It combines the boundary integral equation and its normal derivative::

            [(D - C) + α N] φ = [S + α (C_h + K')] q

        Parameters
        ----------
        matrices : dict of str to ndarray, optional
            Matrices "S", "D", "Kp" (K') and "NReg" (N). Assembled if not
            given.
        jump_coeff : float or ndarray, shape (num_dofs,), optional
            Free-term coefficients C, one per matrix row. By default 0.5 for
            interior collocation points and ``mesh.jump_coefficients`` at
            nodes.
        alpha : complex or "regularized", default "regularized"
            Coupling parameter α. "regularized" uses ``regularized_alpha`` and
            needs a closed mesh. Give a number for open meshes, e.g. i/k.
        verbose : bool, default True
            Show a progress bar.
        hbie_jump : float or ndarray, shape (num_dofs,), default 0.5
            Free-term coefficients C_h of the normal-derivative equation.

        Returns
        -------
        ndarray, shape (num_dofs,)
            Unknown boundary quantity at the DOFs: φ for Neumann data, q for
            Dirichlet data.

        Raises
        ------
        ValueError
            Unknown name for ``alpha``, or "regularized" on a mesh that is not
            closed or not consistently oriented.

        Notes
        -----
        C and C_h are both 0.5 on smooth surfaces. For collocation at the
        nodes, C follows the solid angle of the faceted mesh. K' uses the facet
        normal on the elements around the node, where it is zero. This is
        consistent with C_h = 0.5.
        """
        if isinstance(alpha, str):
            if alpha != "regularized":
                raise ValueError(f"alpha must be a number or 'regularized', "
                                 f"got {alpha!r}")
            alpha = self.regularized_alpha()

        if matrices is None:
            matrices = self.assemble_matrices(ops=("S","D","Kp","NReg"),
                                             verbose=verbose)

        C = self._build_jump_matrix(jump_coeff)
        Ch = self._free_term(hbie_jump)
        return self._solve(matrices["D"] - C + alpha * matrices["NReg"],
                           matrices["S"] + alpha * (Ch + matrices["Kp"]))

    def _solve(self, A_phi: np.ndarray, A_q: np.ndarray) -> np.ndarray:
        """Solve A_phi φ = A_q q for the quantity that is not prescribed.

        Stores both as attributes ``phi`` and ``q``.
        """
        to_dofs = self.element_mesh.map_bc_from_geometric
        if self.mesh.Dirichlet_BC is not None:
            phi = to_dofs(self.mesh.Dirichlet_BC)
            solution = q = np.linalg.solve(A_q, A_phi @ phi)
        elif self.mesh.Neumann_BC is not None:
            q = to_dofs(self.mesh.Neumann_BC)
            solution = phi = np.linalg.solve(A_phi, A_q @ q)
        else:
            raise ValueError("No boundary condition values provided.")
        self.phi = phi
        self.q = q
        return solution

    def regularized_alpha(self) -> complex:
        """Burton-Miller coupling α = ik / (k² + μ) (Langrenne et al., 2015).

        Returns
        -------
        complex
            Coupling parameter for the current wavenumber.

        Raises
        ------
        ValueError
            The mesh is not closed or not consistently oriented.

        Notes
        -----
        α = i/k grows without bound as k tends to 0, and the error of the
        hypersingular equation then dominates. Here α tends to 0 instead
        (direct formulation), and to i/k at high k.

        μ = (π/a)², with a the radius of the sphere of equal volume. π/a is a
        lower bound for the first fictitious wavenumber of any body
        (Faber-Krahn inequality), so α is at least half of i/k where fictitious
        resonances can occur.
        """
        m = self.mesh
        area_vec = 0.5 * np.cross(m.e1, m.e2)
        area = np.linalg.norm(area_vec, axis=1).sum()
        volume = abs(np.einsum("ei,ei->", m.v0 - m.v0.mean(axis=0),
                               area_vec)) / 3.0
        if (np.linalg.norm(area_vec.sum(axis=0)) > 1e-6 * area
                or volume < 1e-9 * area**1.5):
            raise ValueError("alpha='regularized' needs a closed mesh with "
                             "consistently oriented triangles; pass a number "
                             "instead")
        mu = np.pi**2 * (4.0 * np.pi / (3.0 * volume)) ** (2.0 / 3.0)
        return 1j * m.k / (m.k**2 + mu)

    def evaluate_field(self,
                       field_points: np.ndarray,
                       phi: np.ndarray | None = None,
                       q: np.ndarray | None = None,
                       quad_order: int = 3,
                       verbose: bool = True,
                       batch_size: int = 2000,
                       near_threshold: float = 2.0) -> np.ndarray:
        """Evaluate the pressure at points in the medium.

        An incident wave is not included: add it to get the total pressure.

        Parameters
        ----------
        field_points : ndarray, shape (P, 3)
            Points outside the bodies.
        phi : ndarray, shape (num_dofs,), optional
            Pressure at the DOFs. By default from the last solution.
        q : ndarray, shape (num_dofs,), optional
            Normal derivative of the pressure at the DOFs. By default from the
            last solution.
        quad_order : {1, 3, 7}, default 3
            Number of points of the standard triangle rule.
        verbose : bool, default True
            Show a progress bar.
        batch_size : int, default 2000
            Number of field points per batch. Reduce it if memory is tight.
        near_threshold : float, default 2.0
            Elements whose centroid is closer to the field point than this
            factor times their longest edge are integrated with closed-form
            singular integrals. Without them the field close to the surface is
            wrong. 0 disables them.

        Returns
        -------
        ndarray, shape (P,)
            Complex pressure at the points.

        Raises
        ------
        ValueError
            ``phi`` or ``q`` is not given and there is no solution yet.

        Notes
        -----
        Peak memory is about 150 bytes times ``batch_size``, the number of
        elements and ``quad_order``: 0.9 GB per 1000 elements by default.
        """
        if phi is None:
            try:
                phi = self.phi
            except AttributeError:
                raise ValueError("No boundary pressure: pass phi or run a "
                                 "solve method first.")

        if q is None:
            try:
                q = self.q
            except AttributeError:
                raise ValueError("No boundary normal derivative: pass q or "
                                 "run a solve method first.")

        # Set up quadrature
        xi_eta, w = standard_triangle_quad(quad_order)
        Nq = shape_functions_P1(xi_eta)
        yq, a2 = map_to_physical_triangle_batch(xi_eta,
                                               self.mesh.v0,
                                               self.mesh.e1,
                                               self.mesh.e2)
        # w_phys: (E, Q)
        w_phys = (w[None, :, None] * a2[:, None, None])[:, :, 0]

        # Pre-compute weighted DOF values at quadrature points for all elements.
        # phi_wq[e, q] = (Nq @ phi_elem)[q] * w_phys[e, q]  (complex)
        # q_wq  [e, q] = (Nq @ q_elem)  [q] * w_phys[e, q]  (complex)
        phi_el = phi[self.element_mesh.element_to_dof]      # (E, 3)
        q_el   = q[self.element_mesh.element_to_dof]
        phi_wq = (phi_el @ Nq.T) * w_phys
        q_wq   = (q_el @ Nq.T) * w_phys

        # Normal vectors: (E, 1, 3) for broadcasting with (B, E, Q, 3)
        ny_b = self.mesh.n_hat[:, None, :]   # (E, 1, 3)
        centroids = self.mesh.centroids
        thr2 = (near_threshold * self.mesh.char_length) ** 2

        M = field_points.shape[0]
        u = np.zeros(M, dtype=complex)

        n_batches = (M + batch_size - 1) // batch_size
        for i in tqdm(range(n_batches),
                      desc="Evaluating field",
                      disable=not verbose):
            start = i * batch_size
            end   = min(start + batch_size, M)
            fp    = field_points[start:end]          # (B, 3)

            # Kernels: (B, E, Q) — vectorised over all elements at once
            r_norm, r_hat = r_vec(fp[:, None, None, :],
                                  yq[None, :, :, :])[1:]

            Gvals = G(r_norm, self.mesh.k)
            dGr   = dG_dr(r_norm, Gvals, self.mesh.k)
            dGdnY = dG_dn_y(r_hat, dGr, ny_b[None, :, :, :])

            # Near (point, element) pairs: left out here, added below
            d2 = (np.sum(fp**2, axis=1)[:, None] + np.sum(centroids**2, axis=1)
                  - 2.0 * fp @ centroids.T)                 # (B, E)
            pts, els = np.nonzero(d2 < thr2)
            Gvals[pts, els] = 0.0
            dGdnY[pts, els] = 0.0

            # Sum over all elements and quadrature points in one step
            u[start:end] = (  np.einsum('beq,eq->b', dGdnY, phi_wq)
                            - np.einsum('beq,eq->b', Gvals,  q_wq))
            for j in range(0, len(pts), 10000):
                p, e = pts[j:j + 10000], els[j:j + 10000]
                np.add.at(u, start + p,
                          self._near_field(fp[p], e, phi_el[e], q_el[e],
                                           yq[e], phi_wq[e], q_wq[e]))

        return u

    def _near_field(self, x: np.ndarray, elems: np.ndarray,
                    phi_el: np.ndarray, q_el: np.ndarray, y: np.ndarray,
                    phi_wq: np.ndarray, q_wq: np.ndarray) -> np.ndarray:
        """Contribution of element ``elems[i]`` at the close point ``x[i]``.

        ``phi_el`` and ``q_el`` are the nodal values of the elements,
        ``phi_wq`` and ``q_wq`` the weighted values at the points ``y`` of the
        standard rule.
        """
        m = self.mesh
        n_y = m.n_hat[elems]
        S, D, _, _ = singular_part(x, np.zeros(3), m.v0[elems], m.e1[elems],
                                   m.e2[elems], n_y,
                                   self.assembler._grad_N[elems], m.k)
        r, r_hat = r_vec(x[:, None, :], y)[1:]
        g, dg = green_remainder(r, m.k)
        return (np.sum(D * phi_el - S * q_el, axis=1)
                + np.sum(dG_dn_y(r_hat, dg, n_y[:, None, :]) * phi_wq
                         - g * q_wq, axis=1))

    def get_solution_at_geometric_nodes(self,
                                       solution_type: str = "phi"
                                       ) -> np.ndarray:
        """Last solution at the mesh nodes.

        Discontinuous elements give the mean of the DOF values at each node.

        Parameters
        ----------
        solution_type : {"phi", "q"}, default "phi"
            Pressure φ or its normal derivative q = ∂φ/∂n.

        Returns
        -------
        ndarray, shape (N,)
            Values at the mesh nodes.

        Raises
        ------
        ValueError
            Unknown type, or there is no solution yet.
        """
        if solution_type == "phi":
            try:
                dof_solution = self.phi
            except AttributeError:
                raise ValueError("No solution for phi available")
        elif solution_type == "q":
            try:
                dof_solution = self.q
            except AttributeError:
                raise ValueError("No solution for q available")
        else:
            raise ValueError("solution_type must be 'phi' or 'q'")

        return self.element_mesh.map_dof_to_geometric(dof_solution)

    def _build_jump_matrix(self, jump_coeff: float | np.ndarray | None
                           ) -> np.ndarray:
        """Free-term matrix C; None selects the default coefficients."""
        if jump_coeff is None:
            jump_coeff = (0.5 if self.interior_collocation
                          else self.mesh.jump_coefficients)
        return self._free_term(jump_coeff)

    def _free_term(self, coeff: float | np.ndarray) -> np.ndarray:
        """Free-term matrix for one coefficient, or one per matrix row.

        This is diag(c) for collocation at the nodes, and diag(c) P for
        interior collocation points, with P the interpolation of the DOF
        values.
        """
        if self.interior_collocation:
            if not hasattr(self, "_P_interp"):
                self._P_interp = \
                    self.element_mesh.collocation_interpolation_matrix()
            P = self._P_interp
            c = np.broadcast_to(np.asarray(coeff, dtype=complex),
                                (P.shape[0],))
            return c[:, None] * P
        num_dofs = self.element_mesh.num_dofs
        c = np.asarray(coeff, dtype=complex)
        if c.ndim and c.shape[0] != num_dofs:
            raise ValueError(f"jump coefficient size {c.shape[0]} does not "
                             f"match num_dofs {num_dofs}")
        return np.diag(np.broadcast_to(c, (num_dofs,)))

    def __repr__(self) -> str:
        return (f"BEMSolver(kind='{self.assembler.kind}', "
                f"num_elements={self.mesh.num_elements}, "
                f"num_dofs={self.element_mesh.num_dofs})")
