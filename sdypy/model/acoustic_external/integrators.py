"""Boundary integrals over single elements (NumPy reference path)."""
import numpy as np

from .analytic import green_remainder, singular_part
from .kernels import G, dG_dr, r_vec
from .quadrature import gauss_legendre_1d

OPERATORS = ("S", "D", "Kp", "NReg")


def p1_gradients(v0: np.ndarray, e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
    """Surface gradients of the three P1 shape functions on flat triangles.

    Parameters
    ----------
    v0, e1, e2 : ndarray, shape (K, 3)
        First vertex and edge vectors of the triangles.

    Returns
    -------
    ndarray, shape (K, 3, 3)
        Gradients [element, function, xyz].
    """
    G11 = np.einsum("ki,ki->k", e1, e1)
    G12 = np.einsum("ki,ki->k", e1, e2)
    G22 = np.einsum("ki,ki->k", e2, e2)
    det = G11 * G22 - G12 * G12
    # Guard for degenerate triangles; relative, so independent of the units
    det = np.maximum(det, 1e-14 * G11 * G22 + 1e-300)
    g1 = (G22 / det)[:, None] * e1 - (G12 / det)[:, None] * e2
    g2 = -(G12 / det)[:, None] * e1 + (G11 / det)[:, None] * e2
    dN_ref = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    return (dN_ref[None, :, 0, None] * g1[:, None, :]
            + dN_ref[None, :, 1, None] * g2[:, None, :])


class ElementIntegratorCollocation:
    """Boundary integrals over flat P1 elements for one collocation point x.

    Parameters
    ----------
    k : float
        Wavenumber.

    Notes
    -----
    Operators, with the Green's function G and the shape functions N_j::

        S    : ∫ G N_j dS                  single layer
        D    : ∫ ∂G/∂n_y N_j dS            double layer
        Kp   : ∫ ∂G/∂n_x N_j dS            adjoint double layer K'
        NReg : ∫ ∂²G/(∂n_x ∂n_y) N_j dS    hypersingular operator N

    NReg is evaluated in a less singular form, obtained with integration by
    parts::

        ∫ k² (n_x·n_y) G N_j - (n_x × ∇_y G)·(n_y × ∇_Γ N_j) dS

    On a single element, the two forms differ by line integrals along its edges
    (``edge_terms``). These cancel between neighbouring elements only for
    continuous fields.
    """

    def __init__(self, k: float):
        self.k = k

    def edge_terms(self,
                   x: np.ndarray,
                   x_normal: np.ndarray,
                   y_v0: np.ndarray,
                   y_e1: np.ndarray,
                   y_e2: np.ndarray,
                   near: bool = False,
                   n_gauss: int = 6) -> np.ndarray:
        """Edge line integrals from the integration by parts in NReg.

        Parameters
        ----------
        x : ndarray, shape (3,)
            Collocation point.
        x_normal : ndarray, shape (3,)
            Normal at x.
        y_v0, y_e1, y_e2 : ndarray, shape (K, 3)
            First vertex and edge vectors of the triangles.
        near : bool, default False
            Split each edge around the foot of the perpendicular from x, with
            Gauss rules graded to the distance. Use it for elements close to x.
        n_gauss : int, default 6
            Gauss points per edge, or per part of a split edge.

        Returns
        -------
        ndarray, shape (K, 3)
            Edge contributions E_j.

        Notes
        -----
        Integration by parts on a flat element T, with W = n_x × ∇_y G, gives
        ::

            ∫_T φ (n_y × ∇_y)·W dS = ∮_∂T φ W·t dl - ∫_T W·(n_y × ∇_Γ φ) dS

        For continuous φ the line integrals cancel between neighbouring
        elements. For discontinuous elements they do not. This method returns
        them::

            E_j = ∮_∂T N_j(y) ∇_y G(x, y)·(t × n_x) dl

        The edge tangent t runs counter-clockwise about n_y (v0, v1, v2).
        """
        K = len(y_v0)
        verts = np.stack([y_v0, y_v0 + y_e1, y_v0 + y_e2], axis=1)  # (K,3,3)
        va = verts                                   # edge a: a -> a+1
        vb = np.roll(verts, -1, axis=1)
        d = vb - va                                  # (K,3,3)
        L = np.linalg.norm(d, axis=2)                # (K,3)
        t = d / L[:, :, None]

        g_s, g_w = gauss_legendre_1d(n_gauss)
        if not near:
            s = np.broadcast_to(g_s, (K, 3, n_gauss))
            ws = np.broadcast_to(g_w, (K, 3, n_gauss))
        else:
            # breakpoints {0, s*-δ, s*, s*+δ, 1} clipped to [0, 1]
            s_star = np.einsum("kei,kei->ke", x - va, t) / L
            foot = va + (s_star * L)[:, :, None] * t
            delta = np.linalg.norm(x - foot, axis=2) / L
            bps = np.clip(np.stack([np.zeros_like(s_star), s_star - delta,
                                    s_star, s_star + delta,
                                    np.ones_like(s_star)], axis=-1),
                          0.0, 1.0)                           # (K,3,5)
            a_, b_ = bps[..., :-1], bps[..., 1:]               # (K,3,4)
            # empty (clipped) subintervals get zero weight
            s = (a_[..., None] + (b_ - a_)[..., None] * g_s).reshape(K, 3, -1)
            ws = ((b_ - a_)[..., None] * g_w).reshape(K, 3, -1)

        y = va[:, :, None, :] + s[..., None] * d[:, :, None, :]   # (K,3,P,3)
        r_norm, r_hat = r_vec(x[None, None, None, :], y)[1:]
        Gv = G(r_norm, self.k)
        dGr = dG_dr(r_norm, Gv, self.k)
        grad_y_G = -dGr[..., None] * r_hat                           # (K,3,P,3)
        t_x_nx = np.cross(t, x_normal[None, None, :])                # (K,3,3)
        f = np.einsum("kepi,kei->kep", grad_y_G, t_x_nx) * ws * L[:, :, None]

        out = np.zeros((K, 3), dtype=np.complex128)
        for e_ in range(3):
            out[:, e_] += np.sum(f[:, e_, :] * (1.0 - s[:, e_, :]), axis=1)
            out[:, (e_ + 1) % 3] += np.sum(f[:, e_, :] * s[:, e_, :], axis=1)
        return out

    def fused_block(self,
                    ops: tuple[str, ...],
                    x: np.ndarray,
                    n_x: np.ndarray,
                    y: np.ndarray,
                    w: np.ndarray,
                    shape_values: np.ndarray,
                    n_y: np.ndarray,
                    shape_gradients: np.ndarray | None = None,
                    remainder: bool = False) -> dict[str, np.ndarray]:
        """Several operators on K elements in one pass.

        r, G and dG/dr are computed once and shared.

        Parameters
        ----------
        ops : tuple of str
            Any subset of {"S", "D", "Kp", "NReg"}.
        x : ndarray, shape (3,)
            Collocation point.
        n_x : ndarray, shape (3,)
            Normal at x.
        y : ndarray, shape (K, Q, 3)
            Physical quadrature points.
        w : ndarray, shape (K, Q)
            Physical weights.
        shape_values : ndarray, shape (Q, 3) or (K, Q, 3)
            Shape functions at the points, for a shared rule or one rule per
            element.
        n_y : ndarray, shape (K, 3)
            Unit element normals.
        shape_gradients : ndarray, shape (K, 3, 3), optional
            P1 surface gradients [element, function, xyz]. Required for "NReg".
        remainder : bool, default False
            Use only the smooth remainder of G (see ``near_block``).

        Returns
        -------
        dict of str to ndarray, shape (K, 3)
            Element contributions of each operator.

        Raises
        ------
        ValueError
            Unknown operator, or "NReg" without ``shape_gradients``.
        """
        k = self.k
        d = x[None, None, :] - y
        r = np.sqrt(np.einsum("kqi,kqi->kq", d, d))
        r = np.where(r == 0, 1e-16, r)
        r_hat = d / r[..., None]
        if remainder:
            Gv, dGr = green_remainder(r, k)
        else:
            Gv = G(r, k)
            dGr = dG_dr(r, Gv, k)

        if shape_values.ndim == 2:
            def integ(f):
                return (f * w) @ shape_values
        else:
            def integ(f):
                return np.einsum("kq,kqj->kj", f * w, shape_values)

        out = {}
        rn_x = r_hat @ n_x if "Kp" in ops else None
        rn_y = np.einsum("kqi,ki->kq", r_hat, n_y) if "D" in ops else None
        GN = integ(Gv) if ("S" in ops or "NReg" in ops) else None

        for op in ops:
            if op == "S":
                out[op] = GN
            elif op == "D":
                out[op] = integ(-dGr * rn_y)
            elif op == "Kp":
                out[op] = integ(dGr * rn_x)
            elif op == "NReg":
                if shape_gradients is None:
                    raise ValueError("shape_gradients is required for NReg")
                nxny = n_y @ n_x                                  # (K,)
                part1 = (k**2) * nxny[:, None] * GN
                # I = ∫ ∇_y G dS per element, ∇_y G = -dG/dr r̂
                I = -np.einsum("kq,kqi->ki", dGr * w, r_hat)       # (K,3)
                gradN_I = np.einsum("kji,ki->kj", shape_gradients, I)
                nx_gradN = shape_gradients @ n_x                   # (K,3)
                ny_I = np.einsum("ki,ki->k", n_y, I)
                part2 = -nxny[:, None] * gradN_I + nx_gradN * ny_I[:, None]
                out[op] = part1 + part2
            else:
                raise ValueError(f"Unsupported operator: {op}")
        return out

    def near_block(self,
                   ops: tuple[str, ...],
                   x: np.ndarray,
                   n_x: np.ndarray,
                   y: np.ndarray,
                   w: np.ndarray,
                   shape_values: np.ndarray,
                   v0: np.ndarray,
                   e1: np.ndarray,
                   e2: np.ndarray,
                   n_y: np.ndarray,
                   shape_gradients: np.ndarray,
                   in_plane: np.ndarray | bool = False
                   ) -> dict[str, np.ndarray]:
        """Several operators on K elements close to x, or containing x.

        The singular part of G is integrated exactly
        (``analytic.singular_part``), the smooth remainder with the standard
        rule.

        Parameters
        ----------
        ops : tuple of str
            Any subset of {"S", "D", "Kp", "NReg"}.
        x : ndarray, shape (3,)
            Collocation point.
        n_x : ndarray, shape (3,)
            Normal at x.
        y : ndarray, shape (K, Q, 3)
            Physical points of the standard rule.
        w : ndarray, shape (K, Q)
            Physical weights.
        shape_values : ndarray, shape (Q, 3)
            Shape functions at the points.
        v0, e1, e2 : ndarray, shape (K, 3)
            First vertex and edge vectors of the triangles.
        n_y : ndarray, shape (K, 3)
            Unit element normals.
        shape_gradients : ndarray, shape (K, 3, 3)
            P1 surface gradients [element, function, xyz].
        in_plane : bool or ndarray of bool, shape (K,), default False
            True for the element that contains x in its interior.

        Returns
        -------
        dict of str to ndarray, shape (K, 3)
            Element contributions of each operator.
        """
        out = self.fused_block(ops, x, n_x, y, w, shape_values, n_y,
                               shape_gradients, remainder=True)
        S, D, Kp, I = singular_part(x, n_x, v0, e1, e2, n_y, shape_gradients,
                                    self.k, in_plane)
        nxny = n_y @ n_x
        ny_I = np.einsum("ki,ki->k", n_y, I)
        NReg = (self.k**2 * nxny[:, None] * S
                - nxny[:, None] * np.einsum("kji,ki->kj", shape_gradients, I)
                + (shape_gradients @ n_x) * ny_I[:, None])
        part = {"S": S, "D": D, "Kp": Kp, "NReg": NReg}
        return {op: out[op] + part[op] for op in ops}
