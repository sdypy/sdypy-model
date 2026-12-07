"""Numba kernels for the collocation assembly.

The kernels are ports of NumPy routines in ``integrators.py``,
``analytic.py``, ``quadrature.py`` and ``matrix_assembly.py``. The NumPy code
stays the reference implementation; ``tests/test_numba_backend.py`` checks the
kernels against it.

numba is an optional dependency: ``matrix_assembly.py`` imports this module
only if numba is installed and uses the NumPy path otherwise.

Notes
-----
Kernel arguments, with Ne elements, Nn nodes, R collocation points, Q points
of the standard rule, Eu unique edges and P Gauss points per edge::

    row0, row1     row range, row1 excluded
    mask           operator bitmask: S=1, D=2, Kp=4, NReg=8 (OP_BITS)
    k              wavenumber
    edges          add the edge terms to NReg
    X, NX          (R, 3)       collocation points and normals
    own_of         (R,)         element that contains each point
    conn           (Ne, 3)      connectivity
    thr            (Ne,)        centroid distance limit of near elements
    centroids      (Ne, 3)      element centroids
    v0, e1, e2     (Ne, 3)      first vertex and edge vectors
    n_hat          (Ne, 3)      unit element normals
    a2             (Ne,)        twice the element areas
    grad_N         (Ne, 3, 3)   P1 surface gradients
    y_reg          (Ne, Q, 3)   physical points of the standard rule
    w_reg          (Ne, Q)      physical weights of the standard rule
    N_reg          (Q, 3)       shape functions of the standard rule
    duf_xi         (3, Qd, 2)   Duffy reference points for each vertex
    duf_w          (3, Qd)      Duffy reference weights for each vertex
    edg_n, edg_w   (10,)        Gauss rule for the edges of near elements
    eu_t           (Eu, 3)      unit tangents t of the unique edges
    eu_y           (Eu, P, 3)   Gauss points y on the unique edges
    eu_c           (Eu, P, 3)   y x t
    eu_wL          (Eu, P)      Gauss weights times edge length
    eu_s           (P,)         Gauss points on [0, 1]
    edge_id        (Ne, 3)      unique edge of each element edge
    edge_sign      (Ne, 3)      its orientation, 1 or -1
    edge_first     (Ne, 3)      its end at the first node, 0 or 1
    pts, ptr       interior points of node i: pts[ptr[i]:ptr[i + 1]]
    slot           (4,)         position of each operator in out, or -1
    out            (operators, rows, columns); rows are overwritten
    done           (rows,)      set to 1 when a row is finished

Kernels for a single element use ``x, nx`` for the collocation point, ``ny``
for the element normal, ``gradN`` for the gradients and ``y, w, N`` for the
rule. They add to ``acc``, shape (4, 3) [operator, shape function]; the caller
sets it to zero. The operators in ``acc`` and ``slot`` have the order of
``OP_ORDER``.
"""
import math

import numpy as np
from numba import njit, prange

from .integrators import OPERATORS as OP_ORDER
from .quadrature import duffy_rule, gauss_legendre_1d

OP_BITS = {"S": 1, "D": 2, "Kp": 4, "NReg": 8}
M_S, M_D, M_KP, M_NREG = 1, 2, 4, 8
I_S, I_D, I_KP, I_NREG = 0, 1, 2, 3

FOUR_PI = 4.0 * math.pi

# error_model="numpy": division by zero gives inf/nan as in the NumPy path
# (no ZeroDivisionError), and numba can skip the per-division checks.
_jit = njit(cache=True, error_model="numpy", nogil=True)
# Row drivers: one row per prange iteration. Rows are independent and
# every row runs the same compiled row body, so the parallel result is
# bit-identical to the serial driver.
_jit_par = njit(cache=True, error_model="numpy", parallel=True,
                nogil=True)
_jit_inline = njit(cache=True, error_model="numpy", inline="always")


def ops_to_mask(ops) -> int:
    """Bitmask for an iterable of operator names."""
    mask = 0
    for op in ops:
        mask |= OP_BITS[op]
    return mask


# ---------------------------------------------------------------------------
# Kernel and per-element accumulation
# ---------------------------------------------------------------------------

@_jit_inline
def _green(r, inv_r, k):
    """G = exp(ikr)/(4πr) and dG/dr = G (ik - 1/r), with inv_r = 1/r.

    Complex values are only multiplied by real reciprocals: numba's complex
    division raises ZeroDivisionError even with error_model="numpy", while the
    NumPy path returns inf/nan. The results differ from the NumPy path by
    round-off only.
    """
    kr = k * r
    G = complex(math.cos(kr), math.sin(kr)) * (inv_r * (1.0 / FOUR_PI))
    return G, G * complex(-inv_r, k)


@_jit_inline
def _green_rem(r, k):
    """Port of ``analytic.green_remainder`` (scalar)."""
    z = k * r
    z2 = z * z
    if z < 0.02:
        h = complex(z2 * z / 24.0, 1.0 - z2 / 6.0 + z2 * z2 / 120.0)
        dh = complex(z2 / 8.0, -z / 3.0 + z2 * z / 30.0)
    else:
        iz = 1.0 / z
        cz = math.cos(z)
        sz = math.sin(z)
        h = complex((cz - 1.0 + 0.5 * z2) * iz, sz * iz)
        dh = complex((-cz - z * sz + 1.0 + 0.5 * z2) * iz * iz,
                     (z * cz - sz) * iz * iz)
    f = k / FOUR_PI
    return h * f, dh * (f * k)


@_jit_inline
def element_ops(mask, k, x, nx, y, w, N, ny, gradN, acc, rem=False):
    """All requested operators on one element; adds to ``acc``.

    Port of ``ElementIntegratorCollocation.fused_block``. ``rem`` selects the
    smooth remainder of G.
    """
    Q = y.shape[0]
    nxny = nx[0] * ny[0] + nx[1] * ny[1] + nx[2] * ny[2]
    k2 = k * k
    nx0, nx1, nx2 = nx[0], nx[1], nx[2]
    ny0, ny1, ny2 = ny[0], ny[1], ny[2]
    x0, x1, x2 = x[0], x[1], x[2]
    # real and imaginary sums in local variables: much faster than complex
    # updates of ``acc`` in the loop. S: ∫ G N_j, D, K: ∫ ∂G/∂n N_j,
    # I: -∫ dG/dr r_hat
    S0r = S0i = S1r = S1i = S2r = S2i = 0.0
    D0r = D0i = D1r = D1i = D2r = D2i = 0.0
    K0r = K0i = K1r = K1i = K2r = K2i = 0.0
    I0r = I0i = I1r = I1i = I2r = I2i = 0.0
    for q in range(Q):
        d0 = x0 - y[q, 0]
        d1 = x1 - y[q, 1]
        d2 = x2 - y[q, 2]
        r = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
        if r == 0.0:
            r = 1e-16
        inv_r = 1.0 / r
        if rem:
            G, dGr = _green_rem(r, k)
        else:
            G, dGr = _green(r, inv_r, k)
        wq = w[q]
        N0 = N[q, 0]
        N1 = N[q, 1]
        N2 = N[q, 2]
        a = G.real * wq
        b = G.imag * wq
        S0r += a * N0
        S0i += b * N0
        S1r += a * N1
        S1i += b * N1
        S2r += a * N2
        S2i += b * N2
        a = dGr.real * wq * inv_r
        b = dGr.imag * wq * inv_r
        I0r -= a * d0
        I0i -= b * d0
        I1r -= a * d1
        I1i -= b * d1
        I2r -= a * d2
        I2i -= b * d2
        dny = d0 * ny0 + d1 * ny1 + d2 * ny2
        dnx = d0 * nx0 + d1 * nx1 + d2 * nx2
        f = a * dny
        g = b * dny
        D0r -= f * N0
        D0i -= g * N0
        D1r -= f * N1
        D1i -= g * N1
        D2r -= f * N2
        D2i -= g * N2
        f = a * dnx
        g = b * dnx
        K0r += f * N0
        K0i += g * N0
        K1r += f * N1
        K1i += g * N1
        K2r += f * N2
        K2i += g * N2
    if mask & M_S:
        acc[I_S, 0] += complex(S0r, S0i)
        acc[I_S, 1] += complex(S1r, S1i)
        acc[I_S, 2] += complex(S2r, S2i)
    if mask & M_D:
        acc[I_D, 0] += complex(D0r, D0i)
        acc[I_D, 1] += complex(D1r, D1i)
        acc[I_D, 2] += complex(D2r, D2i)
    if mask & M_KP:
        acc[I_KP, 0] += complex(K0r, K0i)
        acc[I_KP, 1] += complex(K1r, K1i)
        acc[I_KP, 2] += complex(K2r, K2i)
    if mask & M_NREG:
        I0 = complex(I0r, I0i)
        I1 = complex(I1r, I1i)
        I2 = complex(I2r, I2i)
        nyI = ny0 * I0 + ny1 * I1 + ny2 * I2
        GN = (complex(S0r, S0i), complex(S1r, S1i), complex(S2r, S2i))
        for j in range(3):
            gI = gradN[j, 0] * I0 + gradN[j, 1] * I1 + gradN[j, 2] * I2
            nxg = gradN[j, 0] * nx0 + gradN[j, 1] * nx1 + gradN[j, 2] * nx2
            acc[I_NREG, j] += k2 * nxny * GN[j] - nxny * gI + nxg * nyI


# ---------------------------------------------------------------------------
# Reference -> physical mapping
# ---------------------------------------------------------------------------

@_jit
def triangle_area2(e1, e2):
    """|e1 x e2| (twice the triangle area)."""
    c0 = e1[1] * e2[2] - e1[2] * e2[1]
    c1 = e1[2] * e2[0] - e1[0] * e2[2]
    c2 = e1[0] * e2[1] - e1[1] * e2[0]
    return math.sqrt(c0 * c0 + c1 * c1 + c2 * c2)


@_jit_inline
def map_rule(xi_eta, w_ref, v0, e1, e2, a2, y, w, N):
    """Map a reference rule to one triangle; writes ``y``, ``w`` and ``N``.

    Port of ``map_to_physical_batch_rules``.
    """
    for q in range(xi_eta.shape[0]):
        xi = xi_eta[q, 0]
        eta = xi_eta[q, 1]
        for i in range(3):
            y[q, i] = v0[i] + xi * e1[i] + eta * e2[i]
        w[q] = w_ref[q] * a2
        N[q, 0] = 1.0 - xi - eta
        N[q, 1] = xi
        N[q, 2] = eta


# ---------------------------------------------------------------------------
# Near elements: closed-form singular part + standard rule for the remainder
# ---------------------------------------------------------------------------

@_jit
def near_element(mask, k, x, nx, v0, e1, e2, ny, gradN, y, w, N, in_plane,
                 acc):
    """All requested operators on one element close to x, or containing x.

    Port of ``near_block`` and ``analytic.singular_part``; adds to ``acc``.
    ``in_plane`` is True if the element contains x.
    """
    element_ops(mask, k, x, nx, y, w, N, ny, gradN, acc, True)

    h = 0.0
    if not in_plane:
        h = (ny[0] * (x[0] - v0[0]) + ny[1] * (x[1] - v0[1])
             + ny[2] * (x[2] - v0[2]))
    ah = abs(h)
    p0 = x[0] - h * ny[0]
    p1 = x[1] - h * ny[1]
    p2 = x[2] - h * ny[2]
    om = 0.0
    Km = 0.0
    K1 = 0.0
    # sums of m L over the edges (L = ∫ R^-1, R, R^3 dl)
    A0 = A1 = A2 = 0.0
    B0 = B1 = B2 = 0.0
    C0 = C1 = C2 = 0.0
    # K' tensors times n_x
    T0 = T1 = T2 = 0.0
    U0 = U1 = U2 = 0.0
    for a in range(3):
        if a == 0:
            q0, q1, q2 = v0[0], v0[1], v0[2]
            d0, d1, d2 = e1[0], e1[1], e1[2]
        elif a == 1:
            q0, q1, q2 = v0[0] + e1[0], v0[1] + e1[1], v0[2] + e1[2]
            d0, d1, d2 = e2[0] - e1[0], e2[1] - e1[1], e2[2] - e1[2]
        else:
            q0, q1, q2 = v0[0] + e2[0], v0[1] + e2[1], v0[2] + e2[2]
            d0, d1, d2 = -e2[0], -e2[1], -e2[2]
        L = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
        d0 /= L
        d1 /= L
        d2 /= L
        m0 = d1 * ny[2] - d2 * ny[1]
        m1 = d2 * ny[0] - d0 * ny[2]
        m2 = d0 * ny[1] - d1 * ny[0]
        q0 -= p0
        q1 -= p1
        q2 -= p2
        t0 = m0 * q0 + m1 * q1 + m2 * q2
        sa = d0 * q0 + d1 * q1 + d2 * q2
        sb = sa + L
        R02 = t0 * t0 + h * h
        Ra = math.sqrt(sa * sa + R02)
        Rb = math.sqrt(sb * sb + R02)
        if sa + sb >= 0.0:
            Lm = math.log((Rb + sb) / (Ra + sa))
        else:
            Lm = math.log((Ra - sa) / (Rb - sb))
        if not math.isfinite(Lm):       # x on the edge: limit of S, D
            Lm = 0.0
        L1 = 0.5 * (sb * Rb - sa * Ra + R02 * Lm)
        Ra3 = Ra * Ra * Ra
        Rb3 = Rb * Rb * Rb
        L3 = 0.25 * (sb * Rb3 - sa * Ra3 + 3.0 * R02 * L1)
        om += (math.atan2(t0 * sb, R02 + ah * Rb)
               - math.atan2(t0 * sa, R02 + ah * Ra))
        Km += t0 * Lm
        K1 += t0 * L1
        A0 += m0 * Lm
        A1 += m1 * Lm
        A2 += m2 * Lm
        B0 += m0 * L1
        B1 += m1 * L1
        B2 += m2 * L1
        C0 += m0 * L3
        C1 += m1 * L3
        C2 += m2 * L3
        if mask & M_KP:
            mx = m0 * nx[0] + m1 * nx[1] + m2 * nx[2]
            f = t0 * Lm * mx
            g = (Rb - Ra) * mx
            T0 -= m0 * f + d0 * g
            T1 -= m1 * f + d1 * g
            T2 -= m2 * f + d2 * g
            f = t0 * L1 * mx
            g = (Rb3 - Ra3) / 3.0 * mx
            U0 += m0 * f + d0 * g
            U1 += m1 * f + d1 * g
            U2 += m2 * f + d2 * g
    if h == 0.0:
        om = 0.0
    elif h < 0.0:
        om = -om
    Km -= h * om
    K1 = (h * h * Km + K1) / 3.0
    T0 += Km * nx[0]
    T1 += Km * nx[1]
    T2 += Km * nx[2]
    U0 -= K1 * nx[0]
    U1 -= K1 * nx[1]
    U2 -= K1 * nx[2]

    c = 0.5 * k * k
    f = 1.0 / FOUR_PI
    nxny = nx[0] * ny[0] + nx[1] * ny[1] + nx[2] * ny[2]
    Ax = A0 * nx[0] + A1 * nx[1] + A2 * nx[2]
    Bx = B0 * nx[0] + B1 * nx[1] + B2 * nx[2]
    # I = ∫ ∇_y G (singular part)
    I0 = f * (A0 + om * ny[0] - c * (B0 - h * Km * ny[0]))
    I1 = f * (A1 + om * ny[1] - c * (B1 - h * Km * ny[1]))
    I2 = f * (A2 + om * ny[2] - c * (B2 - h * Km * ny[2]))
    nyI = ny[0] * I0 + ny[1] * I1 + ny[2] * I2
    for j in range(3):
        g0, g1, g2 = gradN[j, 0], gradN[j, 1], gradN[j, 2]
        Nj = g0 * (p0 - v0[0]) + g1 * (p1 - v0[1]) + g2 * (p2 - v0[2])
        if j == 0:
            Nj += 1.0
        S1 = Nj * Km + g0 * B0 + g1 * B1 + g2 * B2
        S = f * (S1 - c * (Nj * K1 + (g0 * C0 + g1 * C1 + g2 * C2) / 3.0))
        D3 = Nj * om - h * (g0 * A0 + g1 * A1 + g2 * A2)
        if mask & M_S:
            acc[I_S, j] += S
        if mask & M_D:
            acc[I_D, j] += f * (D3 + c * h * S1)
        if mask & M_KP:
            t3 = -Nj * Ax + g0 * T0 + g1 * T1 + g2 * T2 - nxny * D3
            t1 = Nj * Bx + g0 * U0 + g1 * U1 + g2 * U2 - nxny * h * S1
            acc[I_KP, j] += f * (t3 + c * t1)
        if mask & M_NREG:
            gI = g0 * I0 + g1 * I1 + g2 * I2
            nxg = g0 * nx[0] + g1 * nx[1] + g2 * nx[2]
            acc[I_NREG, j] += k * k * nxny * S - nxny * gI + nxg * nyI


@_jit
def edge_near(k, x, nx, v0, e1, e2, g_s, g_w, out):
    """Edge terms of one element close to x; adds to ``out``, shape (3,).

    Port of ``ElementIntegratorCollocation.edge_terms`` with
    ``near=True``. ``g_s`` and ``g_w`` are the Gauss rule on [0, 1].
    """
    verts = np.empty((3, 3))
    for c in range(3):
        verts[0, c] = v0[c]
        verts[1, c] = v0[c] + e1[c]
        verts[2, c] = v0[c] + e2[c]
    dv = np.empty(3)
    t = np.empty(3)
    txn = np.empty(3)
    bps = np.empty(5)
    ng = g_s.shape[0]
    for a in range(3):
        b_ = (a + 1) % 3
        L = 0.0
        for c in range(3):
            dv[c] = verts[b_, c] - verts[a, c]
            L += dv[c] * dv[c]
        L = math.sqrt(L)
        for c in range(3):
            t[c] = dv[c] / L
        txn[0] = t[1] * nx[2] - t[2] * nx[1]
        txn[1] = t[2] * nx[0] - t[0] * nx[2]
        txn[2] = t[0] * nx[1] - t[1] * nx[0]
        s_star = 0.0
        for c in range(3):
            s_star += (x[c] - verts[a, c]) * t[c]
        s_star /= L
        delta = 0.0
        for c in range(3):
            delta += (x[c] - (verts[a, c] + s_star * L * t[c])) ** 2
        delta = math.sqrt(delta) / L
        bps[0] = 0.0
        bps[1] = s_star - delta
        bps[2] = s_star
        bps[3] = s_star + delta
        bps[4] = 1.0
        for i in range(5):
            bps[i] = min(max(bps[i], 0.0), 1.0)
        for m in range(4):
            lo = bps[m]
            ln = bps[m + 1] - lo
            for g in range(ng):
                s = lo + ln * g_s[g]
                ws = ln * g_w[g]
                d0 = x[0] - (verts[a, 0] + s * dv[0])
                d1 = x[1] - (verts[a, 1] + s * dv[1])
                d2 = x[2] - (verts[a, 2] + s * dv[2])
                r = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
                if r == 0.0:            # as kernels.r_vec
                    r = 1e-16
                inv_r = 1.0 / r
                G, dGr = _green(r, inv_r, k)
                proj = (d0 * txn[0] + d1 * txn[1] + d2 * txn[2]) * inv_r
                f = -dGr * proj * ws * L
                out[a] += f * (1.0 - s)
                out[b_] += f * s


@_jit
def edge_regular_row(k, x, nx, eu_t, eu_y, eu_c, eu_wL, eu_s, E):
    """Edge integrals of all unique edges; writes ``E``, shape (Eu, 2).

    Port of the first half of ``DiscontinuousAssembler._edge_regular_all``.
    """
    nxx0 = nx[1] * x[2] - nx[2] * x[1]
    nxx1 = nx[2] * x[0] - nx[0] * x[2]
    nxx2 = nx[0] * x[1] - nx[1] * x[0]
    P = eu_s.shape[0]
    for e in range(eu_t.shape[0]):
        tp = eu_t[e, 0] * nxx0 + eu_t[e, 1] * nxx1 + eu_t[e, 2] * nxx2
        E0 = 0j
        E1 = 0j
        for p in range(P):
            d0 = x[0] - eu_y[e, p, 0]
            d1 = x[1] - eu_y[e, p, 1]
            d2 = x[2] - eu_y[e, p, 2]
            r = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
            inv_r = 1.0 / r
            G, dGr = _green(r, inv_r, k)
            proj = tp - (eu_c[e, p, 0] * nx[0] + eu_c[e, p, 1] * nx[1]
                         + eu_c[e, p, 2] * nx[2])
            f = -dGr * (proj * eu_wL[e, p] * inv_r)
            E0 += f * (1.0 - eu_s[p])
            E1 += f * eu_s[p]
        E[e, 0] = E0
        E[e, 1] = E1


@_jit_inline
def edge_scatter(E, edge_id, edge_sign, edge_first, el, out):
    """Add the unique-edge results of element ``el`` to ``out``, shape (3,).

    Port of the second half of ``DiscontinuousAssembler._edge_regular_all``.
    """
    for a in range(3):
        eid = edge_id[el, a]
        sg = edge_sign[el, a]
        f = edge_first[el, a]
        out[a] += sg * E[eid, f]
        out[(a + 1) % 3] += sg * E[eid, 1 - f]


# ---------------------------------------------------------------------------
# Discontinuous P1: row kernel and packed data
# ---------------------------------------------------------------------------

@_jit
def _dc_buffers(n_eu):
    """Per-row work buffers of the discontinuous row body."""
    return (np.zeros((4, 3), dtype=np.complex128),
            np.zeros(3, dtype=np.complex128),
            np.empty((n_eu, 2), dtype=np.complex128))


@_jit
def _dc_row(row, mask, k, do_edges, X, NX, own_of, thr,
            centroids, v0, e1, e2, n_hat, grad_N,
            y_reg, w_reg, N_reg,
            edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
            edge_id, edge_sign, edge_first, slot, out,
            acc, eout, E):
    """One row of ``assemble_dc_rows``; writes ``out[:, row]``."""
    Ne = v0.shape[0]
    x = X[row]
    nx = NX[row]
    own = own_of[row]
    if do_edges:
        edge_regular_row(k, x, nx, eu_t, eu_y, eu_c, eu_wL, eu_s, E)
    for e in range(Ne):
        acc[:, :] = 0.0
        dc0 = centroids[e, 0] - x[0]
        dc1 = centroids[e, 1] - x[1]
        dc2 = centroids[e, 2] - x[2]
        near = math.sqrt(dc0 * dc0 + dc1 * dc1 + dc2 * dc2) < thr[e]
        if near or e == own:
            near = True
            near_element(mask, k, x, nx, v0[e], e1[e], e2[e], n_hat[e],
                         grad_N[e], y_reg[e], w_reg[e], N_reg, e == own, acc)
        else:
            element_ops(mask, k, x, nx, y_reg[e], w_reg[e], N_reg,
                        n_hat[e], grad_N[e], acc)
        if do_edges:
            eout[:] = 0.0
            if near:
                edge_near(k, x, nx, v0[e], e1[e], e2[e], edg_n,
                          edg_w, eout)
            else:
                edge_scatter(E, edge_id, edge_sign, edge_first, e, eout)
            for j in range(3):
                acc[I_NREG, j] += eout[j]
        for i in range(4):
            s = slot[i]
            if s >= 0:
                for j in range(3):
                    out[s, row, 3 * e + j] = acc[i, j]


@_jit
def assemble_dc_rows(row0, row1, mask, k, edges, X, NX, own_of, thr,
                     centroids, v0, e1, e2, n_hat, grad_N,
                     y_reg, w_reg, N_reg,
                     edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                     edge_id, edge_sign, edge_first, slot, out, done):
    """Rows of the discontinuous P1 operators (serial driver).

    Port of ``DiscontinuousAssembler.iter_rows``.
    """
    do_edges = edges and (mask & M_NREG) != 0
    n_eu = eu_t.shape[0] if do_edges else 0
    acc, eout, E = _dc_buffers(n_eu)
    for row in range(row0, row1):
        _dc_row(row, mask, k, do_edges, X, NX, own_of, thr,
                centroids, v0, e1, e2, n_hat, grad_N,
                y_reg, w_reg, N_reg,
                edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                edge_id, edge_sign, edge_first, slot, out,
                acc, eout, E)
        done[row] = 1


@_jit_par
def assemble_dc_rows_par(row0, row1, mask, k, edges, X, NX, own_of, thr,
                     centroids, v0, e1, e2, n_hat, grad_N,
                     y_reg, w_reg, N_reg,
                     edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                     edge_id, edge_sign, edge_first, slot, out, done):
    """Parallel driver of ``assemble_dc_rows``."""
    do_edges = edges and (mask & M_NREG) != 0
    n_eu = eu_t.shape[0] if do_edges else 0
    for row in prange(row0, row1):
        acc, eout, E = _dc_buffers(n_eu)
        _dc_row(row, mask, k, do_edges, X, NX, own_of, thr,
                centroids, v0, e1, e2, n_hat, grad_N,
                y_reg, w_reg, N_reg,
                edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                edge_id, edge_sign, edge_first, slot, out,
                acc, eout, E)
        done[row] = 1


# ---------------------------------------------------------------------------
# Continuous P1: row kernel and packed data
# ---------------------------------------------------------------------------

@_jit
def _c_buffers(Qd):
    """Per-row work buffers of the continuous row body."""
    return (np.zeros((4, 3), dtype=np.complex128), np.empty((Qd, 3)),
            np.empty(Qd), np.empty((Qd, 3)))


@_jit
def _c_row(row, mask, k, X, NX, conn, thr, centroids,
           v0, e1, e2, n_hat, grad_N, y_reg, w_reg, N_reg,
           a2, duf_xi, duf_w, slot, out, acc, ty, tw, tN):
    """One row of ``assemble_c_rows``; writes ``out[:, row]``."""
    Ne = v0.shape[0]
    Nn = out.shape[2]
    mask_sing = mask & ~M_KP
    x = X[row]
    nx = NX[row]
    for i in range(4):
        s = slot[i]
        if s >= 0:
            for c in range(Nn):
                out[s, row, c] = 0.0
    for e in range(Ne):
        acc[:, :] = 0.0
        loc = -1
        for j in range(3):
            if conn[e, j] == row:
                loc = j
        if loc >= 0:
            if mask_sing == 0:
                continue
            map_rule(duf_xi[loc], duf_w[loc], v0[e], e1[e], e2[e], a2[e],
                     ty, tw, tN)
            element_ops(mask_sing, k, x, nx, ty, tw, tN,
                        n_hat[e], grad_N[e], acc)
        else:
            dc0 = centroids[e, 0] - x[0]
            dc1 = centroids[e, 1] - x[1]
            dc2 = centroids[e, 2] - x[2]
            if math.sqrt(dc0 * dc0 + dc1 * dc1 + dc2 * dc2) < thr[e]:
                near_element(mask, k, x, nx, v0[e], e1[e], e2[e], n_hat[e],
                             grad_N[e], y_reg[e], w_reg[e], N_reg, False, acc)
            else:
                element_ops(mask, k, x, nx, y_reg[e], w_reg[e], N_reg,
                            n_hat[e], grad_N[e], acc)
        for i in range(4):
            s = slot[i]
            if s >= 0:
                for j in range(3):
                    out[s, row, conn[e, j]] += acc[i, j]


@_jit
def assemble_c_rows(row0, row1, mask, k, X, NX, conn, thr, centroids,
                    v0, e1, e2, n_hat, grad_N, y_reg, w_reg, N_reg,
                    a2, duf_xi, duf_w, slot, out, done):
    """Rows of the continuous P1 operators (serial driver).

    Port of ``ContinuousAssembler._assemble_numpy``.
    """
    acc, ty, tw, tN = _c_buffers(duf_w.shape[1])
    for row in range(row0, row1):
        _c_row(row, mask, k, X, NX, conn, thr, centroids,
               v0, e1, e2, n_hat, grad_N, y_reg, w_reg, N_reg,
               a2, duf_xi, duf_w, slot, out, acc, ty, tw, tN)
        done[row] = 1


@_jit_par
def assemble_c_rows_par(row0, row1, mask, k, X, NX, conn, thr, centroids,
                    v0, e1, e2, n_hat, grad_N, y_reg, w_reg, N_reg,
                    a2, duf_xi, duf_w, slot, out, done):
    """Parallel driver of ``assemble_c_rows``."""
    Qd = duf_w.shape[1]
    for row in prange(row0, row1):
        acc, ty, tw, tN = _c_buffers(Qd)
        _c_row(row, mask, k, X, NX, conn, thr, centroids,
               v0, e1, e2, n_hat, grad_N, y_reg, w_reg, N_reg,
               a2, duf_xi, duf_w, slot, out, acc, ty, tw, tN)
        done[row] = 1


# ---------------------------------------------------------------------------
# Continuous P1 with off-node collocation: DC rows averaged per node
# ---------------------------------------------------------------------------

@_jit
def _off_node_row(node, pts, ptr, conn, nops, mask, k, X, NX, own_of, thr,
                  centroids, v0, e1, e2, n_hat, grad_N,
                  y_reg, w_reg, N_reg,
                  edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                  edge_id, edge_sign, edge_first, slot, out,
                  buf, acc, eout, E):
    """Row ``node``: mean of the DC rows of its interior points."""
    Ne = v0.shape[0]
    out[:, node, :] = 0.0
    weight = 1.0 / (ptr[node + 1] - ptr[node])
    for i in range(ptr[node], ptr[node + 1]):
        p = pts[i]
        _dc_row(0, mask, k, False, X[p:p + 1], NX[p:p + 1], own_of[p:p + 1],
                thr, centroids, v0, e1, e2, n_hat, grad_N,
                y_reg, w_reg, N_reg,
                edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                edge_id, edge_sign, edge_first, slot, buf,
                acc, eout, E)
        for s in range(nops):
            for e in range(Ne):
                for j in range(3):
                    out[s, node, conn[e, j]] += weight * buf[s, 0, 3 * e + j]


@_jit
def assemble_off_node_rows(row0, row1, mask, k, pts, ptr, conn, X, NX, own_of,
                           thr, centroids, v0, e1, e2, n_hat, grad_N,
                           y_reg, w_reg, N_reg,
                           edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                           edge_id, edge_sign, edge_first, slot, out, done):
    """Rows of the off-node continuous P1 operators (serial driver).

    Port of ``ContinuousAssembler._assemble_off_node``.
    """
    nops = out.shape[0]
    for node in range(row0, row1):
        acc, eout, E = _dc_buffers(0)
        buf = np.empty((nops, 1, 3 * v0.shape[0]), dtype=np.complex128)
        _off_node_row(node, pts, ptr, conn, nops, mask, k, X, NX, own_of,
                      thr, centroids, v0, e1, e2, n_hat, grad_N,
                      y_reg, w_reg, N_reg,
                      edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                      edge_id, edge_sign, edge_first, slot, out,
                      buf, acc, eout, E)
        done[node] = 1


@_jit_par
def assemble_off_node_rows_par(row0, row1, mask, k, pts, ptr, conn, X, NX,
                               own_of, thr, centroids, v0, e1, e2, n_hat,
                               grad_N, y_reg, w_reg, N_reg,
                               edg_n, edg_w, eu_t, eu_y, eu_c,
                               eu_wL, eu_s, edge_id, edge_sign, edge_first,
                               slot, out, done):
    """Parallel driver of ``assemble_off_node_rows``."""
    nops = out.shape[0]
    for node in prange(row0, row1):
        acc, eout, E = _dc_buffers(0)
        buf = np.empty((nops, 1, 3 * v0.shape[0]), dtype=np.complex128)
        _off_node_row(node, pts, ptr, conn, nops, mask, k, X, NX, own_of,
                      thr, centroids, v0, e1, e2, n_hat, grad_N,
                      y_reg, w_reg, N_reg,
                      edg_n, edg_w, eu_t, eu_y, eu_c, eu_wL, eu_s,
                      edge_id, edge_sign, edge_first, slot, out,
                      buf, acc, eout, E)
        done[node] = 1


# ---------------------------------------------------------------------------
# Packed assembler data and the Python entry point
# ---------------------------------------------------------------------------

_GEOMETRY = ("thr", "centroids", "v0", "e1", "e2", "n_hat", "grad_N",
             "y_reg", "w_reg", "N_reg")
_DC_ARGS = ("X", "NX", "own_of", *_GEOMETRY, "edg_n", "edg_w",
            "eu_t", "eu_y", "eu_c", "eu_wL", "eu_s",
            "edge_id", "edge_sign", "edge_first")

# kind -> (serial driver, parallel driver, names of the packed arguments)
_KERNELS = {
    "dc": (assemble_dc_rows, assemble_dc_rows_par, ("edges", *_DC_ARGS)),
    "c": (assemble_c_rows, assemble_c_rows_par,
          ("X", "NX", "conn", *_GEOMETRY, "a2", "duf_xi", "duf_w")),
    "off_node": (assemble_off_node_rows, assemble_off_node_rows_par,
                 ("pts", "ptr", "conn", *_DC_ARGS)),
}


def _f64(a):
    """Contiguous float64 array."""
    return np.ascontiguousarray(a, np.float64)


def _i64(a):
    """Contiguous int64 array."""
    return np.ascontiguousarray(a, np.int64)


def _pack_geometry(assembler) -> dict:
    """Element geometry and quadrature data used by all kernels."""
    m = assembler.mesh
    return dict(
        thr=_f64(assembler.near_threshold * m.char_length),
        centroids=_f64(m.centroids), v0=_f64(m.v0), e1=_f64(m.e1),
        e2=_f64(m.e2), n_hat=_f64(m.n_hat),
        grad_N=_f64(assembler._grad_N), y_reg=_f64(assembler._y_reg),
        w_reg=_f64(assembler._w_reg), N_reg=_f64(assembler._N_reg))


def _pack_dc(assembler) -> dict:
    """Kernel data of a ``DiscontinuousAssembler``."""
    em = assembler.element_mesh
    edg_n, edg_w = gauss_legendre_1d(10)
    if assembler.edge_terms:
        edges = dict(
            eu_t=_f64(assembler._eu_t), eu_y=_f64(assembler._eu_y),
            eu_c=_f64(assembler._eu_c), eu_wL=_f64(assembler._eu_wL),
            eu_s=_f64(assembler._eu_s), edge_id=_i64(assembler._edge_id),
            edge_sign=_f64(assembler._edge_sign),
            edge_first=_i64(assembler._edge_first))
    else:
        edges = dict(
            eu_t=np.zeros((0, 3)), eu_y=np.zeros((0, 1, 3)),
            eu_c=np.zeros((0, 1, 3)), eu_wL=np.zeros((0, 1)),
            eu_s=np.zeros(1), edge_id=np.zeros((0, 3), np.int64),
            edge_sign=np.zeros((0, 3)), edge_first=np.zeros((0, 3), np.int64))
    return dict(
        _pack_geometry(assembler), edges=bool(assembler.edge_terms),
        X=_f64(em.collocation_points), NX=_f64(em.collocation_normals),
        own_of=np.arange(em.num_dofs, dtype=np.int64) // 3,
        edg_n=edg_n, edg_w=edg_w, **edges)


def _pack_c(assembler) -> dict:
    """Kernel data of a ``ContinuousAssembler`` with vertex collocation."""
    m = assembler.mesh
    duffy = [duffy_rule(n_leg=10, sing_vert_int=loc) for loc in range(3)]
    return dict(
        _pack_geometry(assembler), X=_f64(m.mesh_nodes), NX=_f64(m.node_n_hat),
        conn=_i64(m.mesh_elements), a2=_f64(m.a2),
        duf_xi=_f64([d[0] for d in duffy]), duf_w=_f64([d[1] for d in duffy]))


def _pack_off_node(assembler) -> dict:
    """Kernel data of a ``ContinuousAssembler`` with off-node collocation."""
    conn = _i64(assembler.mesh.mesh_elements)
    counts = np.bincount(conn.ravel(), minlength=assembler.num_dofs)
    return dict(_pack_dc(assembler._off_node), conn=conn,
                pts=_i64(np.argsort(conn.ravel(), kind="stable")),
                ptr=_i64(np.concatenate([[0], np.cumsum(counts)])))


_PACKERS = {"dc": _pack_dc, "c": _pack_c, "off_node": _pack_off_node}


def pack(assembler) -> tuple:
    """Kernel arguments of an assembler, in the order its kernel expects.

    They do not depend on k: build them once and reuse them.

    Parameters
    ----------
    assembler : ContinuousAssembler or DiscontinuousAssembler
        Assembler.

    Returns
    -------
    tuple
        Kernel arguments.
    """
    data = _PACKERS[assembler.kind](assembler)
    return tuple(data[name] for name in _KERNELS[assembler.kind][2])


def assemble(assembler, ops, packed=None, row0=0, row1=None, out=None,
             parallel=True, done=None) -> dict:
    """Assemble operators with the row kernel of an assembler.

    Parameters
    ----------
    assembler : ContinuousAssembler or DiscontinuousAssembler
        Assembler with n DOFs.
    ops : tuple of str
        Operators, subset of ``OP_ORDER``.
    packed : tuple, optional
        Result of ``pack``. Built if not given.
    row0, row1 : int, optional
        Row range, ``row1`` excluded. By default all rows.
    out : ndarray, shape (len(ops), n, n), optional
        Complex array for the result. Allocated if not given.
    parallel : bool, default True
        Use the parallel driver.
    done : ndarray of uint8, shape (n,), optional
        Progress flags, set to 1 when a row is finished.

    Returns
    -------
    dict of str to ndarray, shape (n, n)
        View into ``out`` for each operator.
    """
    n = assembler.num_dofs
    if packed is None:
        packed = pack(assembler)
    if out is None:
        out = np.zeros((len(ops), n, n), dtype=np.complex128)
    if done is None:
        done = np.zeros(n, dtype=np.uint8)
    slot = np.full(4, -1, dtype=np.int64)
    for i, op in enumerate(ops):
        slot[OP_ORDER.index(op)] = i
    kernel = _KERNELS[assembler.kind][1 if parallel else 0]
    kernel(row0, n if row1 is None else row1, ops_to_mask(ops),
           float(assembler.integrator.k), *packed, slot, out, done)
    return {op: out[i] for i, op in enumerate(ops)}
