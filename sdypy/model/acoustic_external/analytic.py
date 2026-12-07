"""Closed-form near-singular integrals on flat P1 triangles.

The Helmholtz kernel is split, with R the distance between x and y, as ::

    G = (1/R - k² R/2) / 4π + G_rem

The first part holds the singular and the first non-smooth term. It is
integrated exactly here (recursions of Ylä-Oijala & Taskinen, 2003). G_rem is
smooth enough for the standard triangle rule, for any distance of x from the
element, including x inside the element.
"""
import numpy as np


def green_remainder(r: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
    """Smooth remainder of the Green's function and its derivative in r.

    G_rem = (exp(ikr) - 1 + k²r²/2) / (4πr). For small kr, where this formula
    loses digits, the power series is used.

    Parameters
    ----------
    r : ndarray
        Distance between source and field points.
    k : float
        Wavenumber.

    Returns
    -------
    G_rem : ndarray
        Remainder, same shape as ``r``.
    dG_rem : ndarray
        Derivative in r, same shape as ``r``.
    """
    z = k * r
    small = z < 0.02
    zs = np.where(small, 1.0, z)
    ez = np.exp(1j * zs)
    h = np.where(small, 1j - 1j * z**2 / 6 + z**3 / 24 + 1j * z**4 / 120,
                 (ez - 1.0 + zs**2 / 2) / zs)
    dh = np.where(small, -1j * z / 3 + z**2 / 8 + 1j * z**3 / 30,
                  (ez * (1j * zs - 1.0) + 1.0 + zs**2 / 2) / zs**2)
    return k * h / (4 * np.pi), k**2 * dh / (4 * np.pi)


def singular_part(x: np.ndarray, n_x: np.ndarray, v0: np.ndarray,
                  e1: np.ndarray, e2: np.ndarray, n_y: np.ndarray,
                  grad_N: np.ndarray, k: float,
                  in_plane: np.ndarray | bool = False
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact integrals of the singular part of G on K triangles.

    Parameters
    ----------
    x : ndarray, shape (K, 3) or (3,)
        Field points.
    n_x : ndarray, shape (3,)
        Normal at x.
    v0, e1, e2 : ndarray, shape (K, 3)
        First vertex and edge vectors of the triangles.
    n_y : ndarray, shape (K, 3)
        Unit triangle normals.
    grad_N : ndarray, shape (K, 3, 3)
        P1 surface gradients [element, function, xyz].
    k : float
        Wavenumber.
    in_plane : bool or ndarray of bool, shape (K,), default False
        True if x lies inside the element. Its height above the plane is then
        set to exactly zero (principal values).

    Returns
    -------
    S : ndarray, shape (K, 3)
        ∫ G N_j dS.
    D : ndarray, shape (K, 3)
        ∫ ∂G/∂n_y N_j dS.
    Kp : ndarray, shape (K, 3)
        ∫ ∂G/∂n_x N_j dS.
    I : ndarray, shape (K, 3)
        Vector ∫ ∇_y G dS.
    """
    x = np.broadcast_to(x, v0.shape)
    va = np.stack([v0, v0 + e1, v0 + e2], axis=1)              # (K,3,3)
    d = np.roll(va, -1, axis=1) - va
    t = d / np.linalg.norm(d, axis=2, keepdims=True)
    m = np.cross(t, n_y[:, None, :])                           # outward
    w = np.where(in_plane, 0.0, np.einsum("ki,ki->k", n_y, x - v0))
    rho = x - w[:, None] * n_y
    a = va - rho[:, None, :]
    t0 = np.einsum("kei,kei->ke", m, a)
    sa = np.einsum("kei,kei->ke", t, a)
    sb = sa + np.einsum("kei,kei->ke", t, d)
    R02 = t0**2 + w[:, None]**2
    Ra, Rb = np.sqrt(sa**2 + R02), np.sqrt(sb**2 + R02)

    # edge integrals of R^-1, R, R^3 (stable for either sign of s)
    fwd = sa + sb >= 0
    with np.errstate(divide="ignore", invalid="ignore"):
        Lm = np.log(np.where(fwd, Rb + sb, Ra - sa)
                    / np.where(fwd, Ra + sa, Rb - sb))
    Lm = np.where(np.isfinite(Lm), Lm, 0.0)     # x on the edge: limit of S, D
    L1 = 0.5 * (sb * Rb - sa * Ra + R02 * Lm)
    L3 = 0.25 * (sb * Rb**3 - sa * Ra**3 + 3 * R02 * L1)
    mLm, mL1, mL3 = (np.einsum("kei,ke->ki", m, L) for L in (Lm, L1, L3))

    # surface integrals: om = w ∫ R^-3, Km = ∫ R^-1, K1 = ∫ R
    aw = np.abs(w)[:, None]
    om = np.sign(w) * np.sum(np.arctan2(t0 * sb, R02 + aw * Rb)
                             - np.arctan2(t0 * sa, R02 + aw * Ra), axis=1)
    Km = np.sum(t0 * Lm, axis=1) - w * om
    K1 = (w**2 * Km + np.sum(t0 * L1, axis=1)) / 3.0

    N0 = np.einsum("kji,ki->kj", grad_N, rho - v0)
    N0[:, 0] += 1.0                                            # N_j(rho)

    def dot(v):
        return np.einsum("kji,ki->kj", grad_N, v)

    c = k * k / 2.0
    f = 1.0 / (4.0 * np.pi)
    S1 = N0 * Km[:, None] + dot(mL1)
    S = f * (S1 - c * (N0 * K1[:, None] + dot(mL3) / 3.0))
    D3 = N0 * om[:, None] - w[:, None] * dot(mLm)
    D = f * (D3 + c * w[:, None] * S1)
    I = f * (mLm + om[:, None] * n_y
             - c * (mL1 - (w * Km)[:, None] * n_y))

    # K': ∫ n_x·(y - x) N_j R^q for q = -3 and -1
    mx = m @ n_x
    tx = np.einsum("kei,ke,ke->ki", m, t0 * Lm, mx)
    M3 = (Km[:, None] * n_x - tx
          - np.einsum("kei,ke,ke->ki", t, Rb - Ra, mx))
    M1 = (np.einsum("kei,ke,ke->ki", m, t0 * L1, mx)
          + np.einsum("kei,ke,ke->ki", t, (Rb**3 - Ra**3) / 3.0, mx)
          - K1[:, None] * n_x)
    nxy = (n_y @ n_x)[:, None]
    T3 = -N0 * (mLm @ n_x)[:, None] + dot(M3) - nxy * D3
    T1 = N0 * (mL1 @ n_x)[:, None] + dot(M1) - nxy * w[:, None] * S1
    Kp = f * (T3 + c * T1)
    return S, D, Kp, I
