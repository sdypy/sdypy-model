"""Quadrature rules and P1 shape functions on triangles.

Reference coordinates (ξ, η) refer to the triangle with the vertices (0, 0),
(1, 0) and (0, 1).
"""
import warnings
from functools import lru_cache

import numpy as np

from .._deprecation import reject_both, require

# ============================================================================
# Gauss-Legendre rule
# ============================================================================

@lru_cache(maxsize=None)
def _leggauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre rule on [0, 1]. Do not modify the cached arrays."""
    points, weights = np.polynomial.legendre.leggauss(n)
    return 0.5 * (points + 1.0), 0.5 * weights

def gauss_legendre_1d(n_points: int | None = None, *,
                      n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre quadrature points and weights on [0, 1].

    Parameters
    ----------
    n_points : int
        Number of quadrature points.
    n : int, optional
        Deprecated, use ``n_points``.

    Returns
    -------
    points : ndarray, shape (n_points,)
        Quadrature points.
    weights : ndarray, shape (n_points,)
        Quadrature weights (sum 1).
    """
    if n is not None:
        reject_both("n", "n_points", n_points)
        warnings.warn(
            "n is deprecated; use n_points instead",
            DeprecationWarning,
            stacklevel=2,
        )
        n_points = n
    require("gauss_legendre_1d", n_points=n_points)
    points, weights = _leggauss(n_points)
    return points.copy(), weights.copy()    # callers may modify them

# ============================================================================
# Mapping functions
# ============================================================================

def map_to_physical_triangle_batch(xi_eta: np.ndarray,
                                   v0: np.ndarray,
                                   e1: np.ndarray,
                                   e2: np.ndarray) -> tuple[np.ndarray, 
                                                            np.ndarray]:
    """Map one reference rule to K triangles.

    Parameters
    ----------
    xi_eta : ndarray, shape (Q, 2)
        Reference coordinates of the quadrature points.
    v0, e1, e2 : ndarray, shape (K, 3)
        First vertex and edge vectors of the triangles.

    Returns
    -------
    y : ndarray, shape (K, Q, 3)
        Physical quadrature points.
    a2 : ndarray, shape (K,)
        Twice the triangle areas (Jacobian). Multiply the reference weights by
        it.
    """
    xi = xi_eta[:, 0][None, :]
    eta = xi_eta[:, 1][None, :]
    y = v0[:, None, :] + \
        xi[..., None]*e1[:, None, :] + \
        eta[..., None]*e2[:, None, :]
    a2 = np.linalg.norm(np.cross(e1, e2), axis=1)
    return y, a2

# ============================================================================
# Shape functions
# ============================================================================

def shape_functions_P1(xi_eta: np.ndarray) -> np.ndarray:
    """P1 (linear) shape functions.

    Parameters
    ----------
    xi_eta : ndarray, shape (Q, 2)
        Reference coordinates.

    Returns
    -------
    ndarray, shape (Q, 3)
        Values of the three shape functions at the points.
    """
    N = np.empty((xi_eta.shape[0], 3), dtype=xi_eta.dtype)
    N[:,1] = xi_eta[:,0]
    N[:,2] = xi_eta[:,1]
    N[:,0] = 1.0 - N[:,1] - N[:,2]
    return N

# ============================================================================
# Standard quadrature rules
# ============================================================================

def standard_triangle_quad(order: int = 1,
                           ) -> tuple[np.ndarray, np.ndarray]:
    
    """Standard quadrature rule on the reference triangle.

    Parameters
    ----------
    order : {1, 3, 7}, default 1
        Number Q of quadrature points. The rules are exact for polynomials of
        degree 1, 2 and 5.

    Returns
    -------
    quad_points : ndarray, shape (Q, 2)
        Reference coordinates of the points.
    quad_weights : ndarray, shape (Q,)
        Quadrature weights (sum 0.5).

    Raises
    ------
    ValueError
        Unsupported number of points.
    """
    
    if order == 1:
        quad_points = np.array([[1/3, 1/3]])
        quad_weights = np.array([0.5])

    elif order == 3:
        quad_points = np.array([[1/6, 1/6],
                                [2/3, 1/6],
                                [1/6, 2/3]])
        quad_weights = np.array([1/6, 1/6, 1/6])

    elif order == 7:
        quad_points = np.array([[1/3, 1/3],
                                [0.0597158717, 0.4701420641],
                                [0.4701420641, 0.0597158717],
                                [0.4701420641, 0.4701420641],
                                [0.7974269853, 0.1012865073],
                                [0.1012865073, 0.7974269853],
                                [0.1012865073, 0.1012865073]])
        quad_weights = np.array([0.225,
                                 0.1323941527,
                                 0.1323941527,
                                 0.1323941527,
                                 0.1259391805,
                                 0.1259391805,
                                 0.1259391805]) * 0.5
        
    else:
        raise ValueError("Unsupported quadrature order. Supported orders are "
                         "1, 3, and 7.")
    
    pts = np.asarray(quad_points, dtype=np.float64, order='C')
    w = np.asarray(quad_weights, dtype=np.float64, order='C')

    return pts, w

# ============================================================================
# Singular integration: Duffy transformation
# ============================================================================

def duffy_rule(n_leg: int = 8,
               sing_vert_int: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Duffy rule for integrands that are singular at a vertex.

    Parameters
    ----------
    n_leg : int, default 8
        Number of Gauss-Legendre points per direction. The rule has Q = n_leg²
        points.
    sing_vert_int : {0, 1, 2}, default 0
        Vertex with the singularity.

    Returns
    -------
    quad_points : ndarray, shape (Q, 2)
        Reference coordinates of the points.
    quad_weights : ndarray, shape (Q,)
        Quadrature weights (sum 0.5).

    Raises
    ------
    ValueError
        Unknown vertex.
    """
    
    u, wu = gauss_legendre_1d(n_leg)
    v, wv = gauss_legendre_1d(n_leg)

    # vectorized without meshgrid
    XI  = np.multiply.outer(u, (1.0 - v))
    ETA = np.multiply.outer(u, v)
    w   = (np.multiply.outer(wu, wv) * u[:, None]).ravel()

    pts = np.stack([XI.ravel(), ETA.ravel()], axis=1)
    if sing_vert_int != 0:
        pts = permute_to_vertex(pts, sing_vert_int)

    pts = np.asarray(pts, dtype=np.float64, order='C')
    w   = np.asarray(w, dtype=np.float64, order='C')

    return pts, w

def permute_to_vertex(xi_eta: np.ndarray,
                      sing_vert_int: int) -> np.ndarray:
    """Move the singular vertex of a rule from vertex 0 to another vertex.

    Parameters
    ----------
    xi_eta : ndarray, shape (Q, 2)
        Reference coordinates of a rule for vertex 0.
    sing_vert_int : {0, 1, 2}
        New singular vertex.

    Returns
    -------
    ndarray, shape (Q, 2)
        Permuted reference coordinates.

    Raises
    ------
    ValueError
        Unknown vertex.
    """
    
    if sing_vert_int == 0:
        return xi_eta
    elif sing_vert_int == 1:
        xi = xi_eta[:, 0]
        eta = xi_eta[:, 1]
        xi_perm = 1.0 - xi - eta
        eta_perm = xi
        return np.column_stack([xi_perm, eta_perm])
    elif sing_vert_int == 2:
        xi = xi_eta[:, 0]
        eta = xi_eta[:, 1]
        xi_perm = eta
        eta_perm = 1.0 - xi - eta
        return np.column_stack([xi_perm, eta_perm])
    else:
        raise ValueError("sing_vert_int must be 0, 1, or 2.")
    
def map_to_physical_batch_rules(xi_eta: np.ndarray,
                                v0: np.ndarray,
                                e1: np.ndarray,
                                e2: np.ndarray,
                                w: np.ndarray) -> tuple[np.ndarray,
                                                        np.ndarray,
                                                        np.ndarray]:
    """Map a separate reference rule to each of K triangles.

    Parameters
    ----------
    xi_eta : ndarray, shape (K, Q, 2)
        Reference coordinates of the quadrature points.
    v0, e1, e2 : ndarray, shape (K, 3)
        First vertex and edge vectors of the triangles.
    w : ndarray, shape (K, Q)
        Reference weights.

    Returns
    -------
    y : ndarray, shape (K, Q, 3)
        Physical quadrature points.
    w_phys : ndarray, shape (K, Q)
        Physical weights.
    N : ndarray, shape (K, Q, 3)
        P1 shape functions at the points.
    """
    xi = xi_eta[..., 0]
    eta = xi_eta[..., 1]
    y = (v0[:, None, :] + xi[..., None] * e1[:, None, :]
         + eta[..., None] * e2[:, None, :])
    a2 = np.linalg.norm(np.cross(e1, e2), axis=1)
    N = np.stack([1.0 - xi - eta, xi, eta], axis=-1)
    return y, w * a2[:, None], N
