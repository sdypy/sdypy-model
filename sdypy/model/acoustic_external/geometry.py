"""Triangulated bodies, the acoustic medium and simple mesh generators."""
import warnings

import numpy as np

from .._deprecation import DeprecatedAttribute, reject_both


class TriangleSurface:
    """Geometry of a triangulated surface, shared by ``Body`` and ``Mesh``.

    Attributes
    ----------
    mesh_nodes : ndarray, shape (N, 3)
        Node coordinates.
    mesh_elements : ndarray, shape (M, 3)
        Connectivity.
    num_nodes : int
        Number of nodes N.
    num_elements : int
        Number of triangles M.
    v0 : ndarray, shape (M, 3)
        First vertex of each triangle.
    e1 : ndarray, shape (M, 3)
        Edge vectors v1 - v0.
    e2 : ndarray, shape (M, 3)
        Edge vectors v2 - v0.
    a2 : ndarray, shape (M,)
        Twice the triangle areas (Jacobian).
    areas : ndarray, shape (M,)
        Triangle areas.
    n_hat : ndarray, shape (M, 3)
        Unit triangle normals.
    centroids : ndarray, shape (M, 3)
        Triangle centroids.
    char_length : ndarray, shape (M,)
        Longest edge of each triangle.
    node_n_hat : ndarray, shape (N, 3)
        Unit nodal normals: area-weighted for a ``Body``, angle-weighted for a
        ``Mesh``.
    """

    def _set_surface(self, nodes: np.ndarray, elements: np.ndarray) -> None:
        """Store the surface and compute the element geometry."""
        self.mesh_nodes = nodes
        self.mesh_elements = elements
        self.num_nodes = nodes.shape[0]
        self.num_elements = elements.shape[0]

        v0, v1, v2 = (nodes[elements[:, i]] for i in range(3))
        self.v0 = v0
        self.e1 = v1 - v0
        self.e2 = v2 - v0
        cross = np.cross(self.e1, self.e2)
        self.a2 = np.linalg.norm(cross, axis=1)
        self.areas = 0.5 * self.a2
        self.n_hat = cross / (self.a2[:, None] + 1e-300)
        self.centroids = (v0 + v1 + v2) / 3.0
        self.char_length = np.maximum.reduce([
            np.linalg.norm(self.e1, axis=1),
            np.linalg.norm(self.e2, axis=1),
            np.linalg.norm(self.e1 - self.e2, axis=1)])

    def node_normals_area(self) -> None:
        """Set ``node_n_hat`` to the area-weighted nodal normals."""
        self._set_node_normals(np.repeat(self.areas[:, None], 3, axis=1))

    def node_normals_angle(self) -> None:
        """Set ``node_n_hat`` to the angle-weighted nodal normals.

        Each face normal is weighted by the interior angle at the vertex. This
        often gives smoother normals on irregular meshes than area weighting.
        """
        e1, e2 = self.e1, self.e2
        self._set_node_normals(np.stack([_angles(e1, e2),
                                         _angles(e2 - e1, -e1),
                                         _angles(e1 - e2, -e2)], axis=1))

    def _set_node_normals(self, weights: np.ndarray) -> None:
        """Weighted mean of the face normals; ``weights`` has shape (M, 3)."""
        normals = np.zeros((self.num_nodes, 3))
        for i in range(3):
            np.add.at(normals, self.mesh_elements[:, i],
                      self.n_hat * weights[:, i, None])
        self.node_n_hat = normals / (
            np.linalg.norm(normals, axis=1, keepdims=True) + 1e-300)


def _angles(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Angle between the rows of u and v."""
    un = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-300)
    vn = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-300)
    return np.arccos(np.clip(np.sum(un * vn, axis=1), -1.0, 1.0))


class Body(TriangleSurface):
    """One triangulated body with its boundary conditions.

    Parameters
    ----------
    mesh_nodes : ndarray, shape (N, 3)
        Node coordinates.
    mesh_elements : ndarray, shape (M, 3)
        Connectivity. The nodes of each triangle must be ordered
        counter-clockwise, seen from the medium (normals out of the body).
    Neumann_BC : ndarray, shape (N,) or (N, 3), or None
        Normal derivative of the pressure, q = ∂φ/∂n, at the nodes. Vectors are
        projected onto the area-weighted nodal normals.
    Dirichlet_BC : ndarray, shape (N,), or None
        Pressure φ at the nodes.
    freq : float, optional
        Frequency in Hz. Required for the source object of a ``Mesh``.
    frequency : float, optional
        Deprecated, use ``freq``.

    Raises
    ------
    ValueError
        ``Neumann_BC`` is not one-dimensional and not of shape (N, 3).

    Notes
    -----
    Triangles that share a vertex must share the node. Continuous elements are
    inaccurate on meshes with duplicate nodes, such as raw STL files.
    """

    frequency = DeprecatedAttribute("freq")

    def __init__(self,
                 mesh_nodes: np.ndarray,
                 mesh_elements: np.ndarray,
                 Neumann_BC: np.ndarray | None,
                 Dirichlet_BC: np.ndarray | None,
                 freq: float | None = None,
                 *,
                 frequency: float | None = None):
        if frequency is not None:
            reject_both("frequency", "freq", freq)
            warnings.warn(
                "frequency is deprecated; use freq instead",
                DeprecationWarning,
                stacklevel=2,
            )
            freq = frequency
        self._set_surface(mesh_nodes, mesh_elements)
        self.node_normals_area()
        self.Neumann_BC = Neumann_BC
        self.Dirichlet_BC = Dirichlet_BC
        self.freq = freq

        if Neumann_BC is not None and Neumann_BC.ndim != 1:
            if Neumann_BC.shape != (self.num_nodes, 3):
                raise ValueError(
                    f"Neumann_BC has shape {Neumann_BC.shape}, expected "
                    f"({self.num_nodes},) or ({self.num_nodes}, 3)")
            self.Neumann_BC = np.einsum("ij,ij->i", Neumann_BC,
                                        self.node_n_hat)


class Field:
    """Properties of the acoustic medium.

    Parameters
    ----------
    rho0 : float, default 1.225
        Density in kg/m³ (default: air). The solver does not use it; it relates
        q to the surface velocity.
    c0 : float, default 343.0
        Speed of sound in m/s (default: air).
    """

    def __init__(self, rho0: float = 1.225, c0: float = 343.0):
        self.rho0 = rho0
        self.c0 = c0


def box_mesh(center: np.ndarray,
             size: np.ndarray,
             divisions: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Create a closed box mesh with outward normals.

    Parameters
    ----------
    center : array_like, shape (3,)
        Center of the box.
    size : array_like, shape (3,)
        Size of the box along each axis.
    divisions : int, default 1
        Number n of divisions of each triangle edge.

    Returns
    -------
    vertices : ndarray, shape (N, 3)
        Vertex coordinates.
    elements : ndarray, shape (M, 3)
        Connectivity, with M = 12n² triangles.

    Raises
    ------
    ValueError
        A size is not positive, or ``divisions`` is not an integer of at least
        1.
    """
    size = np.asarray(size)
    if np.any(size <= 0):
        raise ValueError("Size dimensions must be positive.")

    signs = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                      [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
    vertices = np.asarray(center).reshape(3) + signs * (0.5 * size)
    elements = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                         [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                         [0, 7, 3], [0, 4, 7], [1, 2, 6], [1, 6, 5]])
    return subdivide_triangles(vertices, elements, divisions)


def subdivide_triangles(vertices: np.ndarray,
                        elements: np.ndarray,
                        divisions: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Split every triangle into smaller triangles of equal size.

    Parameters
    ----------
    vertices : ndarray, shape (N, 3)
        Vertex coordinates.
    elements : ndarray, shape (M, 3)
        Connectivity.
    divisions : int, default 1
        Number n of divisions of each edge. Each triangle gives n² triangles.

    Returns
    -------
    new_vertices : ndarray, shape (N_new, 3)
        Vertex coordinates.
    new_elements : ndarray, shape (M_new, 3)
        Connectivity.

    Raises
    ------
    ValueError
        ``divisions`` is not an integer of at least 1.
    """
    if not isinstance(divisions, (int, np.integer)) or divisions < 1:
        raise ValueError("divisions must be an integer of at least 1.")
    if divisions == 1:
        return vertices.copy(), elements.copy()

    n = divisions
    index = {}
    new_vertices = []
    new_elements = []

    def vertex(elem, i, j):
        # The key (corner, integer weight) is exact, so triangles that share
        # an edge also share its points.
        weights = (n - i - j, i, j)
        key = tuple(sorted((int(c), w) for c, w in zip(elem, weights) if w))
        if key not in index:
            index[key] = len(new_vertices)
            new_vertices.append(sum(w * vertices[c] for c, w in key) / n)
        return index[key]

    for elem in elements:
        for i in range(n):
            for j in range(n - i):
                a, b, c = (vertex(elem, i, j), vertex(elem, i + 1, j),
                           vertex(elem, i, j + 1))
                new_elements.append([a, b, c])
                if j < n - i - 1:
                    new_elements.append([b, vertex(elem, i + 1, j + 1), c])

    return np.array(new_vertices, dtype=float), np.array(new_elements)
