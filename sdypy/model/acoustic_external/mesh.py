"""Surface mesh of the complete acoustic problem."""
import numpy as np

from .._deprecation import DeprecatedAttribute
from .geometry import Body, Field, TriangleSurface


class Mesh(TriangleSurface):
    """Surface mesh of one or more bodies in an acoustic medium.

    The attributes of the surface geometry are listed in ``TriangleSurface``.

    Parameters
    ----------
    source_object : Body
        Main body, with a frequency and a boundary condition.
    peripheral_objects : list of Body, or None
        Additional bodies. If the source object has Neumann data, bodies
        without a boundary condition are rigid (q = 0). If it has Dirichlet
        data, every body needs Dirichlet data.
    field : Field
        Properties of the medium.

    Attributes
    ----------
    freq : float
        Frequency in Hz.
    k : float
        Wavenumber.
    c0 : float
        Speed of sound in m/s.
    rho0 : float
        Density in kg/m³.
    Neumann_BC : ndarray, shape (N,), or None
        Normal derivative of the pressure at the nodes of all bodies.
    Dirichlet_BC : ndarray, shape (N,), or None
        Pressure at the nodes of all bodies.
    node_in_el : list of ndarray
        Indices of the elements around each node.
    jump_coefficients : ndarray, shape (N,)
        Free-term coefficients C of the boundary integral equation at the
        nodes.

    Raises
    ------
    ValueError
        The source object has no frequency or no boundary condition, one body
        has both Neumann and Dirichlet data, or only some bodies have Dirichlet
        data.
    """

    frequency = DeprecatedAttribute("freq")

    def __init__(self,
                 source_object: Body,
                 peripheral_objects: list[Body] | None,
                 field: Field):
        if not source_object.freq:
            raise ValueError("Source object must have a defined frequency of "
                             "oscillation.")
        if (source_object.Neumann_BC is None
                and source_object.Dirichlet_BC is None):
            raise ValueError("Source object must have at least one boundary "
                             "condition defined (Neumann or Dirichlet).")

        self.source_object = source_object
        self.peripheral_objects = peripheral_objects or []
        self.field = field

        self.freq = source_object.freq
        self.c0 = field.c0
        self.rho0 = field.rho0
        self.k = 2.0 * np.pi * self.freq / self.c0

        bodies = [source_object, *self.peripheral_objects]
        offsets = np.cumsum([0] + [b.num_nodes for b in bodies[:-1]])
        self._set_surface(
            np.vstack([b.mesh_nodes for b in bodies]),
            np.vstack([b.mesh_elements + o for b, o in zip(bodies, offsets)]))
        self.Neumann_BC, self.Dirichlet_BC = self._merge_bc(bodies)

        # Elements around each node
        conn = self.mesh_elements.ravel()
        counts = np.bincount(conn, minlength=self.num_nodes)
        self.node_in_el = np.split(np.argsort(conn, kind="stable") // 3,
                                   np.cumsum(counts)[:-1])
        self.node_normals_angle()
        self.jump_coefficients = self._compute_jump_coefficients()

    @staticmethod
    def _merge_bc(bodies: list[Body]) -> tuple[np.ndarray | None,
                                               np.ndarray | None]:
        """Boundary data of all bodies as (Neumann, Dirichlet)."""
        if all(b.Dirichlet_BC is None for b in bodies):
            return np.concatenate([np.zeros(b.num_nodes)
                                   if b.Neumann_BC is None else b.Neumann_BC
                                   for b in bodies]), None
        if any(b.Dirichlet_BC is None or b.Neumann_BC is not None
               for b in bodies):
            raise ValueError("Cannot mix Neumann and Dirichlet data: with one "
                             "Dirichlet body, all bodies need Dirichlet data "
                             "only.")
        return None, np.concatenate([b.Dirichlet_BC for b in bodies])

    def _compute_jump_coefficients(self) -> np.ndarray:
        """Free-term coefficients C(x) at the nodes, shape (N,).

        The equation of the exterior problem is (D - C) φ = S q, with ::

            C(x) = 1 - Ω_int(x) / (4π)

        Ω_int is the interior solid angle of the body at node x. It is the
        solid angle of the adjacent triangles, seen from a point just outside
        the surface (method of Van Oosterom and Strackee). This agrees with the
        principal value of D on flat facets: D·1 = -Ω_int / (4π) for Laplace. C
        tends to 0.5 for smooth surfaces and is above 0.5 at convex vertices.
        """
        conn = self.mesh_elements
        # Offset of the observation point, relative to the local element size
        h = np.full(self.num_nodes, np.inf)
        np.minimum.at(h, conn, self.char_length[:, None])
        h[np.isinf(h)] = 0.0                    # nodes without elements
        obs = self.mesh_nodes + 1e-6 * h[:, None] * self.node_n_hat

        # r[e, i, j]: from the observation point of corner i to corner j
        r = self.mesh_nodes[conn][:, None, :, :] - obs[conn][:, :, None, :]
        r0, r1, r2 = r[:, :, 0], r[:, :, 1], r[:, :, 2]
        a, b, c = np.moveaxis(np.linalg.norm(r, axis=3), 2, 0)
        triple = np.sum(r0 * np.cross(r1, r2), axis=2)
        denom = (a * b * c + np.sum(r0 * r1, axis=2) * c
                 + np.sum(r1 * r2, axis=2) * a + np.sum(r2 * r0, axis=2) * b)
        angle = np.bincount(conn.ravel(),
                            2.0 * np.arctan2(triple, denom).ravel(),
                            minlength=self.num_nodes)
        return 1.0 - np.abs(angle) / (4.0 * np.pi)
