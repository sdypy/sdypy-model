"""Discontinuous P1 (linear) elements.

Each element has its own DOFs, even where they coincide geometrically. This
helps at edges and corners and for the Burton-Miller formulation.
"""
import numpy as np

from ..mesh import Mesh


class DiscontinuousP1Mesh:
    """Discontinuous P1 elements: three DOFs per element.

    The DOFs are at the vertices of the element, the three collocation points
    in its interior. Element e owns the DOFs and the collocation points
    ``3*e``, ``3*e + 1`` and ``3*e + 2``.

    Parameters
    ----------
    base_mesh : Mesh
        Geometric mesh.
    shift_factor : float, default 0.4
        Shift s of the collocation points from the vertices (s = 0) toward the
        centroid (s = 1). Use a value between these limits.

    Attributes
    ----------
    mesh : Mesh
        Geometric mesh.
    shift_factor : float
        Shift of the collocation points.
    num_elements : int
        Number of elements M.
    num_dofs : int
        Number of degrees of freedom (3M).
    dof_coordinates : ndarray, shape (3M, 3)
        DOF coordinates.
    collocation_points : ndarray, shape (3M, 3)
        Collocation points.
    collocation_normals : ndarray, shape (3M, 3)
        Element normals at the collocation points.
    element_to_dof : ndarray, shape (M, 3)
        DOF indices of each element.

    Notes
    -----
    The collocation point of vertex j has the barycentric coordinate 1 - 2s/3
    for vertex j and s/3 for the other two.

    With s = 0.4, Burton-Miller converges O(h²) on the sphere (ka = 0.5-7,
    regular and irregular meshes). The optimum is sharp: 0.35 and 0.45 give
    only O(h). So does 0.5, the 3-point Gauss positions, which are optimal for
    the direct formulation alone (Marburg & Schneider, J. Comput. Acoust. 11,
    2003). The direct formulation is O(h²) for any shift.
    """

    def __init__(self, base_mesh: Mesh, shift_factor: float = 0.4):
        self.mesh = base_mesh
        self.shift_factor = shift_factor
        self.num_elements = base_mesh.num_elements
        self.num_dofs = 3 * self.num_elements
        self.element_to_dof = np.arange(self.num_dofs).reshape(-1, 3)

        vertices = base_mesh.mesh_nodes[base_mesh.mesh_elements]   # (M, 3, 3)
        self.dof_coordinates = vertices.reshape(-1, 3)
        self.collocation_points = (
            (1.0 - shift_factor) * vertices
            + shift_factor * base_mesh.centroids[:, None, :]).reshape(-1, 3)
        self.collocation_normals = np.repeat(base_mesh.n_hat, 3, axis=0)

    def collocation_shape_functions(self) -> np.ndarray:
        """P1 shape functions at the collocation points of an element.

        Returns
        -------
        ndarray, shape (3, 3)
            N_j(x_i) in row i and column j, the same for all elements.
        """
        return ((1.0 - self.shift_factor) * np.eye(3)
                + self.shift_factor / 3.0)

    def collocation_interpolation_matrix(self) -> np.ndarray:
        """Interpolation of the DOF values to the collocation points.

        Free terms such as C φ(x) need the field at the collocation point,
        φ(x) = Σ_j N_j(x) φ_j, not the value of the vertex DOF.

        Returns
        -------
        ndarray, shape (3M, 3M)
            Dense interpolation matrix.
        """
        P = np.zeros((self.num_dofs, self.num_dofs))
        dofs = self.element_to_dof
        P[dofs[:, :, None], dofs[:, None, :]] = \
            self.collocation_shape_functions()
        return P

    def map_bc_from_geometric(self, geometric_bc: np.ndarray) -> np.ndarray:
        """Convert nodal values to DOF values: each DOF takes its vertex value.

        Parameters
        ----------
        geometric_bc : ndarray, shape (N,)
            Values at the mesh nodes.

        Returns
        -------
        ndarray, shape (3M,)
            Values at the DOFs.

        Raises
        ------
        ValueError
            The size does not match the number of nodes.
        """
        if geometric_bc.shape[0] != self.mesh.num_nodes:
            raise ValueError(f"BC array size {geometric_bc.shape[0]} does not "
                             f"match num_nodes {self.mesh.num_nodes}")
        return geometric_bc[self.mesh.mesh_elements.ravel()]

    def map_dof_to_geometric(self, dof_solution: np.ndarray) -> np.ndarray:
        """Convert DOF values to nodal values: mean over the DOFs at each node.

        Parameters
        ----------
        dof_solution : ndarray, shape (3M,)
            Values at the DOFs.

        Returns
        -------
        ndarray, shape (N,)
            Values at the mesh nodes.

        Raises
        ------
        ValueError
            The size does not match the number of DOFs.
        """
        if dof_solution.shape[0] != self.num_dofs:
            raise ValueError(f"Solution array size {dof_solution.shape[0]} "
                             f"does not match num_dofs {self.num_dofs}")
        conn = self.mesh.mesh_elements.ravel()
        total = np.zeros(self.mesh.num_nodes, dtype=dof_solution.dtype)
        np.add.at(total, conn, dof_solution)
        counts = np.bincount(conn, minlength=self.mesh.num_nodes)
        return total / np.maximum(counts, 1)

    def __repr__(self) -> str:
        return (f"DiscontinuousP1Mesh(num_elements={self.num_elements}, "
                f"num_dofs={self.num_dofs}, "
                f"shift_factor={self.shift_factor})")
