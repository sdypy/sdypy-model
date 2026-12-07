"""Continuous P1 (linear) elements."""
import warnings

import numpy as np

from .DC_p1 import DiscontinuousP1Mesh
from ..mesh import Mesh


def _count_duplicate_nodes(mesh: Mesh) -> int:
    """Number of nodes in the elements that repeat the position of another."""
    nodes = mesh.mesh_nodes[np.unique(mesh.mesh_elements)]
    tol = 1e-6 * np.median(mesh.char_length)
    cells = np.rint((nodes - nodes[0]) / tol).astype(np.int64)
    return len(nodes) - len(np.unique(cells, axis=0))


class ContinuousP1Mesh:
    """Continuous P1 elements: one DOF per node, shared by the elements.

    Parameters
    ----------
    base_mesh : Mesh
        Geometric mesh.
    collocation : {"vertex", "off_node"}, default "vertex"
        "vertex" collocates at the mesh nodes. "off_node" replaces the equation
        of each node by the mean of the equations at interior points of all
        adjacent elements. The surface is smooth there, so Burton-Miller
        converges O(h²) instead of O(h), with the same number of unknowns.
        Assembly costs about as much as for discontinuous elements.
    shift_factor : float, default 0.4
        Shift of the interior points from the vertex toward the centroid (see
        ``DiscontinuousP1Mesh``). Used only for "off_node".

    Attributes
    ----------
    mesh : Mesh
        Geometric mesh.
    collocation : str
        Type of collocation.
    num_dofs : int
        Number of degrees of freedom (number of nodes N).
    dof_coordinates : ndarray, shape (N, 3)
        DOF coordinates.
    collocation_points : ndarray, shape (N, 3) or (3M, 3)
        Collocation points; the second shape is for "off_node".
    collocation_normals : ndarray, shape (N, 3) or (3M, 3)
        Normals at the collocation points.
    element_to_dof : ndarray, shape (M, 3)
        DOF indices of each element.
    off_node_mesh : DiscontinuousP1Mesh or None
        Interior collocation points for "off_node". Point ``3*e + j`` belongs
        to node ``mesh_elements[e, j]``.

    Raises
    ------
    ValueError
        Unknown type of collocation.

    Warns
    -----
    UserWarning
        Several nodes have the same position. The elements around them are not
        connected: "vertex" gives wrong results, and "off_node" is less
        accurate with Burton-Miller.
    """

    def __init__(self, base_mesh: Mesh,
                 collocation: str = "vertex",
                 shift_factor: float = 0.4):
        if collocation not in ("vertex", "off_node"):
            raise ValueError(f"collocation must be 'vertex' or 'off_node', "
                             f"got {collocation!r}")
        duplicates = _count_duplicate_nodes(base_mesh)
        if duplicates:
            warnings.warn(f"The mesh has {duplicates} duplicate nodes. "
                          f"Continuous elements are inaccurate there: merge "
                          f"the nodes or use discontinuous elements.",
                          stacklevel=2)
        self.mesh = base_mesh
        self.collocation = collocation
        self.num_dofs = base_mesh.num_nodes
        self.dof_coordinates = base_mesh.mesh_nodes
        self.element_to_dof = base_mesh.mesh_elements

        if collocation == "off_node":
            self.off_node_mesh = DiscontinuousP1Mesh(base_mesh, shift_factor)
            self.collocation_points = self.off_node_mesh.collocation_points
            self.collocation_normals = self.off_node_mesh.collocation_normals
        else:
            self.off_node_mesh = None
            self.collocation_points = base_mesh.mesh_nodes
            self.collocation_normals = base_mesh.node_n_hat

    def collocation_interpolation_matrix(self) -> np.ndarray:
        """Interpolation of the DOF values for the free term.

        Returns
        -------
        ndarray, shape (N, N)
            Identity for "vertex". For "off_node", row i gives the mean of the
            field at the interior collocation points that belong to node i.
        """
        N = self.num_dofs
        if self.off_node_mesh is None:
            return np.eye(N)
        conn = self.element_to_dof
        P = np.zeros((N, N))
        np.add.at(P, (conn[:, :, None], conn[:, None, :]),
                  self.off_node_mesh.collocation_shape_functions())
        return P / np.bincount(conn.ravel(), minlength=N)[:, None]

    def map_bc_from_geometric(self, geometric_bc: np.ndarray) -> np.ndarray:
        """Convert nodal values to DOF values (here the same).

        Parameters
        ----------
        geometric_bc : ndarray, shape (N,)
            Values at the mesh nodes.

        Returns
        -------
        ndarray, shape (N,)
            Copy of the values.

        Raises
        ------
        ValueError
            The size does not match the number of nodes.
        """
        if geometric_bc.shape[0] != self.num_dofs:
            raise ValueError(f"BC array size {geometric_bc.shape[0]} does not "
                             f"match num_dofs {self.num_dofs}")
        return geometric_bc.copy()

    def map_dof_to_geometric(self, dof_solution: np.ndarray) -> np.ndarray:
        """Convert DOF values to nodal values (here the same).

        Parameters
        ----------
        dof_solution : ndarray, shape (N,)
            Values at the DOFs.

        Returns
        -------
        ndarray, shape (N,)
            Copy of the values.
        """
        return dof_solution.copy()

    def __repr__(self) -> str:
        return (f"ContinuousP1Mesh(num_elements={self.mesh.num_elements}, "
                f"num_dofs={self.num_dofs}, "
                f"collocation={self.collocation!r})")
