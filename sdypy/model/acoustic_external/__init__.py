"""
Boundary Element Method for Exterior Acoustic problems

Notes
-----
Conventions:

- The time dependence is exp(-iωt). Normals point out of the body.
- ``AcousticExternalProblem`` prescribes the normal velocity, so φ is the
  velocity potential, q = ∂φ/∂n the normal velocity and p = iωρφ the pressure.
- The lower-level classes describe φ as the pressure, with q = iωρv_n. The
  equations are linear, so they are the same for both.
"""

__version__ = "0.0.1"
from .acoustic_external_problem import AcousticExternalProblem
from .geometry import Body, Field, box_mesh
from .mesh import Mesh
from .elements import (ContinuousP1Mesh, DiscontinuousP1Mesh)
from .integrators import (ElementIntegratorCollocation)
from .matrix_assembly import (ContinuousAssembler, DiscontinuousAssembler)
from .solve import BEMSolver

from .kernels import (r_vec, G, dG_dr, 
                          dG_dn_y, dG_dn_x, 
                          d2G_dn_x_dn_y)

CollocationAssembler = ContinuousAssembler      # previous name

__all__ = ["Mesh", "BEMSolver", "AcousticExternalProblem",
            "CollocationAssembler", "ContinuousAssembler",
            "DiscontinuousAssembler",
            "ElementIntegratorCollocation",
            "ContinuousP1Mesh", "DiscontinuousP1Mesh",
            "Body", "Field", "box_mesh",]