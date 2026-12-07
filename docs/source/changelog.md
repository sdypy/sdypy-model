# Changelog

All notable changes to **sdypy-model** are documented here. The format is based
on [Keep a Changelog](https://keepachangelog.com/), and the project follows
[semantic versioning](https://semver.org/).

## [Unreleased]

### Added
- `sdypy-model[fast]`: multi-core assembly of the acoustic BEM matrices with numba.
- `AcousticExternalProblem(alpha_bm="regularized")` selects the Burton–Miller
  coupling from the frequency and the size of the body.

### Changed
- The solver in `acoustic_external` is replaced by
  [Acoustic_BEM](https://github.com/kristofcufar/Acoustic_BEM) 1.0.0. The interface
  of `AcousticExternalProblem` is unchanged, but its results are more accurate.
- Continuous elements with Burton–Miller use collocation points inside the elements.
- `BEMSolver`: `potential_BC` -> `phi`, `velocity_BC` -> `q` (the old names still
  work and emit `DeprecationWarning`). `get_solution_at_geometric_nodes` takes
  `"phi"` or `"q"`. `solve_burton_miller` uses `alpha="regularized"` by default.
- `DiscontinuousP1Mesh`: default `shift_factor` 0.15 -> 0.4. Assemblers: default
  `quad_order` 3 -> 7.

### Removed
- Lower-level parts of `acoustic_external`: the single-operator methods of
  `ElementIntegratorCollocation` (such as `single_layer`), the
  `collocation_strategy` argument of `DiscontinuousP1Mesh`, the `precompute_telles`
  argument of `DiscontinuousAssembler`, the Telles and refined quadrature rules, and
  helper methods of `Body`, `Mesh`, the element meshes and the assemblers.

### Fixed
- Free terms of the boundary integral equations, for continuous and discontinuous
  elements.
- Field values close to the surface.
- The documented time convention is `e^{-jωt}`, as in the code.

## [0.3.1] — 2026-11-17

### Fixed
- `sdypy.model` imports without a Qt binding (installed without the `qt`
  extra): `pyvistaqt` is imported only when `generate_quadrilateral_mesh`
  shows the mesh with `show_mesh="pyvista"` (#12).

## [0.3.0] — 2026-11-17

### Deprecated
- Public names now follow the SEP 2 canonical table. The old names still work
  and emit `DeprecationWarning`; they will be removed no earlier than v2.0.
  Positional calls are unchanged.
  - Parameters and attributes: `org`, `conec` -> `nodes`, `elements`;
    `K`, `M` -> `stiffness_matrix`, `mass_matrix`; `E`, `Young` ->
    `young_modulus`; `nu`, `Poisson` -> `poisson_ratio`; `rho`, `ro`,
    `Density` -> `density`; `nat_freq` -> `natural_freq`; `frequency` ->
    `freq`; `Beam.solve(n=)` -> `n_modes=`; eigenvector attribute `A` ->
    `mode_shape`.
  - Names without a table entry: `I` -> `area_moment`, `A` -> `area` (beam
    element function), `EI` -> `bending_stiffness`, `J` -> `jacobian`,
    `J_det` -> `jacobian_det`, `derivative_E_ind` ->
    `derivative_young_modulus_idx`, `derivative_ro_ind` ->
    `derivative_density_idx`, `eig_ind` -> `mode_idx`,
    `Mesh3D.transform(R=)` -> `rotation_matrix=`, `N` -> `shape_functions`,
    `G` -> `greens_function`, `gauss_legendre_1d(n=)` -> `n_points=`.

## [0.2.0] — 2026-11-06

### Added
- **Acoustic radiation via the boundary element method** — new
  `acoustic_external` subpackage exposing
  {class}`~sdypy.model.acoustic_external.AcousticExternalProblem`, a high-level
  driver for the exterior Helmholtz problem (`sd.model.AcousticExternalProblem`).
  Supports Neumann (normal-velocity) and Dirichlet (pressure) boundary
  conditions, continuous and discontinuous P1 collocation assemblers, the
  Burton–Miller formulation for spurious-resonance suppression, and field
  evaluation at arbitrary points. See the [Acoustic radiation tutorial](tutorials/acoustic_external).
- 3-D mesh helpers under `sdypy.model.mesh` supporting the BEM workflow.
- Test suite for the acoustic subpackage
  (`tests/test_acoustic_external_problem.py`) and a pulsating-sphere example
  (`examples/acoustic_external_example.py`) validated against the analytical
  monopole solution.
- Documentation: Getting Started, per-element tutorials (Beam, Shell,
  Tetrahedron, Acoustic BEM), whole-package API reference, and this changelog.

### Changed
- `AcousticExternalProblem.solve_problem` now returns the boundary solution
  `(phi, q)`; `evaluate_field` can reuse a precomputed solution to avoid
  re-solving across field evaluations.
- The `tqdm` progress bar auto-detects the runtime environment
  (notebook vs. terminal).

### Fixed
- Selecting Timoshenko beam theory (`"Timoshenko"` → `"T"`).
- Circular-import bug in the acoustic subpackage.

## [0.1.4] — 2026-01-28

### Changed
- Release bookkeeping and version sync.

## [0.1.3] — 2026-01-28

### Added
- `mode` parameter on the `Beam` constructor (Euler–Bernoulli / Timoshenko
  selection).

### Changed
- Updated examples.

### Removed
- `pyqt5` dropped from the required dependencies (only needed for interactive
  plotting in the examples).

## [0.1.2] — 2025-06-02

### Changed
- Version bump and metadata fixes.

## [0.1.1] — 2025-06-02

### Added
- Read the Docs configuration and documentation requirements.

## [0.1.0] — 2025-05-09

Initial public release.

### Added
- FEM elements: `Beam` (Euler–Bernoulli / Timoshenko), `Shell` (MITC4), and
  `Tetrahedron` (10-node `tet10`).
- General eigenvalue solver shared across the element types.
- 2-D quadrilateral semi-structured mesh generation.
- Packaging as the `sdypy` namespace package, GitHub Actions CI, and PyPI
  publishing.

[0.1.4]: https://github.com/sdypy/sdypy-model/releases/tag/v0.1.4
[0.1.3]: https://github.com/sdypy/sdypy-model/releases/tag/v0.1.3
[0.1.2]: https://github.com/sdypy/sdypy-model/releases/tag/v0.1.2
[0.1.1]: https://github.com/sdypy/sdypy-model/releases/tag/v0.1.1
[0.1.0]: https://github.com/sdypy/sdypy-model/releases/tag/v0.1.0
