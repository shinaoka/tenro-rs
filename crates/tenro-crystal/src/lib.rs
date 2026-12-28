//! Cell, k mesh, symmetry, Ewald energy, forces, and stress.
//!
//! This crate provides the cell and k-mesh foundation (B1), Ewald sums (B2),
//! symmetry operations and k-mesh reduction (B3), and G-vector actions,
//! phases and symmetrization of vectors and tensors (B4) of task T1.3.

mod cell;
mod ewald;
mod kmesh;
mod symmetrize;
mod symmetry;

pub use cell::{Atom, Cell, CellError, Matrix3, Neighbor, Vector3};
pub use ewald::{EwaldError, EwaldOptions, EwaldResult, ewald};
pub use kmesh::{
    FullMesh, KList, KMESH_COORD_TOL, KMeshError, Path, ReciprocalRotation, Representatives,
    UniformMesh, WEIGHT_TOL, WeightedKPoint,
};
pub use symmetry::{GRID_COORD_TOL, Symmetry, SymmetryError, SymmetryOperation, SymmetryOptions};

/// Tolerance for comparing fractional coordinates modulo one.
pub(crate) const COORD_TOL: f64 = 1.0e-9;

/// Wraps a fractional coordinate into `[0, 1)` without tolerance-based
/// snapping; tolerance is applied only when coordinates are compared.
pub(crate) fn wrap_fractional(value: f64) -> f64 {
    let wrapped = value.rem_euclid(1.0);
    if wrapped >= 1.0 { 0.0 } else { wrapped }
}
