//! Cell, k mesh, symmetry, Ewald energy, forces, and stress.
//!
//! This crate currently provides the cell and k-mesh foundation of task T1.3
//! (step B1). Symmetry operations (B3), G-vector actions (B4) and Ewald sums
//! (B2) are separate steps.

mod cell;
mod kmesh;

pub use cell::{Atom, Cell, CellError, Matrix3, Neighbor, Vector3};
pub use kmesh::{
    FullMesh, KList, KMESH_COORD_TOL, KMeshError, Path, ReciprocalRotation, Representatives,
    UniformMesh, WEIGHT_TOL, WeightedKPoint,
};

/// Tolerance for comparing fractional coordinates modulo one.
pub(crate) const COORD_TOL: f64 = 1.0e-9;

/// Wraps a fractional coordinate into `[0, 1)` without tolerance-based
/// snapping; tolerance is applied only when coordinates are compared.
pub(crate) fn wrap_fractional(value: f64) -> f64 {
    let wrapped = value.rem_euclid(1.0);
    if wrapped >= 1.0 { 0.0 } else { wrapped }
}
