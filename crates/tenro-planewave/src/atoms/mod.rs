//! Atomic quantities on the plane-wave layout: projector blocks, atom blocks of
//! `D` and `q`, `V_loc(G)` and the atomic start density.
//!
//! The formulas are those of the specification book
//! (`ab-initio-common-rust-substrate` at `SPEC_VERSION`
//! `f48f8f6a72d37e251842fdb51e85fc624b3d71b4`, Hamiltonian and density:
//! "Atomic quantities in reciprocal space", "Start density"). The local
//! potential `V_loc(G)` is implemented solely from that book specification.
//! Projector layout conventions follow SIRIUS `src/beta_projectors` at commit
//! `035af6f177f761aa2eb9fdb94b30921f9c0a6b2e` (BSD-3-Clause); no code was
//! copied.

mod augmentation;
mod projectors;
mod start_density;
mod vloc;

use std::f64::consts::PI;

use tenferro_tensor::Complex64;
use tenro_crystal::Cell;

use crate::error::PlanewaveError;

pub use augmentation::{AugmentationIntegrals, ionic_d_blocks};
pub use projectors::{ProjectorChunk, ProjectorChunkSource, ProjectorTable, StoredProjectorChunks};
pub use start_density::{StartDensity, StartDensityWarning, start_density};
pub use vloc::{VlocSum, VlocTable};

/// Fractional atom positions of a cell, used to evaluate `e^{-i q.R_a}`.
///
/// The reciprocal vector `q` is given in fractional reciprocal coordinates,
/// so `q.R_a = 2 pi q_frac . r_frac`. No Cartesian conversion is needed and
/// the phase is exact for integer Miller indices and fractional `k`.
#[derive(Clone, Debug, PartialEq)]
pub struct StructureFactors {
    positions: Vec<[f64; 3]>,
}

impl StructureFactors {
    /// Collect the fractional atom positions of `cell`.
    pub fn from_cell(cell: &Cell) -> Self {
        Self {
            positions: cell.atoms().iter().map(|atom| atom.position).collect(),
        }
    }

    /// Build from explicit fractional atom positions.
    pub fn from_positions(positions: impl IntoIterator<Item = [f64; 3]>) -> Self {
        Self {
            positions: positions.into_iter().collect(),
        }
    }

    /// Fractional atom positions.
    pub fn positions(&self) -> &[[f64; 3]] {
        &self.positions
    }

    /// Number of atoms.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether the cell has no atoms.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Phase `e^{-i 2 pi q_frac . r_a}` of one atom.
    ///
    /// # Errors
    ///
    /// Returns [`PlanewaveError::InvalidData`] if the atom index or a
    /// coordinate is out of range or not finite.
    pub fn phase(&self, atom: usize, q_fractional: [f64; 3]) -> Result<Complex64, PlanewaveError> {
        let position = self
            .positions
            .get(atom)
            .ok_or(PlanewaveError::InvalidData {
                what: "structure-factor atom index",
            })?;
        phase_from_fractional(*position, q_fractional)
    }

    /// Writes all atom phases for `q_fractional` into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`PlanewaveError::ShapeMismatch`] if `out.len()` differs from
    /// the atom count, and [`PlanewaveError::InvalidData`] for a non-finite
    /// coordinate.
    pub fn phases_into(
        &self,
        q_fractional: [f64; 3],
        out: &mut [Complex64],
    ) -> Result<(), PlanewaveError> {
        if out.len() != self.positions.len() {
            return Err(PlanewaveError::ShapeMismatch {
                what: "structure-factor phases",
                expected: self.positions.len(),
                actual: out.len(),
            });
        }
        for (slot, &position) in out.iter_mut().zip(&self.positions) {
            *slot = phase_from_fractional(position, q_fractional)?;
        }
        Ok(())
    }
}

#[inline]
pub(crate) fn phase_from_fractional(
    position: [f64; 3],
    q_fractional: [f64; 3],
) -> Result<Complex64, PlanewaveError> {
    if q_fractional.iter().any(|value| !value.is_finite())
        || position.iter().any(|value| !value.is_finite())
    {
        return Err(PlanewaveError::InvalidData {
            what: "structure-factor coordinate",
        });
    }
    let dot = q_fractional[0] * position[0]
        + q_fractional[1] * position[1]
        + q_fractional[2] * position[2];
    let angle = -2.0 * PI * dot;
    let (sin, cos) = angle.sin_cos();
    Ok(Complex64::new(cos, sin))
}

#[inline]
pub(crate) fn complex_mul(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

/// Factor `(-i)^l` of the projector and angular kernels.
#[inline]
pub(crate) fn minus_i_pow(l: usize) -> Complex64 {
    match l % 4 {
        0 => Complex64::new(1.0, 0.0),
        1 => Complex64::new(0.0, -1.0),
        2 => Complex64::new(-1.0, 0.0),
        _ => Complex64::new(0.0, 1.0),
    }
}

/// Squared norm of a Cartesian vector.
#[inline]
pub(crate) fn norm_sq(v: [f64; 3]) -> f64 {
    v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
}

/// Total number of projector components of one species: `sum_c (2 l_c + 1)`.
pub(crate) fn species_projector_count(species: &tenro_atomdata::Species) -> usize {
    species
        .projectors
        .iter()
        .map(|channel| 2 * channel.l + 1)
        .sum()
}
