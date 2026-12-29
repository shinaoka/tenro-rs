//! Synthetic real-space effective potential fields on the FFT box.

use crate::error::HpsiError;
use crate::geometry::Geometry;
use crate::precision::Precision;

/// Real potential fields on the column-major `[n0, n1, n2]` box.
///
/// `fields` has length 1 for a scalar spinor (potential `V0 I`) and length 4
/// for a spinor of length 2:
/// `V(r) = V0(r) I + Vx(r) σx + Vy(r) σy + Vz(r) σz`.
#[derive(Clone, Debug)]
pub struct Potential<T: Precision> {
    /// Real grid fields, each of length `n0 * n1 * n2`.
    pub fields: Vec<Vec<T>>,
}

impl<T: Precision> Potential<T> {
    /// Deterministic smooth synthetic potential fields for `geometry`.
    pub fn synthetic(geometry: &Geometry, seed: u64) -> Self {
        let n_fields = if geometry.n_spinor() == 2 { 4 } else { 1 };
        let box_dims = geometry.box_dims();
        let mut fields = Vec::with_capacity(n_fields);
        for alpha in 0..n_fields {
            let raw = tenro_bench_fft::synthetic_potential(
                box_dims,
                seed.wrapping_add((alpha as u64).wrapping_mul(101)),
            );
            fields.push(
                raw.into_iter()
                    .map(|value| T::cast_from_f64(value))
                    .collect(),
            );
        }
        Self { fields }
    }

    /// Validate field count and lengths against `geometry`.
    pub fn validate(&self, geometry: &Geometry) -> Result<(), HpsiError> {
        let expected_fields = if geometry.n_spinor() == 2 { 4 } else { 1 };
        if self.fields.len() != expected_fields {
            return Err(HpsiError::PotentialMismatch {
                context: "field count",
                expected: expected_fields,
                actual: self.fields.len(),
            });
        }
        let box_len = geometry.box_len();
        for (index, field) in self.fields.iter().enumerate() {
            if field.len() != box_len {
                return Err(HpsiError::PotentialMismatch {
                    context: if index == 0 {
                        "V0 length"
                    } else {
                        "spin potential length"
                    },
                    expected: box_len,
                    actual: field.len(),
                });
            }
        }
        Ok(())
    }
}
