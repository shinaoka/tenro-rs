//! Small column-major complex matrices used by overlaps and projections.

use tenferro_tensor::Complex64;

use crate::{Result, WannierError};

/// A dense complex matrix stored in column-major order.
///
/// Element `(row, column)` is at `data[column * nrows + row]`. This is the
/// order of the Wannier90 `.mmn` and `.amn` files (`m` fastest).
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexMatrix {
    nrows: usize,
    ncols: usize,
    data: Vec<Complex64>,
}

impl ComplexMatrix {
    /// Creates a matrix filled with zeros.
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            data: vec![Complex64::new(0.0, 0.0); nrows * ncols],
        }
    }

    /// Creates a matrix from column-major data.
    ///
    /// # Errors
    ///
    /// Returns [`WannierError::DimensionMismatch`] when `data.len()` is not
    /// `nrows * ncols`.
    pub fn from_col_major(nrows: usize, ncols: usize, data: Vec<Complex64>) -> Result<Self> {
        let expected = nrows.checked_mul(ncols).ok_or(WannierError::InvalidInput {
            context: "matrix shape overflow",
        })?;
        if data.len() != expected {
            return Err(WannierError::DimensionMismatch {
                context: "matrix data",
                expected,
                actual: data.len(),
            });
        }
        Ok(Self { nrows, ncols, data })
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns `true` when the matrix is square.
    pub fn is_square(&self) -> bool {
        self.nrows == self.ncols
    }

    /// Column-major storage.
    pub fn data(&self) -> &[Complex64] {
        &self.data
    }

    /// Mutable column-major storage.
    pub fn data_mut(&mut self) -> &mut [Complex64] {
        &mut self.data
    }

    /// Element `(row, column)`.
    ///
    /// # Panics
    ///
    /// Panics when the index is outside the matrix.
    pub fn get(&self, row: usize, column: usize) -> Complex64 {
        self.data[column * self.nrows + row]
    }

    /// Mutable element `(row, column)`.
    ///
    /// # Panics
    ///
    /// Panics when the index is outside the matrix.
    pub fn get_mut(&mut self, row: usize, column: usize) -> &mut Complex64 {
        &mut self.data[column * self.nrows + row]
    }
}
