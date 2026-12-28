use std::io::Write;

use crate::{ComplexMatrix, Result, WannierError};

/// Data written to a Wannier90 `seedname_hr.dat` file.
///
/// Hopping matrices are in eV, the Wannier90 convention for `hr.dat`.
#[derive(Clone, Debug, PartialEq)]
pub struct HrDat {
    /// First comment line of the file (Wannier90 writes the creation date).
    pub header: String,
    /// Number of Wannier functions.
    pub num_wann: usize,
    /// Lattice vectors `R` in integer lattice coordinates.
    pub r_vectors: Vec<[i32; 3]>,
    /// Degeneracy of each Wigner-Seitz grid point.
    pub degeneracies: Vec<u32>,
    /// Hamiltonian matrices `H_mn(R)` in eV, in the order of `r_vectors`.
    pub hoppings: Vec<ComplexMatrix>,
}

/// Writes a Wannier90 `seedname_hr.dat` file.
///
/// The degeneracy block is written with 15 entries per line. Each hopping line
/// contains `R1 R2 R3 m n Re Im` with one-based `m, n` and `m` fastest, as
/// documented in the Wannier90 user guide.
///
/// # Errors
///
/// Returns [`WannierError::DimensionMismatch`] or
/// [`WannierError::InvalidInput`] when the structure is inconsistent, and
/// [`WannierError::Io`] on write failure.
pub fn write_hr_dat<W: Write>(writer: &mut W, data: &HrDat) -> Result<()> {
    if data.num_wann == 0 {
        return Err(WannierError::InvalidInput {
            context: "hr.dat num_wann must be positive",
        });
    }
    if data.r_vectors.is_empty() {
        return Err(WannierError::InvalidInput {
            context: "hr.dat needs at least one R vector",
        });
    }
    if data.degeneracies.len() != data.r_vectors.len() {
        return Err(WannierError::DimensionMismatch {
            context: "hr.dat degeneracies",
            expected: data.r_vectors.len(),
            actual: data.degeneracies.len(),
        });
    }
    if data.hoppings.len() != data.r_vectors.len() {
        return Err(WannierError::DimensionMismatch {
            context: "hr.dat hopping matrices",
            expected: data.r_vectors.len(),
            actual: data.hoppings.len(),
        });
    }
    for degeneracy in &data.degeneracies {
        if *degeneracy == 0 {
            return Err(WannierError::InvalidInput {
                context: "hr.dat degeneracy must be positive",
            });
        }
    }

    writeln!(writer, "{}", data.header)?;
    writeln!(writer, "{}", data.num_wann)?;
    writeln!(writer, "{}", data.r_vectors.len())?;
    for chunk in data.degeneracies.chunks(15) {
        for (index, degeneracy) in chunk.iter().enumerate() {
            if index > 0 {
                write!(writer, " ")?;
            }
            write!(writer, "{degeneracy}")?;
        }
        writeln!(writer)?;
    }
    for (r, matrix) in data.r_vectors.iter().zip(data.hoppings.iter()) {
        if matrix.nrows() != data.num_wann || matrix.ncols() != data.num_wann {
            return Err(WannierError::DimensionMismatch {
                context: "hr.dat hopping matrix",
                expected: data.num_wann * data.num_wann,
                actual: matrix.nrows() * matrix.ncols(),
            });
        }
        for n in 0..data.num_wann {
            for m in 0..data.num_wann {
                let value = matrix.get(m, n);
                writeln!(
                    writer,
                    "{} {} {} {} {} {:.17e} {:.17e}",
                    r[0],
                    r[1],
                    r[2],
                    m + 1,
                    n + 1,
                    value.re,
                    value.im
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
