use std::collections::HashSet;
use std::io::{Read, Write};

use tenferro_tensor::Complex64;

use super::parse::{
    next_content_line, parse_error, parse_f64, parse_i32, parse_usize, read_text, tokens,
};
use crate::{ComplexMatrix, ParseErrorKind, Result, WannierError};

/// Data read from or written to a Wannier90 `seedname_hr.dat` file.
///
/// Hopping matrices are in eV, the Wannier90 convention for `hr.dat`. The
/// documented interpolation convention divides each matrix by the degeneracy
/// of its Wigner-Seitz grid point:
/// `H(k) = sum_R e^{2 pi i k.R} H_mn(R) / degeneracy(R)`.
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

/// Reads a Wannier90 `seedname_hr.dat` file.
///
/// The degeneracy block may span lines and is read as whitespace-separated
/// integers until `nrpts` values are present. Each hopping line contains
/// `R1 R2 R3 m n Re Im` with one-based `m, n` and `m` fastest.
///
/// # Errors
///
/// Returns a typed parse error with the line number for malformed input,
/// missing entries, duplicate entries, wrong counts or non-finite values.
pub fn read_hr_dat<R: Read>(reader: R) -> Result<HrDat> {
    let text = read_text(reader)?;
    let mut lines = text.lines().enumerate();
    let header = lines
        .next()
        .map(|(_, line)| line.trim_end_matches('\r').to_string())
        .unwrap_or_default();

    let (num_wann_line, num_wann_text) = next_content_line(&mut lines)
        .ok_or_else(|| parse_error("hr", 1, ParseErrorKind::UnexpectedEof))?;
    let num_wann_fields = tokens("hr", num_wann_line, num_wann_text, 1)?;
    let num_wann = parse_usize("hr", num_wann_line, num_wann_fields[0])?;
    if num_wann == 0 {
        return Err(parse_error(
            "hr",
            num_wann_line,
            ParseErrorKind::InvalidValue,
        ));
    }

    let (nrpts_line, nrpts_text) = next_content_line(&mut lines)
        .ok_or_else(|| parse_error("hr", num_wann_line, ParseErrorKind::UnexpectedEof))?;
    let nrpts_fields = tokens("hr", nrpts_line, nrpts_text, 1)?;
    let nrpts = parse_usize("hr", nrpts_line, nrpts_fields[0])?;
    if nrpts == 0 {
        return Err(parse_error("hr", nrpts_line, ParseErrorKind::InvalidValue));
    }
    let matrix_entries = num_wann
        .checked_mul(num_wann)
        .ok_or_else(|| parse_error("hr", nrpts_line, ParseErrorKind::InvalidValue))?;
    let expected_entries = nrpts
        .checked_mul(matrix_entries)
        .ok_or_else(|| parse_error("hr", nrpts_line, ParseErrorKind::InvalidValue))?;

    let mut degeneracies = Vec::new();
    while degeneracies.len() < nrpts {
        let (line, line_text) = next_content_line(&mut lines)
            .ok_or_else(|| parse_error("hr", nrpts_line, ParseErrorKind::UnexpectedEof))?;
        for field in line_text.split_whitespace() {
            if degeneracies.len() == nrpts {
                return Err(parse_error(
                    "hr",
                    line,
                    ParseErrorKind::UnexpectedTokenCount,
                ));
            }
            let value = parse_usize("hr", line, field)?;
            let value = u32::try_from(value)
                .map_err(|_| parse_error("hr", line, ParseErrorKind::InvalidValue))?;
            if value == 0 {
                return Err(parse_error("hr", line, ParseErrorKind::InvalidValue));
            }
            degeneracies.push(value);
        }
    }

    let mut records: Vec<([i32; 3], usize, usize, Complex64, usize)> = Vec::new();
    while let Some((line, line_text)) = next_content_line(&mut lines) {
        if records.len() == expected_entries {
            return Err(parse_error("hr", line, ParseErrorKind::UnexpectedContent));
        }
        let fields = tokens("hr", line, line_text, 7)?;
        let r = [
            parse_i32("hr", line, fields[0])?,
            parse_i32("hr", line, fields[1])?,
            parse_i32("hr", line, fields[2])?,
        ];
        let m = parse_usize("hr", line, fields[3])?;
        let n = parse_usize("hr", line, fields[4])?;
        if m == 0 || m > num_wann || n == 0 || n > num_wann {
            return Err(parse_error("hr", line, ParseErrorKind::InvalidIndex));
        }
        let re = parse_f64("hr", line, fields[5])?;
        let im = parse_f64("hr", line, fields[6])?;
        records.push((r, m - 1, n - 1, Complex64::new(re, im), line));
    }
    if records.len() != expected_entries {
        return Err(parse_error("hr", 1, ParseErrorKind::MissingEntry));
    }

    let mut r_vectors = Vec::with_capacity(nrpts);
    let mut hoppings = Vec::with_capacity(nrpts);
    let mut seen_r = HashSet::with_capacity(nrpts);
    let mut seen_entries = vec![false; matrix_entries];
    let mut record_index = 0usize;
    for _ in 0..nrpts {
        let r = records[record_index].0;
        if !seen_r.insert(r) {
            return Err(parse_error(
                "hr",
                records[record_index].4,
                ParseErrorKind::DuplicateEntry,
            ));
        }
        let mut matrix = ComplexMatrix::zeros(num_wann, num_wann);
        seen_entries.fill(false);
        for _ in 0..matrix_entries {
            let (line_r, row, column, value, line) = records[record_index];
            if line_r != r {
                return Err(parse_error("hr", line, ParseErrorKind::InvalidValue));
            }
            let entry_index = row * num_wann + column;
            if seen_entries[entry_index] {
                return Err(parse_error("hr", line, ParseErrorKind::DuplicateEntry));
            }
            seen_entries[entry_index] = true;
            *matrix.get_mut(row, column) = value;
            record_index += 1;
        }
        r_vectors.push(r);
        hoppings.push(matrix);
    }

    Ok(HrDat {
        header,
        num_wann,
        r_vectors,
        degeneracies,
        hoppings,
    })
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
