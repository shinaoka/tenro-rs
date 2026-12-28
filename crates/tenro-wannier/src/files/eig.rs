use std::io::{Read, Write};

use super::parse::{next_content_line, parse_error, parse_f64, parse_usize, read_text, tokens};
use crate::{ParseErrorKind, Result, WannierError};

/// Contents of a `.eig` file.
///
/// Eigenvalues are in eV, following the Wannier90 `.eig` format.
#[derive(Clone, Debug, PartialEq)]
pub struct Eig {
    /// Number of bands.
    pub num_bands: usize,
    /// Number of k points.
    pub num_kpts: usize,
    /// Eigenvalues in eV, stored as `values[k * num_bands + band]`.
    pub values: Vec<f64>,
}

impl Eig {
    /// Eigenvalue of zero-based `(k, band)`.
    ///
    /// # Panics
    ///
    /// Panics when the index is outside the stored shape.
    pub fn value(&self, k: usize, band: usize) -> f64 {
        self.values[k * self.num_bands + band]
    }
}

/// Reads a `.eig` file.
///
/// # Errors
///
/// Returns a typed parse error with the line number for malformed input.
pub fn read_eig<R: Read>(reader: R) -> Result<Eig> {
    let text = read_text(reader)?;
    let mut lines = text.lines().enumerate();
    let mut records: Vec<(usize, usize, f64, usize)> = Vec::new();
    let mut max_band = 0usize;
    let mut max_k = 0usize;
    while let Some((line, line_text)) = next_content_line(&mut lines) {
        let fields = tokens("eig", line, line_text, 3)?;
        let band = parse_usize("eig", line, fields[0])?;
        let k = parse_usize("eig", line, fields[1])?;
        let value = parse_f64("eig", line, fields[2])?;
        if band == 0 || k == 0 {
            return Err(parse_error("eig", line, ParseErrorKind::InvalidIndex));
        }
        max_band = max_band.max(band);
        max_k = max_k.max(k);
        records.push((band - 1, k - 1, value, line));
    }
    if records.is_empty() {
        return Err(parse_error("eig", 1, ParseErrorKind::UnexpectedEof));
    }
    let total = max_band
        .checked_mul(max_k)
        .ok_or_else(|| parse_error("eig", 1, ParseErrorKind::InvalidValue))?;
    if records.len() != total {
        return Err(parse_error("eig", 1, ParseErrorKind::MissingEntry));
    }
    let mut values = vec![0.0_f64; total];
    let mut seen = vec![false; total];
    for (band, k, value, line) in records {
        let index = k * max_band + band;
        if seen[index] {
            return Err(parse_error("eig", line, ParseErrorKind::DuplicateEntry));
        }
        seen[index] = true;
        values[index] = value;
    }
    Ok(Eig {
        num_bands: max_band,
        num_kpts: max_k,
        values,
    })
}

/// Writes a `.eig` file.
///
/// # Errors
///
/// Returns [`WannierError::DimensionMismatch`] or
/// [`WannierError::InvalidInput`] when the structure is inconsistent, and
/// [`WannierError::Io`] on write failure.
pub fn write_eig<W: Write>(writer: &mut W, eig: &Eig) -> Result<()> {
    if eig.num_bands == 0 || eig.num_kpts == 0 {
        return Err(WannierError::InvalidInput {
            context: "eig dimensions must be positive",
        });
    }
    let expected = eig
        .num_bands
        .checked_mul(eig.num_kpts)
        .ok_or(WannierError::InvalidInput {
            context: "eig size overflow",
        })?;
    if eig.values.len() != expected {
        return Err(WannierError::DimensionMismatch {
            context: "eig values",
            expected,
            actual: eig.values.len(),
        });
    }
    for k in 0..eig.num_kpts {
        for band in 0..eig.num_bands {
            writeln!(
                writer,
                "{} {} {:.17e}",
                band + 1,
                k + 1,
                eig.values[k * eig.num_bands + band]
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
