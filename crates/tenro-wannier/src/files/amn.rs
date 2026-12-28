use std::collections::HashSet;
use std::io::{Read, Write};

use tenferro_tensor::Complex64;

use super::parse::{next_content_line, parse_error, parse_f64, parse_usize, read_text, tokens};
use crate::{ComplexMatrix, ParseErrorKind, Result, WannierError};

/// Contents of a `.amn` file.
#[derive(Clone, Debug, PartialEq)]
pub struct Amn {
    /// First comment line of the file.
    pub comment: String,
    /// Number of bands.
    pub num_bands: usize,
    /// Number of k points.
    pub num_kpts: usize,
    /// Number of Wannier functions (projections).
    pub num_wann: usize,
    /// One `num_bands` by `num_wann` matrix per k point.
    pub values: Vec<ComplexMatrix>,
}

/// Reads a `.amn` file.
///
/// # Errors
///
/// Returns a typed parse error with the line number for malformed input.
pub fn read_amn<R: Read>(reader: R) -> Result<Amn> {
    let text = read_text(reader)?;
    let mut lines = text.lines().enumerate();
    let comment = lines
        .next()
        .map(|(_, line)| line.trim_end_matches('\r').to_string())
        .unwrap_or_default();

    let (header_line, header_text) = next_content_line(&mut lines)
        .ok_or_else(|| parse_error("amn", 1, ParseErrorKind::UnexpectedEof))?;
    let header = tokens("amn", header_line, header_text, 3)?;
    let num_bands = parse_usize("amn", header_line, header[0])?;
    let num_kpts = parse_usize("amn", header_line, header[1])?;
    let num_wann = parse_usize("amn", header_line, header[2])?;
    if num_bands == 0 || num_kpts == 0 || num_wann == 0 {
        return Err(parse_error(
            "amn",
            header_line,
            ParseErrorKind::InvalidValue,
        ));
    }
    let per_k = num_bands
        .checked_mul(num_wann)
        .ok_or_else(|| parse_error("amn", header_line, ParseErrorKind::InvalidValue))?;
    let total = num_kpts
        .checked_mul(per_k)
        .ok_or_else(|| parse_error("amn", header_line, ParseErrorKind::InvalidValue))?;

    let mut records: Vec<(usize, usize, usize, Complex64, usize)> = Vec::new();
    let mut seen = HashSet::new();
    while let Some((line, line_text)) = next_content_line(&mut lines) {
        let fields = tokens("amn", line, line_text, 5)?;
        let band = parse_usize("amn", line, fields[0])?;
        let projection = parse_usize("amn", line, fields[1])?;
        let k = parse_usize("amn", line, fields[2])?;
        if band == 0
            || band > num_bands
            || projection == 0
            || projection > num_wann
            || k == 0
            || k > num_kpts
        {
            return Err(parse_error("amn", line, ParseErrorKind::InvalidIndex));
        }
        let band = band - 1;
        let projection = projection - 1;
        let k = k - 1;
        if !seen.insert((k, projection, band)) {
            return Err(parse_error("amn", line, ParseErrorKind::DuplicateEntry));
        }
        let re = parse_f64("amn", line, fields[3])?;
        let im = parse_f64("amn", line, fields[4])?;
        records.push((band, projection, k, Complex64::new(re, im), line));
    }
    if records.len() != total {
        return Err(parse_error("amn", 1, ParseErrorKind::MissingEntry));
    }
    // The header counts now match the number of parsed records, so the
    // allocations below are bounded by the input size.
    let mut values: Vec<ComplexMatrix> = (0..num_kpts)
        .map(|_| ComplexMatrix::zeros(num_bands, num_wann))
        .collect();
    for (band, projection, k, value, _line) in records {
        *values[k].get_mut(band, projection) = value;
    }
    Ok(Amn {
        comment,
        num_bands,
        num_kpts,
        num_wann,
        values,
    })
}

/// Writes a `.amn` file.
///
/// # Errors
///
/// Returns [`WannierError::DimensionMismatch`] or
/// [`WannierError::InvalidInput`] when the structure is inconsistent, and
/// [`WannierError::Io`] on write failure.
pub fn write_amn<W: Write>(writer: &mut W, amn: &Amn) -> Result<()> {
    if amn.num_bands == 0 || amn.num_kpts == 0 || amn.num_wann == 0 {
        return Err(WannierError::InvalidInput {
            context: "amn header counts must be positive",
        });
    }
    if amn.values.len() != amn.num_kpts {
        return Err(WannierError::DimensionMismatch {
            context: "amn k-point matrices",
            expected: amn.num_kpts,
            actual: amn.values.len(),
        });
    }
    writeln!(writer, "{}", amn.comment)?;
    writeln!(
        writer,
        "{} {} {}",
        amn.num_bands, amn.num_kpts, amn.num_wann
    )?;
    for (k, matrix) in amn.values.iter().enumerate() {
        if matrix.nrows() != amn.num_bands || matrix.ncols() != amn.num_wann {
            return Err(WannierError::DimensionMismatch {
                context: "amn projection matrix",
                expected: amn.num_bands * amn.num_wann,
                actual: matrix.nrows() * matrix.ncols(),
            });
        }
        for projection in 0..amn.num_wann {
            for band in 0..amn.num_bands {
                let value = matrix.get(band, projection);
                writeln!(
                    writer,
                    "{} {} {} {:.17e} {:.17e}",
                    band + 1,
                    projection + 1,
                    k + 1,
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
