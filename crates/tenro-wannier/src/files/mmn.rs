use std::collections::HashSet;
use std::io::{Read, Write};

use tenferro_tensor::Complex64;

use super::parse::{
    next_content_line, parse_error, parse_f64, parse_i32, parse_usize, read_text, tokens,
};
use crate::{ComplexMatrix, ParseErrorKind, Result, WannierError};

/// One `(k, k+b)` block of overlap matrices.
#[derive(Clone, Debug, PartialEq)]
pub struct MmnBlock {
    /// Zero-based index of the k point (the file stores one-based indices).
    pub k: usize,
    /// Zero-based index of the periodic image of `k+b`.
    pub kp: usize,
    /// Reciprocal-lattice vector (integer coefficients) that brings `kp` to
    /// the actual `k+b`.
    pub g: [i32; 3],
    /// Overlap matrix `M_mn(k, b)`.
    pub overlap: ComplexMatrix,
}

/// Contents of a `.mmn` file.
#[derive(Clone, Debug, PartialEq)]
pub struct Mmn {
    /// First comment line of the file.
    pub comment: String,
    /// Number of bands.
    pub num_bands: usize,
    /// Number of k points.
    pub num_kpts: usize,
    /// Number of nearest neighbours per k point.
    pub num_neighbors: usize,
    /// Overlap blocks in file order. Every k point must occur `num_neighbors`
    /// times; the block order itself is not constrained.
    pub blocks: Vec<MmnBlock>,
}

/// Reads a `.mmn` file.
///
/// # Errors
///
/// Returns a typed parse error with the line number for malformed input.
pub fn read_mmn<R: Read>(reader: R) -> Result<Mmn> {
    let text = read_text(reader)?;
    let mut lines = text.lines().enumerate();
    let comment = lines
        .next()
        .map(|(_, line)| line.trim_end_matches('\r').to_string())
        .unwrap_or_default();

    let (header_line, header_text) = next_content_line(&mut lines)
        .ok_or_else(|| parse_error("mmn", 1, ParseErrorKind::UnexpectedEof))?;
    let header = tokens("mmn", header_line, header_text, 3)?;
    let num_bands = parse_usize("mmn", header_line, header[0])?;
    let num_kpts = parse_usize("mmn", header_line, header[1])?;
    let num_neighbors = parse_usize("mmn", header_line, header[2])?;
    if num_bands == 0 || num_kpts == 0 || num_neighbors == 0 {
        return Err(parse_error(
            "mmn",
            header_line,
            ParseErrorKind::InvalidValue,
        ));
    }

    let total = num_kpts
        .checked_mul(num_neighbors)
        .ok_or_else(|| parse_error("mmn", header_line, ParseErrorKind::InvalidValue))?;
    let matrix_entries = num_bands
        .checked_mul(num_bands)
        .ok_or_else(|| parse_error("mmn", header_line, ParseErrorKind::InvalidValue))?;
    let mut blocks = Vec::new();
    let mut seen_links = HashSet::new();
    for _ in 0..total {
        let (block_line, block_text) = next_content_line(&mut lines)
            .ok_or_else(|| parse_error("mmn", header_line, ParseErrorKind::UnexpectedEof))?;
        let fields = tokens("mmn", block_line, block_text, 5)?;
        let k = parse_usize("mmn", block_line, fields[0])?;
        let kp = parse_usize("mmn", block_line, fields[1])?;
        if k == 0 || k > num_kpts || kp == 0 || kp > num_kpts {
            return Err(parse_error("mmn", block_line, ParseErrorKind::InvalidIndex));
        }
        let g = [
            parse_i32("mmn", block_line, fields[2])?,
            parse_i32("mmn", block_line, fields[3])?,
            parse_i32("mmn", block_line, fields[4])?,
        ];
        if !seen_links.insert((k - 1, kp - 1, g)) {
            return Err(parse_error(
                "mmn",
                block_line,
                ParseErrorKind::DuplicateEntry,
            ));
        }
        let mut data = Vec::new();
        for _ in 0..matrix_entries {
            let (line, line_text) = next_content_line(&mut lines)
                .ok_or_else(|| parse_error("mmn", block_line, ParseErrorKind::UnexpectedEof))?;
            let values = tokens("mmn", line, line_text, 2)?;
            let re = parse_f64("mmn", line, values[0])?;
            let im = parse_f64("mmn", line, values[1])?;
            data.push(Complex64::new(re, im));
        }
        let overlap = ComplexMatrix::from_col_major(num_bands, num_bands, data)?;
        blocks.push(MmnBlock {
            k: k - 1,
            kp: kp - 1,
            g,
            overlap,
        });
    }
    if let Some((line, _)) = next_content_line(&mut lines) {
        return Err(parse_error("mmn", line, ParseErrorKind::UnexpectedContent));
    }
    // `num_kpts` is bounded by the number of blocks actually read, so this
    // allocation cannot be driven by an unverified header count.
    let mut coverage = vec![0usize; num_kpts];
    for block in &blocks {
        coverage[block.k] += 1;
    }
    if coverage.iter().any(|&count| count != num_neighbors) {
        return Err(parse_error(
            "mmn",
            header_line,
            ParseErrorKind::InvalidValue,
        ));
    }
    Ok(Mmn {
        comment,
        num_bands,
        num_kpts,
        num_neighbors,
        blocks,
    })
}

/// Writes a `.mmn` file.
///
/// The matrix elements are written in column-major order, i.e. with the first
/// index `m` fastest as required by the documented format.
///
/// # Errors
///
/// Returns [`WannierError::DimensionMismatch`] or
/// [`WannierError::InvalidInput`] when the structure is inconsistent, and
/// [`WannierError::Io`] on write failure.
pub fn write_mmn<W: Write>(writer: &mut W, mmn: &Mmn) -> Result<()> {
    if mmn.num_bands == 0 || mmn.num_kpts == 0 || mmn.num_neighbors == 0 {
        return Err(WannierError::InvalidInput {
            context: "mmn header counts must be positive",
        });
    }
    let expected =
        mmn.num_kpts
            .checked_mul(mmn.num_neighbors)
            .ok_or(WannierError::InvalidInput {
                context: "mmn block count overflow",
            })?;
    if mmn.blocks.len() != expected {
        return Err(WannierError::DimensionMismatch {
            context: "mmn blocks",
            expected,
            actual: mmn.blocks.len(),
        });
    }
    writeln!(writer, "{}", mmn.comment)?;
    writeln!(
        writer,
        "{} {} {}",
        mmn.num_bands, mmn.num_kpts, mmn.num_neighbors
    )?;
    for block in &mmn.blocks {
        if block.k >= mmn.num_kpts || block.kp >= mmn.num_kpts {
            return Err(WannierError::InvalidInput {
                context: "mmn k index out of range",
            });
        }
        if block.overlap.nrows() != mmn.num_bands || block.overlap.ncols() != mmn.num_bands {
            return Err(WannierError::DimensionMismatch {
                context: "mmn overlap matrix",
                expected: mmn.num_bands * mmn.num_bands,
                actual: block.overlap.nrows() * block.overlap.ncols(),
            });
        }
        writeln!(
            writer,
            "{} {} {} {} {}",
            block.k + 1,
            block.kp + 1,
            block.g[0],
            block.g[1],
            block.g[2]
        )?;
        for value in block.overlap.data() {
            writeln!(writer, "{:.17e} {:.17e}", value.re, value.im)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
