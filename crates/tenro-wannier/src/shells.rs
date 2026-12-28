//! Shells of b vectors and their finite-difference weights.
//!
//! This follows section 1.6 of the LCAO part of the book: shells are added in
//! order of increasing length, their weights solve
//! `sum_b w_b b_alpha b_beta = delta_{alpha beta}` by least squares, and a
//! linearly dependent shell is discarded. The defaults below use the singular
//! value and residual tolerances named in the book (`1e-5`). The book names the
//! shell limit `Wannier.MaxShells` with default `12`; the default `36` here is
//! this crate's choice.

use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::TypedTensor;

use crate::{Result, WannierError};

/// One link vector and the weight shared by all vectors of its shell.
#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    /// The b vector in Cartesian reciprocal coordinates.
    pub b: [f64; 3],
    /// The weight `w_b` of this link.
    pub weight: f64,
}

/// One shell of b vectors of equal length.
#[derive(Clone, Debug, PartialEq)]
pub struct Shell {
    /// The b vectors belonging to this shell.
    pub vectors: Vec<[f64; 3]>,
    /// The weight shared by every vector in this shell.
    pub weight: f64,
}

/// Options of the automatic shell search.
#[derive(Clone, Debug, PartialEq)]
pub struct ShellSearchOptions {
    /// Maximum number of candidate shells examined; the book's `Wannier.MaxShells`
    /// defaults to 12, and 36 is this crate's choice.
    pub max_shells: usize,
    /// Relative tolerance used to group vectors of equal length.
    pub length_tolerance: f64,
    /// Singular values below this are treated as linear dependence.
    pub singular_value_tolerance: f64,
    /// Largest allowed component residual of the completeness relation.
    pub completeness_tolerance: f64,
}

impl Default for ShellSearchOptions {
    fn default() -> Self {
        Self {
            max_shells: 36,
            length_tolerance: 1e-6,
            singular_value_tolerance: 1e-5,
            completeness_tolerance: 1e-5,
        }
    }
}

/// A complete set of b-vector shells with their weights.
#[derive(Clone, Debug, PartialEq)]
pub struct Shells {
    shells: Vec<Shell>,
    links: Vec<Link>,
    opposite_vector_tolerance: f64,
}

impl Shells {
    /// Builds a set of shells from explicit shells and weights.
    ///
    /// # Errors
    ///
    /// Rejects an empty shell, a non-finite vector or weight, and a shape
    /// overflow.
    pub fn new(shells: Vec<Shell>) -> Result<Self> {
        Self::with_opposite_vector_tolerance(shells, ShellSearchOptions::default().length_tolerance)
    }

    fn with_opposite_vector_tolerance(
        shells: Vec<Shell>,
        opposite_vector_tolerance: f64,
    ) -> Result<Self> {
        let mut links = Vec::new();
        for shell in &shells {
            if shell.vectors.is_empty() {
                return Err(WannierError::InvalidInput {
                    context: "empty b-vector shell",
                });
            }
            if !shell.weight.is_finite() {
                return Err(WannierError::NonFinite {
                    context: "shell weight",
                });
            }
            for b in &shell.vectors {
                if !b.iter().all(|value| value.is_finite()) {
                    return Err(WannierError::NonFinite {
                        context: "b vector",
                    });
                }
                links.push(Link {
                    b: *b,
                    weight: shell.weight,
                });
            }
        }
        Ok(Self {
            shells,
            links,
            opposite_vector_tolerance,
        })
    }

    /// Relative tolerance used to check that a shell contains both `b` and `-b`.
    pub(crate) fn opposite_vector_tolerance(&self) -> f64 {
        self.opposite_vector_tolerance
    }

    /// The shells in increasing-length order.
    pub fn shells(&self) -> &[Shell] {
        &self.shells
    }

    /// All links in shell order, with the vectors inside each shell in their
    /// stored order. This is the order of the overlap matrices passed to
    /// [`crate::spread::spread`] and [`crate::spread::gradient`].
    pub fn links(&self) -> &[Link] {
        &self.links
    }

    /// Number of links (`sum` of shell multiplicities).
    pub fn n_links(&self) -> usize {
        self.links.len()
    }

    /// Largest absolute component residual of
    /// `sum_b w_b b_alpha b_beta - delta_{alpha beta}`.
    pub fn completeness_residual(&self) -> f64 {
        let mut sum = [[0.0_f64; 3]; 3];
        for link in &self.links {
            for (alpha, &ba) in link.b.iter().enumerate() {
                for (beta, &bb) in link.b.iter().enumerate() {
                    sum[alpha][beta] += link.weight * ba * bb;
                }
            }
        }
        let mut residual = 0.0_f64;
        for (alpha, row) in sum.iter().enumerate() {
            for (beta, value) in row.iter().enumerate() {
                let target = if alpha == beta { 1.0 } else { 0.0 };
                residual = residual.max((*value - target).abs());
            }
        }
        residual
    }

    /// Checks the completeness relation to the requested tolerance.
    ///
    /// # Errors
    ///
    /// Returns [`WannierError::IncompleteShells`] with the largest residual
    /// when the relation is not satisfied.
    pub fn check_completeness(&self, tolerance: f64) -> Result<()> {
        let max_residual = self.completeness_residual();
        if max_residual <= tolerance {
            Ok(())
        } else {
            Err(WannierError::IncompleteShells { max_residual })
        }
    }
}

fn shell_column(vectors: &[[f64; 3]]) -> [f64; 6] {
    let mut column = [0.0_f64; 6];
    for b in vectors {
        column[0] += b[0] * b[0];
        column[1] += b[1] * b[1];
        column[2] += b[2] * b[2];
        column[3] += b[0] * b[1];
        column[4] += b[1] * b[2];
        column[5] += b[2] * b[0];
    }
    column
}

/// Returns the first vector whose opposite is absent from `vectors`.
pub(crate) fn missing_opposite_vector(vectors: &[[f64; 3]], tolerance: f64) -> Option<[f64; 3]> {
    for b in vectors {
        let length = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
        let threshold = tolerance * length;
        let paired = vectors.iter().any(|other| {
            (b[0] + other[0]).abs() <= threshold
                && (b[1] + other[1]).abs() <= threshold
                && (b[2] + other[2]).abs() <= threshold
        });
        if !paired {
            return Some(*b);
        }
    }
    None
}

/// Finds the shortest complete set of shells from a plain list of candidate b
/// vectors.
///
/// Vectors of equal length are grouped into one shell. Candidate shells are
/// considered in increasing order of length; a shell whose coefficient column
/// makes the 6-by-N matrix rank deficient is discarded. The search stops as
/// soon as the least-squares weights satisfy the six independent components of
/// the completeness relation.
///
/// # Errors
///
/// Rejects non-finite or zero vectors, invalid options, a shell that does not
/// contain both `b` and `-b` ([`WannierError::MissingOppositeVector`]), a
/// linear algebra failure from tenferro, and
/// [`WannierError::ShellSearchFailed`] when no complete set is found within
/// `max_shells`.
pub fn find_shells(candidate_b: &[[f64; 3]], options: &ShellSearchOptions) -> Result<Shells> {
    if options.max_shells == 0 {
        return Err(WannierError::InvalidInput {
            context: "max_shells must be positive",
        });
    }
    if !options.length_tolerance.is_finite()
        || options.length_tolerance < 0.0
        || !options.singular_value_tolerance.is_finite()
        || options.singular_value_tolerance <= 0.0
        || !options.completeness_tolerance.is_finite()
        || options.completeness_tolerance <= 0.0
    {
        return Err(WannierError::InvalidInput {
            context: "invalid shell search tolerance",
        });
    }

    let mut lengths = Vec::with_capacity(candidate_b.len());
    for b in candidate_b {
        if !b.iter().all(|value| value.is_finite()) {
            return Err(WannierError::NonFinite {
                context: "b vector",
            });
        }
        let length = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
        if length == 0.0 {
            return Err(WannierError::InvalidInput {
                context: "zero b vector",
            });
        }
        lengths.push((length, *b));
    }
    lengths.sort_by(|left, right| {
        left.0
            .total_cmp(&right.0)
            .then_with(|| left.1[0].total_cmp(&right.1[0]))
            .then_with(|| left.1[1].total_cmp(&right.1[1]))
            .then_with(|| left.1[2].total_cmp(&right.1[2]))
    });

    let mut groups: Vec<(f64, Vec<[f64; 3]>)> = Vec::new();
    for (length, b) in lengths {
        if let Some((group_length, vectors)) = groups.last_mut()
            && (length - *group_length).abs() <= options.length_tolerance * *group_length
        {
            vectors.push(b);
            continue;
        }
        groups.push((length, vec![b]));
    }

    let mut engine = CpuEngine::serial();
    let q_data = [1.0_f64, 1.0, 1.0, 0.0, 0.0, 0.0];
    let q = TypedTensor::<f64>::from_vec_col_major(vec![6, 1], q_data.to_vec())?;
    let mut accepted_vectors: Vec<Vec<[f64; 3]>> = Vec::new();
    let mut accepted_columns: Vec<[f64; 6]> = Vec::new();
    let mut max_residual = f64::INFINITY;

    let mut shells_tried = 0usize;
    for (index, (_, vectors)) in groups.into_iter().take(options.max_shells).enumerate() {
        shells_tried += 1;
        if let Some(b) = missing_opposite_vector(&vectors, options.length_tolerance) {
            return Err(WannierError::MissingOppositeVector { shell: index, b });
        }
        if accepted_columns.len() >= 6 {
            // A 6-by-N matrix with N > 6 has linearly dependent columns.
            continue;
        }
        let column = shell_column(&vectors);
        let ncols = accepted_columns.len() + 1;
        let mut a_data = Vec::with_capacity(6 * ncols);
        for existing in &accepted_columns {
            a_data.extend_from_slice(existing);
        }
        a_data.extend_from_slice(&column);
        let a = TypedTensor::<f64>::from_vec_col_major(vec![6, ncols], a_data)?;
        let singular = a.svdvals(&mut engine)?;
        let singular_values = singular.host_data()?;
        if singular_values
            .iter()
            .any(|value| *value < options.singular_value_tolerance)
        {
            continue;
        }

        let weights_tensor = a.lstsq(&q, &mut engine)?;
        let weights = weights_tensor.host_data()?;
        let mut residual = 0.0_f64;
        for row in 0..6 {
            let mut value = 0.0_f64;
            for col in 0..ncols {
                let coefficient = if col < accepted_columns.len() {
                    accepted_columns[col][row]
                } else {
                    column[row]
                };
                value += weights[col] * coefficient;
            }
            residual = residual.max((value - q_data[row]).abs());
        }
        max_residual = residual;
        accepted_vectors.push(vectors);
        accepted_columns.push(column);

        if residual <= options.completeness_tolerance {
            let mut shells = Vec::with_capacity(accepted_vectors.len());
            for (vectors, weight) in accepted_vectors.into_iter().zip(weights.iter().copied()) {
                shells.push(Shell { vectors, weight });
            }
            let shells = Shells::with_opposite_vector_tolerance(shells, options.length_tolerance)?;
            shells.check_completeness(options.completeness_tolerance)?;
            return Ok(shells);
        }
    }

    Err(WannierError::ShellSearchFailed {
        shells_tried,
        max_residual,
    })
}

#[cfg(test)]
mod tests;
