//! Uniform k meshes and typed k-point lists.
//!
//! Fractional reciprocal coordinates `k` are mapped to Cartesian wave vectors
//! by [`Cell::reciprocal_to_cartesian`](crate::Cell::reciprocal_to_cartesian).
//! Coordinates of weighted points ([`WeightedKPoint`]) are wrapped into
//! `[0, 1)`; a [`Path`] preserves its coordinates as given.
//!
//! The kind of a k-point list is part of its type through [`KList`]: a full
//! list, a list of star representatives with their star weights, or a path.
//! An explicit list that is not recognized as a complete uniform mesh is
//! rejected as ambiguous unless the caller explicitly constructs a full list
//! with [`FullMesh::from_explicit`] (a full list without symmetrization).

use std::collections::HashMap;
use std::fmt;

use crate::{COORD_TOL, Vector3, wrap_fractional};

/// Tolerance for comparing fractional k-point coordinates modulo one.
///
/// This is an exactness tolerance, not a rounding tolerance: a uniform mesh
/// written with fewer digits than `f64` (for example a `3x3x1` mesh with 8
/// decimals) is rejected as ambiguous rather than snapped. Input readers
/// should build a [`UniformMesh`] from the declared dimensions and shift.
pub const KMESH_COORD_TOL: f64 = COORD_TOL;

/// Tolerance for checking that k-point weights sum to one.
pub const WEIGHT_TOL: f64 = 1.0e-9;

/// A k point with a weight.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedKPoint {
    /// Fractional reciprocal coordinates, wrapped into `[0, 1)`.
    pub frac: Vector3,
    /// Weight of this point (or star).
    pub weight: f64,
}

/// A uniform k mesh with a shift.
///
/// For each axis `d`, the fractional coordinates are
/// `((i + shift[d]) / dims[d]) mod 1` for `i = 0 .. dims[d] - 1`.
/// `shift[d]` is measured in grid steps and stored modulo 1: `0.0` is a
/// Gamma-centred mesh and `0.5` is the half-grid shift (for example
/// `sk1 = sk2 = sk3 = 1` in Quantum ESPRESSO's input).
#[derive(Debug, Clone, PartialEq)]
pub struct UniformMesh {
    dims: [usize; 3],
    shift: [f64; 3],
}

impl UniformMesh {
    /// Creates a uniform mesh with the given dimensions and grid-step shift.
    ///
    /// Every dimension must be at least one and the shift must be finite.
    /// The shift is wrapped into `[0, 1)`.
    ///
    /// # Errors
    ///
    /// Returns [`KMeshError::ZeroDimension`] if a dimension is zero,
    /// [`KMeshError::TooManyPoints`] if the number of points overflows
    /// `usize`, and [`KMeshError::NonFiniteShift`] if a shift component is
    /// not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_crystal::UniformMesh;
    ///
    /// let mesh = UniformMesh::new([2, 2, 2], [0.5, 0.0, 0.0]).unwrap();
    /// assert_eq!(mesh.dims(), [2, 2, 2]);
    /// assert_eq!(mesh.len(), 8);
    /// assert_eq!(mesh.weight(), 0.125);
    /// ```
    pub fn new(dims: [usize; 3], shift: [f64; 3]) -> Result<Self, KMeshError> {
        for (axis, &dim) in dims.iter().enumerate() {
            if dim == 0 {
                return Err(KMeshError::ZeroDimension { axis });
            }
        }
        if dims[0]
            .checked_mul(dims[1])
            .and_then(|value| value.checked_mul(dims[2]))
            .is_none()
        {
            return Err(KMeshError::TooManyPoints);
        }
        let mut normalized_shift = [0.0; 3];
        for (axis, &component) in shift.iter().enumerate() {
            if !component.is_finite() {
                return Err(KMeshError::NonFiniteShift { axis });
            }
            normalized_shift[axis] = normalize_shift_component(component);
        }
        Ok(Self {
            dims,
            shift: normalized_shift,
        })
    }

    /// Mesh dimensions along the three reciprocal axes.
    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// Grid-step shift along the three reciprocal axes, in `[0, 1)`.
    pub fn shift(&self) -> [f64; 3] {
        self.shift
    }

    /// Number of points in the full mesh.
    pub fn len(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    /// Always false: a uniform mesh has at least one point.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Weight of every point of the full mesh.
    pub fn weight(&self) -> f64 {
        1.0 / self.len() as f64
    }

    /// Iterates over all mesh points in lexicographic index order
    /// `(i0, i1, i2)`, with the third index changing fastest.
    pub fn points(&self) -> impl Iterator<Item = Vector3> {
        let [n0, n1, n2] = self.dims;
        let shift = self.shift;
        (0..n0).flat_map(move |i0| {
            (0..n1).flat_map(move |i1| {
                (0..n2).map(move |i2| {
                    [
                        wrap_fractional((i0 as f64 + shift[0]) / n0 as f64),
                        wrap_fractional((i1 as f64 + shift[1]) / n1 as f64),
                        wrap_fractional((i2 as f64 + shift[2]) / n2 as f64),
                    ]
                })
            })
        })
    }
}

/// A full list of k points with weights summing to one.
///
/// When the points form a complete uniform mesh with equal weights
/// `1 / len` (within [`WEIGHT_TOL`]), `uniform_mesh` records its dimensions
/// and shift. An explicit full list that does not form one keeps
/// `uniform_mesh = None`; it is a full list without symmetrization.
#[derive(Debug, Clone, PartialEq)]
pub struct FullMesh {
    points: Vec<WeightedKPoint>,
    uniform: Option<UniformMesh>,
}

impl FullMesh {
    /// Builds the full mesh of a [`UniformMesh`] with equal weights.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_crystal::{FullMesh, UniformMesh};
    ///
    /// let mesh = UniformMesh::new([2, 2, 1], [0.0, 0.0, 0.0]).unwrap();
    /// let full = FullMesh::uniform(mesh.clone());
    /// assert_eq!(full.len(), 4);
    /// assert_eq!(full.uniform_mesh(), Some(&mesh));
    /// ```
    pub fn uniform(mesh: UniformMesh) -> Self {
        let weight = mesh.weight();
        let points = mesh
            .points()
            .map(|frac| WeightedKPoint { frac, weight })
            .collect();
        Self {
            points,
            uniform: Some(mesh),
        }
    }

    /// Builds an explicit full list without symmetrization.
    ///
    /// The points must be distinct, the weights positive and normalized to
    /// one. If the point set happens to form a complete uniform mesh with
    /// equal weights `1 / len` (within [`WEIGHT_TOL`]), its descriptor is
    /// recorded; otherwise the list is kept as an explicit full list with no
    /// symmetry reduction.
    ///
    /// # Errors
    ///
    /// Returns [`KMeshError::WeightsLengthMismatch`] if the slices have
    /// different lengths, [`KMeshError::EmptyList`] for an empty list,
    /// [`KMeshError::NonFiniteCoordinate`] or [`KMeshError::NonFiniteWeight`]
    /// for non-finite input, [`KMeshError::NonPositiveWeight`] for a weight
    /// that is not positive, [`KMeshError::DuplicatePoint`] if two points
    /// coincide modulo one, and [`KMeshError::WeightsNotNormalized`] if the
    /// weights do not sum to one within [`WEIGHT_TOL`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_crystal::FullMesh;
    ///
    /// let points = [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]];
    /// let weights = [0.25, 0.75];
    /// let full = FullMesh::from_explicit(&points, &weights).unwrap();
    /// assert_eq!(full.len(), 2);
    /// assert!(full.uniform_mesh().is_none());
    /// ```
    pub fn from_explicit(points: &[Vector3], weights: &[f64]) -> Result<Self, KMeshError> {
        if points.len() != weights.len() {
            return Err(KMeshError::WeightsLengthMismatch {
                points: points.len(),
                weights: weights.len(),
            });
        }
        let weighted = points
            .iter()
            .zip(weights.iter())
            .map(|(&frac, &weight)| WeightedKPoint { frac, weight })
            .collect();
        let points = validate_weighted(weighted)?;
        let uniform = detect_uniform(&points);
        Ok(Self { points, uniform })
    }

    /// Points and weights of the full list.
    pub fn points(&self) -> &[WeightedKPoint] {
        &self.points
    }

    /// Uniform-mesh descriptor, if the points form a complete uniform mesh
    /// with equal weights `1 / len` (within [`WEIGHT_TOL`]).
    ///
    /// The stored points may be in a different order from
    /// [`UniformMesh::points`].
    pub fn uniform_mesh(&self) -> Option<&UniformMesh> {
        self.uniform.as_ref()
    }

    /// Number of k points in the list.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Always false: a full list has at least one point.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Sum of the weights (one up to [`WEIGHT_TOL`]).
    pub fn weight_sum(&self) -> f64 {
        ordered_sum(&self.points)
    }
}

/// Star representatives of a k mesh with the weights of their stars.
///
/// A list produced by symmetry reduction remembers the full weighted mesh it
/// came from, so that it can be expanded and validated against the same
/// weighted subgroup later. Two representative lists compare equal when their
/// points and weights agree; the remembered source mesh is not part of
/// equality. Because expansion uses the remembered source when one is
/// present, two lists that compare equal can expand differently.
#[derive(Debug, Clone)]
pub struct Representatives {
    points: Vec<WeightedKPoint>,
    source_full: Option<FullMesh>,
}

impl PartialEq for Representatives {
    fn eq(&self, other: &Self) -> bool {
        self.points == other.points
    }
}

impl Representatives {
    /// Builds a representative list from `(fractional k, star weight)` pairs.
    ///
    /// Coordinates are wrapped into `[0, 1)`. Points must be distinct,
    /// weights finite, positive and normalized to one.
    ///
    /// # Errors
    ///
    /// Returns [`KMeshError::EmptyList`] for an empty iterator,
    /// [`KMeshError::NonFiniteCoordinate`] or [`KMeshError::NonFiniteWeight`]
    /// for non-finite input, [`KMeshError::NonPositiveWeight`] for a weight
    /// that is not positive, [`KMeshError::DuplicatePoint`] if two points
    /// coincide modulo one, and [`KMeshError::WeightsNotNormalized`] if the
    /// weights do not sum to one within [`WEIGHT_TOL`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_crystal::Representatives;
    ///
    /// let reps = Representatives::new([
    ///     ([0.0, 0.0, 0.0], 0.5),
    ///     ([0.5, 0.0, 0.0], 0.5),
    /// ])
    /// .unwrap();
    /// assert_eq!(reps.len(), 2);
    /// assert_eq!(reps.weight_sum(), 1.0);
    /// ```
    pub fn new(points: impl IntoIterator<Item = (Vector3, f64)>) -> Result<Self, KMeshError> {
        let weighted = points
            .into_iter()
            .map(|(frac, weight)| WeightedKPoint { frac, weight })
            .collect();
        let points = validate_weighted(weighted)?;
        Ok(Self {
            points,
            source_full: None,
        })
    }

    /// Records the weighted full mesh from which a reduced representative list
    /// was produced.
    pub(crate) fn set_source_full(&mut self, full: FullMesh) {
        self.source_full = Some(full);
    }

    /// Full weighted mesh from which this list was reduced.
    pub(crate) fn source_full(&self) -> Option<&FullMesh> {
        self.source_full.as_ref()
    }

    /// Uniform mesh descriptor of the mesh from which this list was reduced,
    /// if it was produced by [`crate::Symmetry::reduce_uniform_mesh`] or from
    /// a uniform-descriptor full list.
    pub fn source_mesh(&self) -> Option<&UniformMesh> {
        self.source_full.as_ref().and_then(FullMesh::uniform_mesh)
    }

    /// Representatives with their star weights.
    pub fn points(&self) -> &[WeightedKPoint] {
        &self.points
    }

    /// Number of representatives.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Always false: a representative list has at least one point.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Sum of the star weights (one up to [`WEIGHT_TOL`]).
    pub fn weight_sum(&self) -> f64 {
        ordered_sum(&self.points)
    }

    /// Expands the representatives to their stars under `rotations`.
    ///
    /// The identity is included implicitly. Every rotation must be unimodular
    /// (determinant `+1` or `-1`). The list must contain the full symmetry
    /// group of the representative list; a proper subgroup (for example a
    /// lone three-fold generator) produces partial stars. Each star point
    /// receives the representative's weight divided by the star size, so the
    /// expanded weights still sum to one. The returned full list is checked
    /// for duplicates and, if it forms a uniform mesh with equal weights
    /// `1 / len` within [`WEIGHT_TOL`], carries that descriptor; otherwise
    /// `uniform_mesh` is `None`. The symmetry of the expanded list is checked
    /// by the caller (step B3).
    ///
    /// # Errors
    ///
    /// Returns [`KMeshError::InvalidRotation`] if a rotation does not have
    /// determinant `+1` or `-1`, [`KMeshError::DuplicatePoint`] if stars of
    /// different representatives overlap (indices are representative indices),
    /// and [`KMeshError::WeightsNotNormalized`] if the expanded weights do
    /// not sum to one within [`WEIGHT_TOL`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_crystal::{ReciprocalRotation, Representatives};
    ///
    /// let reps = Representatives::new([([0.25, 0.0, 0.0], 1.0)]).unwrap();
    /// let r90 = ReciprocalRotation::new([[0, -1, 0], [1, 0, 0], [0, 0, 1]]);
    /// let r180 = ReciprocalRotation::new([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]);
    /// let r270 = ReciprocalRotation::new([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]);
    /// let expanded = reps.expand(&[r90, r180, r270]).unwrap();
    /// assert_eq!(expanded.len(), 4);
    /// assert_eq!(expanded.weight_sum(), 1.0);
    /// ```
    pub fn expand(&self, rotations: &[ReciprocalRotation]) -> Result<FullMesh, KMeshError> {
        for (index, rotation) in rotations.iter().enumerate() {
            let det = determinant(rotation.matrix());
            if det != 1 && det != -1 {
                return Err(KMeshError::InvalidRotation { index });
            }
        }
        let mut expanded = Vec::new();
        let mut representative_of = Vec::new();
        for (rep_index, representative) in self.points.iter().enumerate() {
            let mut images = vec![representative.frac];
            for rotation in rotations {
                let image = rotation.apply(representative.frac);
                if !images.iter().any(|existing| same_point(*existing, image)) {
                    images.push(image);
                }
            }
            let star_size = images.len() as f64;
            let weight = representative.weight / star_size;
            for image in images {
                expanded.push(WeightedKPoint {
                    frac: image,
                    weight,
                });
                representative_of.push(rep_index);
            }
        }
        let points = match validate_weighted(expanded) {
            Ok(points) => points,
            Err(KMeshError::DuplicatePoint { first, second }) => {
                return Err(KMeshError::DuplicatePoint {
                    first: representative_of[first],
                    second: representative_of[second],
                });
            }
            Err(error) => return Err(error),
        };
        let uniform = detect_uniform(&points);
        Ok(FullMesh { points, uniform })
    }
}

/// A band path: an ordered list of k points without density weights.
#[derive(Debug, Clone, PartialEq)]
pub struct Path {
    points: Vec<Vector3>,
}

impl Path {
    /// Builds a path from ordered fractional k points.
    ///
    /// Coordinates are preserved as given (not wrapped modulo one), so path
    /// geometry and endpoints across a reciprocal-lattice vector are retained.
    /// The list must be non-empty.
    ///
    /// # Errors
    ///
    /// Returns [`KMeshError::NonFiniteCoordinate`] if a coordinate is not
    /// finite and [`KMeshError::EmptyList`] if the iterator is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_crystal::Path;
    ///
    /// let path = Path::new([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]).unwrap();
    /// assert_eq!(path.len(), 2);
    /// assert_eq!(path.points()[1], [1.0, 0.0, 0.0]);
    /// ```
    pub fn new(points: impl IntoIterator<Item = Vector3>) -> Result<Self, KMeshError> {
        let mut out = Vec::new();
        for frac in points {
            if frac.iter().all(|component| component.is_finite()) {
                out.push(frac);
            } else {
                return Err(KMeshError::NonFiniteCoordinate);
            }
        }
        if out.is_empty() {
            return Err(KMeshError::EmptyList);
        }
        Ok(Self { points: out })
    }

    /// Ordered fractional k points of the path.
    pub fn points(&self) -> &[Vector3] {
        &self.points
    }

    /// Number of points on the path.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Always false: a path has at least one point.
    pub fn is_empty(&self) -> bool {
        false
    }
}

/// A k-point list whose kind is part of its type.
#[derive(Debug, Clone, PartialEq)]
pub enum KList {
    /// Complete list of k points (uniform mesh or explicit full list).
    FullMesh(FullMesh),
    /// Star representatives with star weights.
    Representatives(Representatives),
    /// Band path, no density weights.
    Path(Path),
}

impl KList {
    /// Classifies an explicit SCF list.
    ///
    /// A list that forms a complete uniform mesh with equal weights
    /// `1 / len` (within [`WEIGHT_TOL`]) and a Gamma-centred or half-grid
    /// shift on every axis (shift `0` or `0.5` in grid steps, within
    /// [`KMESH_COORD_TOL`]) is accepted as a full mesh (with equal weights when
    /// `weights` is `None`). Any other list is ambiguous without symmetry and
    /// is rejected; use [`FullMesh::from_explicit`] for a full list without
    /// symmetrization or [`Representatives::new`] for a declared
    /// representative list.
    ///
    /// The shift restriction is not proved to cover symmetry groups without
    /// inversion or time reversal. Coordinates must be exact within
    /// [`KMESH_COORD_TOL`]; a mesh written with too few decimals (for example a
    /// `3x3x1` mesh rounded to 8 decimals) is rejected as ambiguous rather
    /// than snapped.
    ///
    /// # Errors
    ///
    /// Returns [`KMeshError::EmptyList`] for an empty list,
    /// [`KMeshError::WeightsLengthMismatch`] if `weights` has a different
    /// length, [`KMeshError::NonFiniteCoordinate`] or
    /// [`KMeshError::NonFiniteWeight`] for non-finite input,
    /// [`KMeshError::NonPositiveWeight`] for a weight that is not positive,
    /// [`KMeshError::DuplicatePoint`] if two points coincide modulo one,
    /// [`KMeshError::WeightsNotNormalized`] if the weights do not sum to one
    /// within [`WEIGHT_TOL`], and [`KMeshError::AmbiguousList`] if the list
    /// is not a complete uniform mesh with equal weights and an allowed shift.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_crystal::{KList, UniformMesh};
    ///
    /// let mesh = UniformMesh::new([2, 2, 1], [0.0, 0.0, 0.0]).unwrap();
    /// let points: Vec<[f64; 3]> = mesh.points().collect();
    /// let list = KList::classify_explicit(&points, None).unwrap();
    /// assert_eq!(list.len(), 4);
    /// ```
    pub fn classify_explicit(
        points: &[Vector3],
        weights: Option<&[f64]>,
    ) -> Result<Self, KMeshError> {
        if points.is_empty() {
            return Err(KMeshError::EmptyList);
        }
        let weights = match weights {
            Some(values) => {
                if values.len() != points.len() {
                    return Err(KMeshError::WeightsLengthMismatch {
                        points: points.len(),
                        weights: values.len(),
                    });
                }
                values.to_vec()
            }
            None => vec![1.0 / points.len() as f64; points.len()],
        };
        let weighted = points
            .iter()
            .zip(weights)
            .map(|(&frac, weight)| WeightedKPoint { frac, weight })
            .collect();
        let points = validate_weighted(weighted)?;
        let Some(uniform) = detect_uniform(&points) else {
            return Err(KMeshError::AmbiguousList);
        };
        if !uniform
            .shift()
            .iter()
            .all(|&shift| is_gamma_or_half_shift(shift))
        {
            return Err(KMeshError::AmbiguousList);
        }
        Ok(Self::FullMesh(FullMesh {
            points,
            uniform: Some(uniform),
        }))
    }

    /// Number of stored k points (representatives, not expanded points).
    pub fn len(&self) -> usize {
        match self {
            Self::FullMesh(list) => list.len(),
            Self::Representatives(list) => list.len(),
            Self::Path(list) => list.len(),
        }
    }

    /// Always false: every kind has at least one point.
    pub fn is_empty(&self) -> bool {
        false
    }
}

/// An integer rotation acting on fractional reciprocal coordinates.
///
/// The matrix acts on a column vector as `k'_i = sum_j matrix[i][j] k_j`,
/// followed by wrapping modulo one.
///
/// # Examples
///
/// ```
/// use tenro_crystal::ReciprocalRotation;
///
/// let inversion = ReciprocalRotation::new([[-1, 0, 0], [0, -1, 0], [0, 0, -1]]);
/// assert_eq!(inversion.apply([0.25, 0.5, 0.0]), [0.75, 0.5, 0.0]);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReciprocalRotation([[i32; 3]; 3]);

impl ReciprocalRotation {
    /// Identity rotation.
    pub const IDENTITY: Self = Self([[1, 0, 0], [0, 1, 0], [0, 0, 1]]);

    /// Creates a rotation from its integer matrix.
    pub fn new(matrix: [[i32; 3]; 3]) -> Self {
        Self(matrix)
    }

    /// Integer matrix of the rotation.
    pub fn matrix(&self) -> [[i32; 3]; 3] {
        self.0
    }

    /// Applies the rotation to fractional reciprocal coordinates.
    pub fn apply(&self, frac: Vector3) -> Vector3 {
        let mut out = [0.0; 3];
        for (row, value) in out.iter_mut().enumerate() {
            *value = self.0[row][0] as f64 * frac[0]
                + self.0[row][1] as f64 * frac[1]
                + self.0[row][2] as f64 * frac[2];
        }
        out.map(wrap_fractional)
    }
}

/// Errors from k-mesh and k-list construction.
#[derive(Debug, Clone, PartialEq)]
pub enum KMeshError {
    /// A mesh dimension is zero.
    ZeroDimension {
        /// Offending axis.
        axis: usize,
    },
    /// The number of mesh points overflows `usize`.
    TooManyPoints,
    /// A mesh shift component is not finite.
    NonFiniteShift {
        /// Offending axis.
        axis: usize,
    },
    /// A k-point coordinate is not finite.
    NonFiniteCoordinate,
    /// A weight is not finite.
    NonFiniteWeight,
    /// A weight is not positive.
    NonPositiveWeight {
        /// Index of the offending point.
        index: usize,
        /// Offending weight.
        weight: f64,
    },
    /// The number of weights differs from the number of points.
    WeightsLengthMismatch {
        /// Number of points.
        points: usize,
        /// Number of weights.
        weights: usize,
    },
    /// The weights do not sum to one.
    WeightsNotNormalized {
        /// Observed sum.
        sum: f64,
    },
    /// A k-point list is empty.
    EmptyList,
    /// Two points coincide modulo one reciprocal lattice vector.
    DuplicatePoint {
        /// Index of the first point.
        first: usize,
        /// Index of the second point.
        second: usize,
    },
    /// An explicit list is neither a complete uniform mesh nor declared.
    AmbiguousList,
    /// A reciprocal rotation is not unimodular.
    InvalidRotation {
        /// Index of the offending rotation.
        index: usize,
    },
}

impl fmt::Display for KMeshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension { axis } => {
                write!(f, "mesh dimension along axis {axis} must be at least one")
            }
            Self::TooManyPoints => write!(f, "mesh has too many points"),
            Self::NonFiniteShift { axis } => {
                write!(f, "mesh shift along axis {axis} is not finite")
            }
            Self::NonFiniteCoordinate => write!(f, "k-point coordinate is not finite"),
            Self::NonFiniteWeight => write!(f, "k-point weight is not finite"),
            Self::NonPositiveWeight { index, weight } => {
                write!(
                    f,
                    "k-point weight at index {index} must be positive, got {weight}"
                )
            }
            Self::WeightsLengthMismatch { points, weights } => {
                write!(f, "got {weights} weights for {points} k points")
            }
            Self::WeightsNotNormalized { sum } => {
                write!(f, "k-point weights must sum to one, got {sum}")
            }
            Self::EmptyList => write!(f, "k-point list is empty"),
            Self::DuplicatePoint { first, second } => {
                write!(
                    f,
                    "k points {first} and {second} coincide modulo a reciprocal lattice vector"
                )
            }
            Self::AmbiguousList => write!(
                f,
                "explicit k-point list is not a complete uniform mesh and its kind is ambiguous"
            ),
            Self::InvalidRotation { index } => write!(
                f,
                "reciprocal rotation at index {index} must have determinant +1 or -1"
            ),
        }
    }
}

impl std::error::Error for KMeshError {}

fn normalize_shift_component(value: f64) -> f64 {
    let wrapped = value.rem_euclid(1.0);
    if wrapped >= 1.0 { 0.0 } else { wrapped }
}

fn canonical_point(frac: Vector3) -> Result<Vector3, KMeshError> {
    if frac.iter().all(|component| component.is_finite()) {
        Ok(frac.map(wrap_fractional))
    } else {
        Err(KMeshError::NonFiniteCoordinate)
    }
}

fn same_point(a: Vector3, b: Vector3) -> bool {
    (0..3).all(|axis| circular_diff(a[axis], b[axis]) <= COORD_TOL)
}

fn circular_diff(a: f64, b: f64) -> f64 {
    let diff = (a - b).rem_euclid(1.0);
    diff.min(1.0 - diff)
}

fn ordered_sum(points: &[WeightedKPoint]) -> f64 {
    let mut sum = 0.0;
    for point in points {
        sum += point.weight;
    }
    sum
}

pub(crate) struct PointLookup<'a> {
    points: &'a [WeightedKPoint],
    buckets: HashMap<[i64; 3], Vec<usize>>,
    cells: i64,
}

impl<'a> PointLookup<'a> {
    pub(crate) fn new(points: &'a [WeightedKPoint]) -> Self {
        const CELL: f64 = 4.0 * COORD_TOL;
        let cells = (1.0 / CELL).ceil() as i64;
        let mut buckets: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        for (index, point) in points.iter().enumerate() {
            let key = [
                ((point.frac[0] / CELL).floor() as i64).rem_euclid(cells),
                ((point.frac[1] / CELL).floor() as i64).rem_euclid(cells),
                ((point.frac[2] / CELL).floor() as i64).rem_euclid(cells),
            ];
            buckets.entry(key).or_default().push(index);
        }
        Self {
            points,
            buckets,
            cells,
        }
    }

    pub(crate) fn find(&self, frac: Vector3) -> Option<usize> {
        self.find_with(frac, None)
    }

    fn find_with(&self, frac: Vector3, skip: Option<usize>) -> Option<usize> {
        const CELL: f64 = 4.0 * COORD_TOL;
        let key = [
            (frac[0] / CELL).floor() as i64,
            (frac[1] / CELL).floor() as i64,
            (frac[2] / CELL).floor() as i64,
        ];
        let mut earliest: Option<usize> = None;
        for dx in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dz in -1_i64..=1 {
                    let neighbor = [
                        (key[0] + dx).rem_euclid(self.cells),
                        (key[1] + dy).rem_euclid(self.cells),
                        (key[2] + dz).rem_euclid(self.cells),
                    ];
                    if let Some(bucket) = self.buckets.get(&neighbor) {
                        for &index in bucket {
                            if Some(index) != skip && same_point(self.points[index].frac, frac) {
                                earliest = Some(match earliest {
                                    Some(current) => current.min(index),
                                    None => index,
                                });
                            }
                        }
                    }
                }
            }
        }
        earliest
    }
}

fn find_duplicate(points: &[WeightedKPoint]) -> Option<(usize, usize)> {
    let lookup = PointLookup::new(points);
    for (index, point) in points.iter().enumerate() {
        if let Some(first) = lookup.find_with(point.frac, Some(index))
            && first < index
        {
            return Some((first, index));
        }
    }
    None
}

fn validate_weighted(points: Vec<WeightedKPoint>) -> Result<Vec<WeightedKPoint>, KMeshError> {
    if points.is_empty() {
        return Err(KMeshError::EmptyList);
    }
    let mut normalized = Vec::with_capacity(points.len());
    for (index, point) in points.into_iter().enumerate() {
        if !point.weight.is_finite() {
            return Err(KMeshError::NonFiniteWeight);
        }
        if point.weight <= 0.0 {
            return Err(KMeshError::NonPositiveWeight {
                index,
                weight: point.weight,
            });
        }
        let frac = canonical_point(point.frac)?;
        normalized.push(WeightedKPoint {
            frac,
            weight: point.weight,
        });
    }
    if let Some((first, second)) = find_duplicate(&normalized) {
        return Err(KMeshError::DuplicatePoint { first, second });
    }
    let sum = ordered_sum(&normalized);
    if (sum - 1.0).abs() > WEIGHT_TOL {
        return Err(KMeshError::WeightsNotNormalized { sum });
    }
    Ok(normalized)
}

fn is_gamma_or_half_shift(shift: f64) -> bool {
    circular_diff(shift, 0.0) <= COORD_TOL || circular_diff(shift, 0.5) <= COORD_TOL
}

fn determinant(matrix: [[i32; 3]; 3]) -> i64 {
    matrix[0][0] as i64
        * (matrix[1][1] as i64 * matrix[2][2] as i64 - matrix[1][2] as i64 * matrix[2][1] as i64)
        - matrix[0][1] as i64
            * (matrix[1][0] as i64 * matrix[2][2] as i64
                - matrix[1][2] as i64 * matrix[2][0] as i64)
        + matrix[0][2] as i64
            * (matrix[1][0] as i64 * matrix[2][1] as i64
                - matrix[1][1] as i64 * matrix[2][0] as i64)
}

fn detect_uniform(points: &[WeightedKPoint]) -> Option<UniformMesh> {
    let count = points.len();
    if count == 0 {
        return None;
    }
    let expected_weight = 1.0 / count as f64;
    if points
        .iter()
        .any(|point| (point.weight - expected_weight).abs() > WEIGHT_TOL)
    {
        return None;
    }

    let mut axes: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (axis, values) in axes.iter_mut().enumerate() {
        let mut coords: Vec<f64> = points
            .iter()
            .map(|point| {
                let value = point.frac[axis];
                if value <= COORD_TOL || value >= 1.0 - COORD_TOL {
                    0.0
                } else {
                    value
                }
            })
            .collect();
        coords.sort_by(f64::total_cmp);
        let mut unique: Vec<f64> = Vec::new();
        for value in coords {
            if unique
                .last()
                .is_none_or(|last| (value - last).abs() > COORD_TOL)
            {
                unique.push(value);
            }
        }
        if unique.len() > 1 && unique[0] + 1.0 - unique[unique.len() - 1] <= COORD_TOL {
            unique.pop();
        }
        *values = unique;
    }

    let dims = [axes[0].len(), axes[1].len(), axes[2].len()];
    if dims.contains(&0) {
        return None;
    }
    let product = dims[0].checked_mul(dims[1])?.checked_mul(dims[2])?;
    if product != count {
        return None;
    }

    let mut shifts = [0.0; 3];
    for (axis, values) in axes.iter().enumerate() {
        let m = dims[axis];
        let first = values[0];
        let step = 1.0 / m as f64;
        for pair in values.windows(2) {
            if ((pair[1] - pair[0]) - step).abs() > COORD_TOL {
                return None;
            }
        }
        if m > 1 {
            let wrap_gap = 1.0 - values[m - 1] + first;
            if (wrap_gap - step).abs() > COORD_TOL {
                return None;
            }
        }
        let shift = normalize_shift_component(m as f64 * first);
        let expected_first = wrap_fractional(shift / m as f64);
        if circular_diff(first, expected_first) > COORD_TOL {
            return None;
        }
        shifts[axis] = shift;
    }

    let mut seen = vec![false; product];
    for point in points {
        let mut indices = [0_usize; 3];
        for axis in 0..3 {
            let m = dims[axis];
            let shift = shifts[axis];
            let raw_index = (point.frac[axis] * m as f64 - shift).round() as i64;
            let index = raw_index.rem_euclid(m as i64) as usize;
            let expected = wrap_fractional((index as f64 + shift) / m as f64);
            if circular_diff(point.frac[axis], expected) > COORD_TOL {
                return None;
            }
            indices[axis] = index;
        }
        let linear = (indices[0] * dims[1] + indices[1]) * dims[2] + indices[2];
        if seen[linear] {
            return None;
        }
        seen[linear] = true;
    }
    UniformMesh::new(dims, shifts).ok()
}
