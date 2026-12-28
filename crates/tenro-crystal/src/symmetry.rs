//! Space-group symmetry operations, atom maps, magnetic subgroup, and k-mesh
//! reduction.
//!
//! Operations are found by moyo in the input cell basis and filtered to those
//! compatible with the FFT grid and preserving the magnetic moments. The
//! rotational part is returned both as an integer matrix in fractional
//! (direct) coordinates and as a matrix in Cartesian coordinates. Reciprocal
//! rotations act on fractional reciprocal coordinates as `R^{-T}`.
//!
//! Portions derived from SIRIUS `src/symmetry/crystal_symmetry.cpp` and
//! `src/symmetry/get_irreducible_reciprocal_mesh.hpp` at commit
//! 035af6f177f761aa2eb9fdb94b30921f9c0a6b2e.
//! Copyright (c), ETH Zurich. All rights reserved.
//! SPDX-License-Identifier: BSD-3-Clause

use std::collections::HashMap;
use std::f64::consts::PI;
use std::fmt;

use moyo::MoyoDataset;
use moyo::base::{Cell as MoyoCell, Lattice as MoyoLattice, Position as MoyoPosition};

use crate::{
    COORD_TOL, Cell, FullMesh, KList, KMeshError, Matrix3, ReciprocalRotation, Representatives,
    UniformMesh, Vector3, WEIGHT_TOL, wrap_fractional,
};

/// Tolerance on grid-step coordinates when checking compatibility with an FFT
/// grid or a shifted k mesh. It is the same exactness tolerance as
/// [`KMESH_COORD_TOL`](crate::KMESH_COORD_TOL): a translation or shift that
/// misses a grid point by more than this is not snapped onto it.
pub const GRID_COORD_TOL: f64 = COORD_TOL;

/// Options for building a [`Symmetry`] group from a [`Cell`].
#[derive(Debug, Clone, PartialEq)]
pub struct SymmetryOptions {
    /// Tolerance passed to moyo, in the length unit of the lattice vectors.
    pub symprec: f64,
    /// Real-space FFT grid dimensions. When present, only operations that map
    /// the grid points `n_i / N_i` onto themselves are kept.
    pub fft_grid: Option<[usize; 3]>,
    /// Collinear magnetic moments of the atoms, in the same order as the
    /// atoms of the cell. Operations mapping an atom to an atom with a
    /// different moment are dropped. Time reversal is dropped when any moment
    /// is nonzero.
    pub magnetic_moments: Option<Vec<f64>>,
    /// Tolerance for comparing magnetic moments.
    pub magnetic_tolerance: f64,
}

impl SymmetryOptions {
    /// Options with the given `symprec`, no FFT-grid filter, no magnetic
    /// moments, and a magnetic tolerance of `1.0e-8`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_crystal::SymmetryOptions;
    ///
    /// let options = SymmetryOptions::new(1.0e-5);
    /// assert_eq!(options.symprec, 1.0e-5);
    /// assert!(options.fft_grid.is_none());
    /// ```
    pub fn new(symprec: f64) -> Self {
        Self {
            symprec,
            fft_grid: None,
            magnetic_moments: None,
            magnetic_tolerance: 1.0e-8,
        }
    }
}

/// One space-group operation in the input cell basis.
///
/// The direct rotation `rotation` and fractional translation `translation`
/// map fractional positions as `x' = rotation * x + translation` (column
/// vectors). `atom_map[i]` is the atom to which atom `i` is mapped and
/// `atom_shifts[i]` is the integer cell shift `T` such that
/// `R x_i + t = x_{atom_map[i]} + T`.
#[derive(Debug, Clone, PartialEq)]
pub struct SymmetryOperation {
    rotation: [[i32; 3]; 3],
    translation: Vector3,
    reciprocal_rotation: [[i32; 3]; 3],
    cartesian_rotation: Matrix3,
    determinant: i32,
    atom_map: Vec<usize>,
    atom_shifts: Vec<[i32; 3]>,
    inverse_atom_map: Vec<usize>,
    inverse_atom_shifts: Vec<[i32; 3]>,
}

impl SymmetryOperation {
    /// Direct rotation matrix in fractional coordinates.
    pub fn rotation(&self) -> [[i32; 3]; 3] {
        self.rotation
    }

    /// Fractional translation vector, modulo a lattice vector.
    pub fn translation(&self) -> Vector3 {
        self.translation
    }

    /// Reciprocal rotation `R^{-T}` acting on fractional reciprocal
    /// coordinates.
    pub fn reciprocal_rotation(&self) -> ReciprocalRotation {
        ReciprocalRotation::new(self.reciprocal_rotation)
    }

    /// Reciprocal rotation matrix `R^{-T}`.
    pub fn reciprocal_rotation_matrix(&self) -> [[i32; 3]; 3] {
        self.reciprocal_rotation
    }

    /// Rotation matrix in Cartesian coordinates, including improper
    /// rotations.
    pub fn cartesian_rotation(&self) -> Matrix3 {
        self.cartesian_rotation
    }

    /// Proper part `det(R) R` of the Cartesian rotation, with determinant
    /// `+1`.
    pub fn proper_cartesian_rotation(&self) -> Matrix3 {
        let sign = self.determinant as f64;
        self.cartesian_rotation
            .map(|row| row.map(|value| value * sign))
    }

    /// Determinant of the rotation: `+1` (proper) or `-1` (improper).
    pub fn determinant(&self) -> i32 {
        self.determinant
    }

    /// Whether the rotation is proper.
    pub fn is_proper(&self) -> bool {
        self.determinant == 1
    }

    /// Map from atom index to its image atom index.
    pub fn atom_map(&self) -> &[usize] {
        &self.atom_map
    }

    /// Integer cell shift for each atom under the forward operation.
    pub fn atom_shifts(&self) -> &[[i32; 3]] {
        &self.atom_shifts
    }

    /// Map from atom index to its preimage under the inverse operation.
    pub fn inverse_atom_map(&self) -> &[usize] {
        &self.inverse_atom_map
    }

    /// Integer cell shifts for the inverse operation.
    pub fn inverse_atom_shifts(&self) -> &[[i32; 3]] {
        &self.inverse_atom_shifts
    }
}

/// A filtered space-group symmetry group.
#[derive(Debug, Clone, PartialEq)]
pub struct Symmetry {
    operations: Vec<SymmetryOperation>,
    time_reversal: bool,
    reciprocal_rotations: Vec<ReciprocalRotation>,
}

impl Symmetry {
    /// Builds the space-group operations of `cell` with moyo and applies the
    /// filters in `options`.
    ///
    /// Operations are kept only if they preserve the magnetic moments (when
    /// given) and map the FFT grid onto itself (when `fft_grid` is given).
    /// Moments are collinear scalars; an operation is dropped if it maps an
    /// atom to an atom with a different moment. Time reversal is available
    /// only when all moments are zero (or no moments are given).
    ///
    /// # Errors
    ///
    /// Returns [`SymmetryError::EmptyCell`] for a cell without atoms,
    /// [`SymmetryError::NonFiniteSymprec`] or
    /// [`SymmetryError::NonPositiveSymprec`] for an invalid `symprec`,
    /// [`SymmetryError::ZeroFftGridDimension`] for a zero grid dimension,
    /// [`SymmetryError::NonFiniteMagneticTolerance`] or
    /// [`SymmetryError::NegativeMagneticTolerance`] for an invalid magnetic
    /// tolerance, [`SymmetryError::MagneticMomentsLengthMismatch`] or
    /// [`SymmetryError::NonFiniteMoment`] for invalid moments,
    /// [`SymmetryError::SpeciesOutOfRange`] if a species index does not fit
    /// in `i32`, [`SymmetryError::Moyo`] if moyo fails,
    /// [`SymmetryError::InvalidRotationDeterminant`] if moyo returns a
    /// non-unimodular rotation, and [`SymmetryError::AtomMappingFailed`] if
    /// an operation does not map the atoms onto themselves within `symprec`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_crystal::{Atom, Cell, Symmetry, SymmetryOptions};
    ///
    /// let cell = Cell::new(
    ///     [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ///     vec![Atom::new([0.0, 0.0, 0.0], 0).unwrap()],
    /// )
    /// .unwrap();
    /// let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1.0e-5)).unwrap();
    /// assert_eq!(symmetry.len(), 48);
    /// ```
    pub fn new(cell: &Cell, options: &SymmetryOptions) -> Result<Self, SymmetryError> {
        if !options.symprec.is_finite() {
            return Err(SymmetryError::NonFiniteSymprec {
                symprec: options.symprec,
            });
        }
        if options.symprec <= 0.0 {
            return Err(SymmetryError::NonPositiveSymprec {
                symprec: options.symprec,
            });
        }
        if let Some(grid) = options.fft_grid {
            for (axis, &dim) in grid.iter().enumerate() {
                if dim == 0 {
                    return Err(SymmetryError::ZeroFftGridDimension { axis });
                }
            }
        }
        if !options.magnetic_tolerance.is_finite() {
            return Err(SymmetryError::NonFiniteMagneticTolerance {
                tolerance: options.magnetic_tolerance,
            });
        }
        if options.magnetic_tolerance < 0.0 {
            return Err(SymmetryError::NegativeMagneticTolerance {
                tolerance: options.magnetic_tolerance,
            });
        }
        if let Some(moments) = &options.magnetic_moments {
            if moments.len() != cell.atoms().len() {
                return Err(SymmetryError::MagneticMomentsLengthMismatch {
                    atoms: cell.atoms().len(),
                    moments: moments.len(),
                });
            }
            for (index, &moment) in moments.iter().enumerate() {
                if !moment.is_finite() {
                    return Err(SymmetryError::NonFiniteMoment { index });
                }
            }
        }
        if cell.atoms().is_empty() {
            return Err(SymmetryError::EmptyCell);
        }

        let moyo_cell = build_moyo_cell(cell)?;
        let dataset = MoyoDataset::with_default(&moyo_cell, options.symprec)?;
        let mut operations = Vec::with_capacity(dataset.operations.len());
        for (operation_index, operation) in dataset.operations.iter().enumerate() {
            let rotation = operation.rotation_as_array();
            let determinant = determinant_i64(rotation);
            if determinant != 1 && determinant != -1 {
                return Err(SymmetryError::InvalidRotationDeterminant {
                    operation: operation_index,
                    determinant,
                });
            }
            let inverse =
                inverse_integer(rotation).ok_or(SymmetryError::InvalidRotationDeterminant {
                    operation: operation_index,
                    determinant,
                })?;
            let reciprocal_rotation = transpose_integer(inverse);
            let translation = operation.translation_as_array();
            let cartesian_rotation = cartesian_rotation(cell, rotation);
            let (atom_map, atom_shifts) = find_atom_map(
                cell,
                rotation,
                translation,
                options.symprec,
                operation_index,
            )?;
            let atom_count = cell.atoms().len();
            let mut inverse_atom_map = vec![0_usize; atom_count];
            let mut inverse_atom_shifts = vec![[0_i32; 3]; atom_count];
            for (atom, &image) in atom_map.iter().enumerate() {
                inverse_atom_map[image] = atom;
                let rotated_shift = mat_vec_integer(inverse, atom_shifts[atom]);
                inverse_atom_shifts[image] =
                    [-rotated_shift[0], -rotated_shift[1], -rotated_shift[2]];
            }
            let symmetry_operation = SymmetryOperation {
                rotation,
                translation,
                reciprocal_rotation,
                cartesian_rotation,
                determinant: determinant as i32,
                atom_map,
                atom_shifts,
                inverse_atom_map,
                inverse_atom_shifts,
            };
            if let Some(grid) = options.fft_grid
                && !operation_compatible_with_fft_grid(&symmetry_operation, grid)
            {
                continue;
            }
            operations.push(symmetry_operation);
        }

        let mut time_reversal = true;
        if let Some(moments) = &options.magnetic_moments {
            operations.retain(|operation| {
                operation.atom_map.iter().enumerate().all(|(atom, &image)| {
                    (moments[atom] - moments[image]).abs() <= options.magnetic_tolerance
                })
            });
            time_reversal = moments
                .iter()
                .all(|moment| moment.abs() <= options.magnetic_tolerance);
        }

        let closure_tolerance = translation_tolerance(cell, options.symprec);
        if let Some((left, right)) = first_nonclosed_pair(&operations, closure_tolerance) {
            return Err(SymmetryError::NotClosed { left, right });
        }
        let reciprocal_rotations = completed_reciprocal_rotations(&operations, time_reversal);

        Ok(Self {
            operations,
            time_reversal,
            reciprocal_rotations,
        })
    }

    /// Number of symmetry operations in the group.
    pub fn len(&self) -> usize {
        self.operations.len()
    }

    /// Always false: a group contains at least the identity operation.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Operations of the group.
    pub fn operations(&self) -> &[SymmetryOperation] {
        &self.operations
    }

    /// Whether time reversal is a symmetry of the magnetic configuration.
    pub fn time_reversal(&self) -> bool {
        self.time_reversal
    }

    /// Returns the subgroup of operations whose reciprocal rotation maps the
    /// shifted uniform k mesh onto itself, with time reversal retained only
    /// if it also maps the mesh onto itself.
    ///
    /// When time reversal is a symmetry, the completed candidates `Q` and
    /// `-Q` are tested individually against the mesh; an operation whose
    /// combined time-reversed rotation maps the mesh is kept even if `Q`
    /// alone and pure time reversal alone do not.
    pub fn filter_for_uniform_mesh(&self, mesh: &UniformMesh) -> Self {
        let reciprocal_rotations: Vec<ReciprocalRotation> = self
            .reciprocal_rotations
            .iter()
            .copied()
            .filter(|rotation| reciprocal_rotation_maps_uniform_mesh(rotation.matrix(), mesh))
            .collect();
        let operations = self
            .operations
            .iter()
            .filter(|operation| {
                let rotation = operation.reciprocal_rotation();
                let negated = ReciprocalRotation::new(negate_matrix(rotation.matrix()));
                reciprocal_rotations.contains(&rotation)
                    || (self.time_reversal && reciprocal_rotations.contains(&negated))
            })
            .cloned()
            .collect();
        let time_reversal = self.time_reversal
            && reciprocal_rotations.contains(&ReciprocalRotation::new(INVERSION));
        Self {
            operations,
            time_reversal,
            reciprocal_rotations,
        }
    }

    /// Returns the subgroup of operations whose reciprocal rotation maps the
    /// weighted full k mesh onto itself with its weights. Combined
    /// time-reversed candidates are tested individually, as in
    /// [`Symmetry::filter_for_uniform_mesh`].
    pub fn filter_for_full_mesh(&self, full: &FullMesh) -> Self {
        let lookup = PointLookup::new(full.points());
        let reciprocal_rotations: Vec<ReciprocalRotation> = self
            .reciprocal_rotations
            .iter()
            .copied()
            .filter(|rotation| {
                rotation_preserves_weighted_mesh(rotation.matrix(), full.points(), &lookup).is_ok()
            })
            .collect();
        let operations = self
            .operations
            .iter()
            .filter(|operation| {
                let rotation = operation.reciprocal_rotation();
                let negated = ReciprocalRotation::new(negate_matrix(rotation.matrix()));
                reciprocal_rotations.contains(&rotation)
                    || (self.time_reversal && reciprocal_rotations.contains(&negated))
            })
            .cloned()
            .collect();
        let time_reversal = self.time_reversal
            && reciprocal_rotations.contains(&ReciprocalRotation::new(INVERSION));
        Self {
            operations,
            time_reversal,
            reciprocal_rotations,
        }
    }

    /// Reduces a shifted uniform k mesh by the operations of the group and
    /// by time reversal (when allowed), returning star representatives whose
    /// weights sum to one.
    ///
    /// Only operations that map the shifted mesh onto itself are used; their
    /// reciprocal rotations are deduplicated. Representatives are emitted in
    /// lexicographic mesh order and each weight is the star size divided by
    /// the number of mesh points.
    ///
    /// # Errors
    ///
    /// Returns [`SymmetryError::KPointMappingFailed`] if an accepted rotation
    /// cannot be mapped back to a mesh point within [`GRID_COORD_TOL`], and
    /// [`SymmetryError::KMesh`] if the resulting weights do not normalize.
    pub fn reduce_uniform_mesh(
        &self,
        mesh: &UniformMesh,
    ) -> Result<Representatives, SymmetryError> {
        let filtered = self.filter_for_uniform_mesh(mesh);
        let rotations = filtered.reciprocal_rotations;

        let points: Vec<Vector3> = mesh.points().collect();
        let count = points.len();
        let mut visited = vec![false; count];
        let mut representatives = Vec::new();
        for start in 0..count {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            let mut stack = vec![start];
            let mut orbit_size = 0_usize;
            while let Some(current) = stack.pop() {
                orbit_size += 1;
                let frac = points[current];
                for rotation in &rotations {
                    let image = rotation.apply(frac);
                    let Some(index) = uniform_mesh_index(mesh, image) else {
                        return Err(SymmetryError::KPointMappingFailed { point: current });
                    };
                    if !visited[index] {
                        visited[index] = true;
                        stack.push(index);
                    }
                }
            }
            representatives.push((points[start], orbit_size as f64 / count as f64));
        }
        let mut reduced = Representatives::new(representatives).map_err(SymmetryError::from)?;
        reduced.set_source_mesh(mesh.clone());
        Ok(reduced)
    }

    /// Expands star representatives under the group (and time reversal when
    /// allowed), then checks that the expanded weighted full mesh is mapped
    /// onto itself with its weights.
    ///
    /// # Errors
    ///
    /// Returns [`SymmetryError::KMesh`] if the representatives overlap or are
    /// malformed, [`SymmetryError::KListNotSymmetric`] if an image of an
    /// expanded point is missing from the mesh, and
    /// [`SymmetryError::KListWeightNotPreserved`] if an image has a different
    /// weight.
    pub fn expand_representatives(
        &self,
        representatives: &Representatives,
    ) -> Result<FullMesh, SymmetryError> {
        let rotations = match representatives.source_mesh() {
            Some(mesh) => self.filter_for_uniform_mesh(mesh).reciprocal_rotations,
            None => self.reciprocal_rotations(),
        };
        let expanded = representatives.expand(&rotations)?;
        let lookup = PointLookup::new(expanded.points());
        for rotation in &rotations {
            rotation_preserves_weighted_mesh(rotation.matrix(), expanded.points(), &lookup)?;
        }
        Ok(expanded)
    }

    /// Reduces a typed k-point list according to its kind.
    ///
    /// A uniform full mesh is reduced to star representatives. A
    /// representative list is expanded first, its symmetry is checked, and a
    /// uniform expansion is reduced again. An explicit full list without a
    /// uniform-mesh descriptor is returned unchanged (it was declared without
    /// symmetrization), and a path is returned unchanged because it carries no
    /// density weights.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Symmetry::reduce_uniform_mesh`] or
    /// [`Symmetry::expand_representatives`].
    pub fn reduce_k_list(&self, list: &KList) -> Result<KList, SymmetryError> {
        match list {
            KList::FullMesh(full) => match full.uniform_mesh() {
                Some(mesh) => Ok(KList::Representatives(self.reduce_uniform_mesh(mesh)?)),
                None => Ok(KList::FullMesh(full.clone())),
            },
            KList::Representatives(representatives) => {
                let expanded = self.expand_representatives(representatives)?;
                match expanded.uniform_mesh() {
                    Some(mesh) => Ok(KList::Representatives(self.reduce_uniform_mesh(mesh)?)),
                    None => Ok(KList::Representatives(representatives.clone())),
                }
            }
            KList::Path(path) => Ok(KList::Path(path.clone())),
        }
    }

    /// All distinct reciprocal rotations of the group. When time reversal is
    /// a symmetry, this is the completed set `{Q} U {-Q}`.
    pub fn reciprocal_rotations(&self) -> Vec<ReciprocalRotation> {
        self.reciprocal_rotations.clone()
    }
}

/// Errors from building or using a symmetry group.
#[derive(Debug, Clone, PartialEq)]
pub enum SymmetryError {
    /// moyo failed to find or identify the symmetry.
    Moyo(moyo::Error),
    /// `symprec` is not finite.
    NonFiniteSymprec {
        /// Requested tolerance.
        symprec: f64,
    },
    /// `symprec` is not positive.
    NonPositiveSymprec {
        /// Requested tolerance.
        symprec: f64,
    },
    /// An FFT grid dimension is zero.
    ZeroFftGridDimension {
        /// Offending axis.
        axis: usize,
    },
    /// The magnetic-moment tolerance is not finite.
    NonFiniteMagneticTolerance {
        /// Requested tolerance.
        tolerance: f64,
    },
    /// The magnetic-moment tolerance is negative.
    NegativeMagneticTolerance {
        /// Requested tolerance.
        tolerance: f64,
    },
    /// The number of magnetic moments differs from the number of atoms.
    MagneticMomentsLengthMismatch {
        /// Number of atoms.
        atoms: usize,
        /// Number of moments.
        moments: usize,
    },
    /// A magnetic moment is not finite.
    NonFiniteMoment {
        /// Index of the offending moment.
        index: usize,
    },
    /// The cell has no atoms.
    EmptyCell,
    /// A species index does not fit in the `i32` label used by moyo.
    SpeciesOutOfRange {
        /// Index of the atom.
        atom: usize,
        /// Offending species index.
        species: usize,
    },
    /// moyo returned a rotation whose determinant is not `+1` or `-1`.
    InvalidRotationDeterminant {
        /// Index of the operation.
        operation: usize,
        /// Determinant of the rotation.
        determinant: i64,
    },
    /// An operation could not be mapped to a permutation of the atoms.
    AtomMappingFailed {
        /// Index of the operation.
        operation: usize,
        /// Index of the atom whose image was not found.
        atom: usize,
    },
    /// The selected operations are not closed under composition.
    NotClosed {
        /// Index of the left factor.
        left: usize,
        /// Index of the right factor.
        right: usize,
    },
    /// A reciprocal rotation could not be mapped back to the k mesh.
    KPointMappingFailed {
        /// Index of the mesh point whose image was not found.
        point: usize,
    },
    /// A k-mesh operation or expansion failed.
    KMesh(KMeshError),
    /// An expanded representative list is not invariant under the group.
    KListNotSymmetric {
        /// Index of the point whose image is missing.
        point: usize,
    },
    /// An expanded representative list changes weights under the group.
    KListWeightNotPreserved {
        /// Index of the point whose image has another weight.
        point: usize,
    },
}

impl fmt::Display for SymmetryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Moyo(error) => write!(f, "moyo symmetry search failed: {error}"),
            Self::NonFiniteSymprec { symprec } => {
                write!(f, "symprec must be finite, got {symprec}")
            }
            Self::NonPositiveSymprec { symprec } => {
                write!(f, "symprec must be positive, got {symprec}")
            }
            Self::ZeroFftGridDimension { axis } => {
                write!(
                    f,
                    "FFT grid dimension along axis {axis} must be at least one"
                )
            }
            Self::NonFiniteMagneticTolerance { tolerance } => {
                write!(f, "magnetic tolerance must be finite, got {tolerance}")
            }
            Self::NegativeMagneticTolerance { tolerance } => {
                write!(
                    f,
                    "magnetic tolerance must be non-negative, got {tolerance}"
                )
            }
            Self::MagneticMomentsLengthMismatch { atoms, moments } => {
                write!(f, "got {moments} magnetic moments for {atoms} atoms")
            }
            Self::NonFiniteMoment { index } => {
                write!(f, "magnetic moment at index {index} is not finite")
            }
            Self::EmptyCell => write!(f, "cannot determine the symmetry of an empty cell"),
            Self::SpeciesOutOfRange { atom, species } => {
                write!(
                    f,
                    "species {species} of atom {atom} does not fit in an i32 label"
                )
            }
            Self::InvalidRotationDeterminant {
                operation,
                determinant,
            } => write!(
                f,
                "rotation of symmetry operation {operation} has determinant {determinant}, expected +1 or -1"
            ),
            Self::AtomMappingFailed { operation, atom } => write!(
                f,
                "symmetry operation {operation} does not map atom {atom} to an atom of the same species"
            ),
            Self::NotClosed { left, right } => write!(
                f,
                "composition of symmetry operations {left} and {right} is not in the selected group"
            ),
            Self::KPointMappingFailed { point } => {
                write!(
                    f,
                    "symmetry operation does not map k point {point} onto the mesh"
                )
            }
            Self::KMesh(error) => write!(f, "k mesh error: {error}"),
            Self::KListNotSymmetric { point } => {
                write!(f, "k point {point} has an image outside the k list")
            }
            Self::KListWeightNotPreserved { point } => {
                write!(f, "k point {point} has an image with a different weight")
            }
        }
    }
}

impl std::error::Error for SymmetryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Moyo(error) => Some(error),
            Self::KMesh(error) => Some(error),
            _ => None,
        }
    }
}

impl From<moyo::Error> for SymmetryError {
    fn from(error: moyo::Error) -> Self {
        Self::Moyo(error)
    }
}

impl From<KMeshError> for SymmetryError {
    fn from(error: KMeshError) -> Self {
        Self::KMesh(error)
    }
}

const INVERSION: [[i32; 3]; 3] = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]];

fn negate_matrix(matrix: [[i32; 3]; 3]) -> [[i32; 3]; 3] {
    matrix.map(|row| row.map(|value| -value))
}

fn completed_reciprocal_rotations(
    operations: &[SymmetryOperation],
    time_reversal: bool,
) -> Vec<ReciprocalRotation> {
    let mut rotations: Vec<ReciprocalRotation> = Vec::new();
    for operation in operations {
        let rotation = operation.reciprocal_rotation();
        if !rotations.contains(&rotation) {
            rotations.push(rotation);
        }
    }
    if time_reversal {
        let base = rotations.clone();
        for rotation in base {
            let negated = ReciprocalRotation::new(negate_matrix(rotation.matrix()));
            if !rotations.contains(&negated) {
                rotations.push(negated);
            }
        }
    }
    rotations
}

fn translation_tolerance(cell: &Cell, symprec: f64) -> f64 {
    let max_reciprocal = cell
        .reciprocal()
        .iter()
        .map(|row| (row[0] * row[0] + row[1] * row[1] + row[2] * row[2]).sqrt())
        .fold(0.0_f64, f64::max);
    (symprec * max_reciprocal / (2.0 * PI)).max(GRID_COORD_TOL)
}

fn first_nonclosed_pair(
    operations: &[SymmetryOperation],
    translation_tolerance: f64,
) -> Option<(usize, usize)> {
    let identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    let has_identity = operations.iter().any(|operation| {
        operation.rotation == identity
            && (0..3).all(|axis| {
                circular_diff(operation.translation[axis], 0.0) <= translation_tolerance
            })
    });
    if !has_identity {
        return Some((0, 0));
    }
    for (left_index, left) in operations.iter().enumerate() {
        for (right_index, right) in operations.iter().enumerate() {
            let rotation = mat_mul_integer(left.rotation, right.rotation);
            let rotated = apply_integer_to_fractional(left.rotation, right.translation);
            let translation = [
                wrap_fractional(rotated[0] + left.translation[0]),
                wrap_fractional(rotated[1] + left.translation[1]),
                wrap_fractional(rotated[2] + left.translation[2]),
            ];
            let found = operations.iter().any(|candidate| {
                candidate.rotation == rotation
                    && (0..3).all(|axis| {
                        circular_diff(candidate.translation[axis], translation[axis])
                            <= translation_tolerance
                    })
            });
            if !found {
                return Some((left_index, right_index));
            }
        }
    }
    None
}

fn mat_mul_integer(a: [[i32; 3]; 3], b: [[i32; 3]; 3]) -> [[i32; 3]; 3] {
    let mut out = [[0_i32; 3]; 3];
    for (row, out_row) in out.iter_mut().enumerate() {
        for (col, value) in out_row.iter_mut().enumerate() {
            let mut sum = 0_i64;
            for k in 0..3 {
                sum += i64::from(a[row][k]) * i64::from(b[k][col]);
            }
            *value = sum as i32;
        }
    }
    out
}

fn build_moyo_cell(cell: &Cell) -> Result<MoyoCell, SymmetryError> {
    let lattice = MoyoLattice::from_basis(*cell.lattice());
    let mut positions = Vec::with_capacity(cell.atoms().len());
    let mut numbers = Vec::with_capacity(cell.atoms().len());
    for (atom_index, atom) in cell.atoms().iter().enumerate() {
        positions.push(MoyoPosition::from(atom.position));
        let species =
            i32::try_from(atom.species).map_err(|_| SymmetryError::SpeciesOutOfRange {
                atom: atom_index,
                species: atom.species,
            })?;
        numbers.push(species);
    }
    Ok(MoyoCell::new(lattice, positions, numbers))
}

fn determinant_i64(matrix: [[i32; 3]; 3]) -> i64 {
    let m = matrix.map(|row| row.map(i64::from));
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn inverse_integer(matrix: [[i32; 3]; 3]) -> Option<[[i32; 3]; 3]> {
    let det = determinant_i64(matrix);
    if det != 1 && det != -1 {
        return None;
    }
    let mut inverse = [[0_i32; 3]; 3];
    for (row, inverse_row) in inverse.iter_mut().enumerate() {
        for (col, value) in inverse_row.iter_mut().enumerate() {
            let cofactor = cofactor_i64(matrix, col, row);
            let entry = cofactor / det;
            *value = i32::try_from(entry).ok()?;
        }
    }
    Some(inverse)
}

fn cofactor_i64(matrix: [[i32; 3]; 3], row: usize, col: usize) -> i64 {
    let rows: Vec<usize> = (0..3).filter(|&index| index != row).collect();
    let cols: Vec<usize> = (0..3).filter(|&index| index != col).collect();
    let a = i64::from(matrix[rows[0]][cols[0]]);
    let b = i64::from(matrix[rows[0]][cols[1]]);
    let c = i64::from(matrix[rows[1]][cols[0]]);
    let d = i64::from(matrix[rows[1]][cols[1]]);
    let minor = a * d - b * c;
    if (row + col).is_multiple_of(2) {
        minor
    } else {
        -minor
    }
}

fn transpose_integer(matrix: [[i32; 3]; 3]) -> [[i32; 3]; 3] {
    [
        [matrix[0][0], matrix[1][0], matrix[2][0]],
        [matrix[0][1], matrix[1][1], matrix[2][1]],
        [matrix[0][2], matrix[1][2], matrix[2][2]],
    ]
}

fn mat_vec_integer(matrix: [[i32; 3]; 3], vector: [i32; 3]) -> [i32; 3] {
    let mut out = [0_i32; 3];
    for (row, value) in out.iter_mut().enumerate() {
        let mut sum = 0_i64;
        for col in 0..3 {
            sum += i64::from(matrix[row][col]) * i64::from(vector[col]);
        }
        *value = sum as i32;
    }
    out
}

fn apply_integer_to_fractional(matrix: [[i32; 3]; 3], frac: Vector3) -> Vector3 {
    let mut out = [0.0; 3];
    for (row, value) in out.iter_mut().enumerate() {
        let mut sum = 0.0;
        for col in 0..3 {
            sum += f64::from(matrix[row][col]) * frac[col];
        }
        *value = sum;
    }
    out
}

// Fixed-size 3x3 matrix bookkeeping for lattice and Cartesian rotations.
// This hand-written 27-multiply-add contraction is an explicit exception to
// the tenferro linear-algebra rule: routing these tiny matrices through tensor
// machinery would add overhead to a non-kernel coordinate conversion.
fn mat_mul(a: Matrix3, b: Matrix3) -> Matrix3 {
    let mut out = [[0.0; 3]; 3];
    for (row, out_row) in out.iter_mut().enumerate() {
        for (col, value) in out_row.iter_mut().enumerate() {
            let mut sum = 0.0;
            for k in 0..3 {
                sum += a[row][k] * b[k][col];
            }
            *value = sum;
        }
    }
    out
}

fn transpose_matrix(matrix: Matrix3) -> Matrix3 {
    [
        [matrix[0][0], matrix[1][0], matrix[2][0]],
        [matrix[0][1], matrix[1][1], matrix[2][1]],
        [matrix[0][2], matrix[1][2], matrix[2][2]],
    ]
}

fn cartesian_rotation(cell: &Cell, rotation: [[i32; 3]; 3]) -> Matrix3 {
    let lattice_columns = transpose_matrix(*cell.lattice());
    let rotation_f64 = rotation.map(|row| row.map(f64::from));
    let inverse_lattice_columns = cell
        .reciprocal()
        .map(|row| row.map(|value| value / (2.0 * PI)));
    mat_mul(
        mat_mul(lattice_columns, rotation_f64),
        inverse_lattice_columns,
    )
}

fn find_atom_map(
    cell: &Cell,
    rotation: [[i32; 3]; 3],
    translation: Vector3,
    symprec: f64,
    operation: usize,
) -> Result<(Vec<usize>, Vec<[i32; 3]>), SymmetryError> {
    let atoms = cell.atoms();
    let mut atom_map = Vec::with_capacity(atoms.len());
    let mut atom_shifts = Vec::with_capacity(atoms.len());
    let mut used = vec![false; atoms.len()];
    for (atom_index, atom) in atoms.iter().enumerate() {
        let rotated = apply_integer_to_fractional(rotation, atom.position);
        let transformed = [
            rotated[0] + translation[0],
            rotated[1] + translation[1],
            rotated[2] + translation[2],
        ];
        let mut best: Option<(usize, [i32; 3], f64)> = None;
        for (other_index, other) in atoms.iter().enumerate() {
            if used[other_index] || other.species != atom.species {
                continue;
            }
            let diff = [
                transformed[0] - other.position[0],
                transformed[1] - other.position[1],
                transformed[2] - other.position[2],
            ];
            let shift = [
                diff[0].round() as i32,
                diff[1].round() as i32,
                diff[2].round() as i32,
            ];
            let residual = [
                diff[0] - f64::from(shift[0]),
                diff[1] - f64::from(shift[1]),
                diff[2] - f64::from(shift[2]),
            ];
            let cartesian = cell.fractional_to_cartesian(residual);
            let distance = (cartesian[0] * cartesian[0]
                + cartesian[1] * cartesian[1]
                + cartesian[2] * cartesian[2])
                .sqrt();
            if distance <= symprec && best.is_none_or(|(_, _, current)| distance < current) {
                best = Some((other_index, shift, distance));
            }
        }
        let Some((image, shift, _)) = best else {
            return Err(SymmetryError::AtomMappingFailed {
                operation,
                atom: atom_index,
            });
        };
        used[image] = true;
        atom_map.push(image);
        atom_shifts.push(shift);
    }
    Ok((atom_map, atom_shifts))
}

fn operation_compatible_with_fft_grid(operation: &SymmetryOperation, grid: [usize; 3]) -> bool {
    for (row, rotation_row) in operation.rotation.iter().enumerate() {
        for (col, &entry) in rotation_row.iter().enumerate() {
            let coefficient = i64::from(entry) * grid[row] as i64;
            if coefficient % grid[col] as i64 != 0 {
                return false;
            }
        }
    }
    for (axis, &component) in operation.translation.iter().enumerate() {
        let grid_steps = component * grid[axis] as f64;
        if (grid_steps - grid_steps.round()).abs() > GRID_COORD_TOL {
            return false;
        }
    }
    true
}

fn reciprocal_rotation_maps_uniform_mesh(rotation: [[i32; 3]; 3], mesh: &UniformMesh) -> bool {
    let dims = mesh.dims();
    let shift = mesh.shift();
    for (row, rotation_row) in rotation.iter().enumerate() {
        for (col, &entry) in rotation_row.iter().enumerate() {
            let coefficient = i64::from(entry) * dims[row] as i64;
            if coefficient % dims[col] as i64 != 0 {
                return false;
            }
        }
    }
    for (row, rotation_row) in rotation.iter().enumerate() {
        let mut value = -shift[row];
        for (col, &entry) in rotation_row.iter().enumerate() {
            value += f64::from(entry) * shift[col] * (dims[row] as f64) / (dims[col] as f64);
        }
        let tolerance = GRID_COORD_TOL * dims[row] as f64;
        if (value - value.round()).abs() > tolerance {
            return false;
        }
    }
    true
}

fn uniform_mesh_index(mesh: &UniformMesh, frac: Vector3) -> Option<usize> {
    let dims = mesh.dims();
    let shift = mesh.shift();
    let mut indices = [0_usize; 3];
    for axis in 0..3 {
        let dim = dims[axis];
        let raw = frac[axis] * dim as f64 - shift[axis];
        let index = (raw.round() as i64).rem_euclid(dim as i64) as usize;
        let expected = wrap_fractional((index as f64 + shift[axis]) / dim as f64);
        if circular_diff(frac[axis], expected) > GRID_COORD_TOL {
            return None;
        }
        indices[axis] = index;
    }
    Some((indices[0] * dims[1] + indices[1]) * dims[2] + indices[2])
}

fn circular_diff(a: f64, b: f64) -> f64 {
    let diff = (a - b).abs();
    diff.min(1.0 - diff)
}

fn same_point(a: Vector3, b: Vector3) -> bool {
    (0..3).all(|axis| circular_diff(a[axis], b[axis]) <= GRID_COORD_TOL)
}

struct PointLookup<'a> {
    points: &'a [crate::WeightedKPoint],
    buckets: HashMap<[i64; 3], Vec<usize>>,
    cells: i64,
}

impl<'a> PointLookup<'a> {
    fn new(points: &'a [crate::WeightedKPoint]) -> Self {
        const CELL: f64 = 4.0 * GRID_COORD_TOL;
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

    fn find(&self, frac: Vector3) -> Option<usize> {
        const CELL: f64 = 4.0 * GRID_COORD_TOL;
        let key = [
            (frac[0] / CELL).floor() as i64,
            (frac[1] / CELL).floor() as i64,
            (frac[2] / CELL).floor() as i64,
        ];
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
                            if same_point(self.points[index].frac, frac) {
                                return Some(index);
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

fn rotation_preserves_weighted_mesh(
    rotation: [[i32; 3]; 3],
    points: &[crate::WeightedKPoint],
    lookup: &PointLookup<'_>,
) -> Result<(), SymmetryError> {
    let reciprocal = ReciprocalRotation::new(rotation);
    for (index, point) in points.iter().enumerate() {
        let image = reciprocal.apply(point.frac);
        let Some(target) = lookup.find(image) else {
            return Err(SymmetryError::KListNotSymmetric { point: index });
        };
        if (points[target].weight - point.weight).abs() > WEIGHT_TOL {
            return Err(SymmetryError::KListWeightNotPreserved { point: index });
        }
    }
    Ok(())
}
