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

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::fmt;

use moyo::MoyoDataset;
use moyo::base::{Cell as MoyoCell, Lattice as MoyoLattice, Position as MoyoPosition};

use crate::kmesh::PointLookup;
use crate::{
    COORD_TOL, Cell, FullMesh, KList, KMeshError, Matrix3, ReciprocalRotation, Representatives,
    UniformMesh, Vector3, WEIGHT_TOL, wrap_fractional,
};

/// Tolerance on fractional coordinates when checking compatibility with an
/// FFT grid or a shifted k mesh. Comparisons in grid steps scale this by the
/// grid dimension. It is the same exactness tolerance as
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
    /// is nonzero: this implementation does not generate combined
    /// time-reversal operations that flip an antiferromagnetic pattern, which
    /// is conservative (it may keep more k points) and avoids ambiguity where
    /// the specification is silent.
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
    time_reversal: bool,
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

    /// Spatial reciprocal rotation `R^{-T}` acting on fractional reciprocal
    /// coordinates, without time reversal.
    pub fn reciprocal_rotation(&self) -> ReciprocalRotation {
        ReciprocalRotation::new(self.reciprocal_rotation)
    }

    /// Spatial reciprocal rotation matrix `R^{-T}`.
    pub fn reciprocal_rotation_matrix(&self) -> [[i32; 3]; 3] {
        self.reciprocal_rotation
    }

    /// Whether this record is combined with time reversal. Time reversal
    /// negates reciprocal vectors, so the effective action on k is `-R^{-T}`.
    pub fn time_reversal(&self) -> bool {
        self.time_reversal
    }

    /// Effective reciprocal rotation including the time-reversal flag:
    /// `R^{-T}` without time reversal and `-R^{-T}` with it.
    pub fn effective_reciprocal_rotation(&self) -> ReciprocalRotation {
        if self.time_reversal {
            ReciprocalRotation::new(negate_matrix(self.reciprocal_rotation))
        } else {
            self.reciprocal_rotation()
        }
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

    /// Integer cell shifts for the inverse operation, using the unwrapped
    /// inverse translation `-R^{-1} t` of the stored translation `t`.
    ///
    /// A caller that wraps the inverse translation into `[0, 1)` first can
    /// get a different integer shift and must not use it with these shifts.
    pub fn inverse_atom_shifts(&self) -> &[[i32; 3]] {
        &self.inverse_atom_shifts
    }
}

/// A filtered space-group symmetry group.
#[derive(Debug, Clone, PartialEq)]
pub struct Symmetry {
    operations: Vec<SymmetryOperation>,
    /// Reciprocal rotations used to expand declared representatives to full
    /// stars: the crystal group before the FFT-grid filter, further restricted
    /// to the mesh subgroup after mesh filtering.
    crystal_rotations: Vec<ReciprocalRotation>,
    time_reversal: bool,
    reciprocal_rotations: Vec<ReciprocalRotation>,
    closure_tolerance: f64,
}

impl Symmetry {
    /// Builds the space-group operations of `cell` with moyo and applies the
    /// filters in `options`.
    ///
    /// Operations are kept only if they preserve the magnetic moments (when
    /// given) and map the FFT grid onto itself (when `fft_grid` is given).
    /// Moments are collinear scalars; an operation is dropped if it maps an
    /// atom to an atom with a different moment. Time reversal is available
    /// only when all moments are zero (or no moments are given); for any
    /// magnetic system it is dropped, so combined time-reversal operations
    /// that flip an antiferromagnetic pattern are not generated. For an FFT
    /// grid, accepted translations are snapped to grid shifts using a
    /// tolerance tied to `symprec` so that the selected operations remain a
    /// closed subgroup.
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
    /// non-unimodular rotation, [`SymmetryError::AtomMappingFailed`] if an
    /// operation does not map the atoms onto themselves within the tolerance
    /// derived from `symprec` and moyo's closure bound, and
    /// [`SymmetryError::NotClosed`] if the tolerance-selected operations are
    /// not closed under composition.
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
        // moyo rebuilds operations by group multiplication and accepts a
        // closure error up to twice the symprec it actually used.
        let atom_map_tolerance = 2.0 * dataset.symprec;
        let closure_tolerance = translation_tolerance(cell, atom_map_tolerance);
        let mut crystal_operations = Vec::with_capacity(dataset.operations.len());
        for (operation_index, operation) in dataset.operations.iter().enumerate() {
            let rotation = operation.rotation_as_array();
            let determinant = determinant_i64(rotation);
            if determinant != 1 && determinant != -1 {
                return Err(SymmetryError::InvalidRotationDeterminant {
                    operation: operation_index,
                    determinant,
                });
            }
            let cartesian_rotation = cartesian_rotation_from_moyo(operation, &moyo_cell.lattice);
            crystal_operations.push(build_symmetry_operation(
                cell,
                rotation,
                operation.translation_as_array(),
                cartesian_rotation,
                determinant as i32,
                atom_map_tolerance,
                operation_index,
            )?);
        }

        let mut time_reversal = true;
        if let Some(moments) = &options.magnetic_moments {
            crystal_operations.retain(|operation| {
                operation.atom_map.iter().enumerate().all(|(atom, &image)| {
                    (moments[atom] - moments[image]).abs() <= options.magnetic_tolerance
                })
            });
            time_reversal = moments
                .iter()
                .all(|moment| moment.abs() <= options.magnetic_tolerance);
        }

        if let Some((left, right)) = first_nonclosed_pair(&crystal_operations, closure_tolerance) {
            return Err(SymmetryError::NotClosed { left, right });
        }
        let crystal_rotations = completed_reciprocal_rotations(&crystal_operations, time_reversal);
        let (operations, reciprocal_rotations) = match options.fft_grid {
            None => (crystal_operations, crystal_rotations.clone()),
            Some(grid) => {
                let mut filtered = Vec::new();
                for operation in &crystal_operations {
                    let Some(snapped) = snap_translation_to_fft_grid(
                        operation.rotation,
                        operation.translation,
                        grid,
                        closure_tolerance,
                    ) else {
                        continue;
                    };
                    if snapped == operation.translation {
                        filtered.push(operation.clone());
                    } else {
                        let mut snapped_operation = operation.clone();
                        rebase_operation_translation(&mut snapped_operation, snapped);
                        filtered.push(snapped_operation);
                    }
                }
                let filtered = reduce_to_closed_subgroup(filtered, closure_tolerance)?;
                let reciprocal_rotations = completed_reciprocal_rotations(&filtered, time_reversal);
                (filtered, reciprocal_rotations)
            }
        };

        Ok(Self {
            operations,
            crystal_rotations,
            time_reversal,
            reciprocal_rotations,
            closure_tolerance,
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

    /// Operations of the group. For a mesh-filtered group this contains one
    /// record per accepted candidate; [`SymmetryOperation::time_reversal`]
    /// distinguishes combined time-reversed operations.
    pub fn operations(&self) -> &[SymmetryOperation] {
        &self.operations
    }

    /// Whether time reversal is a symmetry of the magnetic configuration and,
    /// for a mesh-filtered group, of the k mesh.
    pub fn time_reversal(&self) -> bool {
        self.time_reversal
    }

    /// Returns the subgroup of operations whose reciprocal rotation maps the
    /// shifted uniform k mesh onto itself, with time reversal retained only
    /// if it also maps the mesh onto itself.
    ///
    /// Each accepted candidate is kept as a spatial operation plus a
    /// time-reversal flag. When time reversal is a symmetry, the candidates
    /// `Q` and `-Q` are tested individually against the mesh, so a combined
    /// time-reversed operation is retained even when `Q` alone and pure time
    /// reversal alone do not map the mesh. `reciprocal_rotations` is derived
    /// from the accepted records.
    ///
    /// # Errors
    ///
    /// Returns [`SymmetryError::NotClosed`] if the tolerance-selected
    /// operations are not closed under composition.
    pub fn filter_for_uniform_mesh(&self, mesh: &UniformMesh) -> Result<Self, SymmetryError> {
        filter_candidates(self, |rotation| {
            reciprocal_rotation_maps_uniform_mesh(rotation.matrix(), mesh)
        })
    }

    /// Returns the subgroup of operations whose reciprocal rotation maps the
    /// weighted full k mesh onto itself with its weights, keeping the spatial
    /// operation and time-reversal flag for every accepted candidate as in
    /// [`Symmetry::filter_for_uniform_mesh`].
    ///
    /// # Errors
    ///
    /// Returns [`SymmetryError::NotClosed`] if the tolerance-selected
    /// operations are not closed under composition.
    pub fn filter_for_full_mesh(&self, full: &FullMesh) -> Result<Self, SymmetryError> {
        let lookup = PointLookup::new(full.points());
        filter_candidates(self, |rotation| {
            rotation_preserves_weighted_mesh(rotation.matrix(), full.points(), &lookup).is_ok()
        })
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
    /// Only the representatives are returned. To symmetrize a density with
    /// the same group, filter it with [`Symmetry::filter_for_uniform_mesh`]
    /// for this mesh before averaging.
    ///
    /// # Errors
    ///
    /// Returns [`SymmetryError::NotClosed`] if the selected mesh subgroup is
    /// not closed, [`SymmetryError::KPointMappingFailed`] if an accepted
    /// rotation cannot be mapped back to a mesh point within
    /// [`GRID_COORD_TOL`], and [`SymmetryError::KMesh`] if the resulting
    /// weights do not normalize.
    pub fn reduce_uniform_mesh(
        &self,
        mesh: &UniformMesh,
    ) -> Result<Representatives, SymmetryError> {
        let filtered = self.filter_for_uniform_mesh(mesh)?;
        let full = FullMesh::uniform(mesh.clone());
        reduce_full_mesh(&filtered.reciprocal_rotations, &full)
    }

    /// Expands star representatives under the crystal group (and time
    /// reversal when allowed) for a declared list without a remembered
    /// source, or under the mesh subgroup when the list remembers its source
    /// mesh, then applies the mesh and FFT-grid rule to the expanded full
    /// mesh and checks that its weights are preserved. A declared list
    /// without a remembered source must hold full stars of the group that
    /// expands it: the crystal group, or the mesh subgroup of a mesh-filtered
    /// group. When the representatives remember their source uniform mesh,
    /// the expansion must also reproduce that mesh and its weights.
    ///
    /// # Errors
    ///
    /// Returns [`SymmetryError::NotClosed`] if the mesh subgroup is not
    /// closed, [`SymmetryError::KMesh`] if the representatives overlap or are
    /// malformed, [`SymmetryError::KListNotSymmetric`] if an image of an
    /// expanded point is missing from the mesh,
    /// [`SymmetryError::KListWeightNotPreserved`] if an image has a different
    /// weight, and [`SymmetryError::IncompleteExpansion`] if the expansion
    /// does not reproduce the remembered source mesh.
    pub fn expand_representatives(
        &self,
        representatives: &Representatives,
    ) -> Result<FullMesh, SymmetryError> {
        match representatives.source_full() {
            Some(source) => {
                let filtered = self.filter_for_full_mesh(source)?;
                let rotations = filtered.reciprocal_rotations();
                let expanded = representatives.expand(&rotations)?;
                let lookup = PointLookup::new(expanded.points());
                for rotation in &rotations {
                    rotation_preserves_weighted_mesh(
                        rotation.matrix(),
                        expanded.points(),
                        &lookup,
                    )?;
                }
                if expanded.len() != source.len() {
                    return Err(SymmetryError::IncompleteExpansion {
                        expected: source.len(),
                        got: expanded.len(),
                    });
                }
                let source_lookup = PointLookup::new(source.points());
                for (index, point) in expanded.points().iter().enumerate() {
                    let Some(target) = source_lookup.find(point.frac) else {
                        return Err(SymmetryError::KListNotSymmetric { point: index });
                    };
                    if (source.points()[target].weight - point.weight).abs() > WEIGHT_TOL {
                        return Err(SymmetryError::KListWeightNotPreserved { point: index });
                    }
                }
                Ok(expanded)
            }
            None => {
                // Declared representatives must be stars of the group that
                // expands them (the crystal group, or the mesh subgroup of a
                // mesh-filtered group): expand first, then apply the mesh and
                // FFT-grid rule to the expanded full mesh.
                let expanded = representatives.expand(&self.crystal_rotations)?;
                let filtered = self.filter_for_full_mesh(&expanded)?;
                let lookup = PointLookup::new(expanded.points());
                for rotation in &filtered.reciprocal_rotations {
                    rotation_preserves_weighted_mesh(
                        rotation.matrix(),
                        expanded.points(),
                        &lookup,
                    )?;
                }
                Ok(expanded)
            }
        }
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
    /// Only the representatives are returned. To symmetrize a density with
    /// the same group, filter it with [`Symmetry::filter_for_uniform_mesh`] or
    /// [`Symmetry::filter_for_full_mesh`] before averaging.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Symmetry::reduce_uniform_mesh`] or
    /// [`Symmetry::expand_representatives`], and [`SymmetryError::NotClosed`]
    /// if a selected mesh subgroup is not closed.
    pub fn reduce_k_list(&self, list: &KList) -> Result<KList, SymmetryError> {
        match list {
            KList::FullMesh(full) => match full.uniform_mesh() {
                Some(_) => {
                    let filtered = self.filter_for_full_mesh(full)?;
                    let reduced = reduce_full_mesh(&filtered.reciprocal_rotations, full)?;
                    Ok(KList::Representatives(reduced))
                }
                None => Ok(KList::FullMesh(full.clone())),
            },
            KList::Representatives(representatives) => {
                let expanded = self.expand_representatives(representatives)?;
                match expanded.uniform_mesh() {
                    Some(_) => {
                        let source = representatives.source_full().unwrap_or(&expanded);
                        let filtered = self.filter_for_full_mesh(source)?;
                        let reduced = reduce_full_mesh(&filtered.reciprocal_rotations, source)?;
                        Ok(KList::Representatives(reduced))
                    }
                    None => Ok(KList::Representatives(representatives.clone())),
                }
            }
            KList::Path(path) => Ok(KList::Path(path.clone())),
        }
    }

    /// All distinct effective reciprocal rotations of the group, including
    /// combined time-reversed candidates. For an unfiltered group with time
    /// reversal this is the completed set `{Q} U {-Q}`.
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
    /// Expanded representatives do not reproduce their remembered source mesh.
    IncompleteExpansion {
        /// Number of points in the source mesh.
        expected: usize,
        /// Number of points produced by the expansion.
        got: usize,
    },
    /// The number of force vectors differs from the number of atoms.
    ForceCountMismatch {
        /// Number of atoms in the symmetry group.
        atoms: usize,
        /// Number of force vectors supplied.
        forces: usize,
    },
    /// A rotated G vector does not fit in `i32` components.
    GVectorOverflow {
        /// Original integer reciprocal-lattice vector.
        vector: [i32; 3],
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
            Self::IncompleteExpansion { expected, got } => write!(
                f,
                "expanded representatives give {got} points, expected {expected} from the source mesh"
            ),
            Self::ForceCountMismatch { atoms, forces } => {
                write!(f, "got {forces} force vectors for {atoms} atoms")
            }
            Self::GVectorOverflow { vector } => write!(
                f,
                "rotated image of G vector {vector:?} does not fit in i32 components"
            ),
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
    let mut rotations = reciprocal_rotations_from_operations(operations);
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

fn reciprocal_rotations_from_operations(
    operations: &[SymmetryOperation],
) -> Vec<ReciprocalRotation> {
    let mut rotations: Vec<ReciprocalRotation> = Vec::new();
    for operation in operations {
        let rotation = operation.effective_reciprocal_rotation();
        if !rotations.contains(&rotation) {
            rotations.push(rotation);
        }
    }
    rotations
}

fn filter_candidates<F>(symmetry: &Symmetry, accepts: F) -> Result<Symmetry, SymmetryError>
where
    F: Fn(ReciprocalRotation) -> bool,
{
    let mut operations: Vec<SymmetryOperation> = Vec::new();
    let mut seen: HashSet<([[i32; 3]; 3], bool, [u64; 3])> = HashSet::new();
    let mut all_accepted = true;
    for operation in &symmetry.operations {
        let mut candidates = vec![operation.clone()];
        if symmetry.time_reversal {
            let mut toggled = operation.clone();
            toggled.time_reversal = !operation.time_reversal;
            candidates.push(toggled);
        }
        for candidate in candidates {
            if !accepts(candidate.effective_reciprocal_rotation()) {
                all_accepted = false;
                continue;
            }
            let key = (
                candidate.rotation,
                candidate.time_reversal,
                candidate.translation.map(f64::to_bits),
            );
            if seen.insert(key) {
                operations.push(candidate);
            }
        }
    }
    // The parent group is closed, and adding the time-reversed copy of every
    // operation preserves closure. Only a proper subset needs a new check.
    if !all_accepted
        && let Some((left, right)) = first_nonclosed_pair(&operations, symmetry.closure_tolerance)
    {
        return Err(SymmetryError::NotClosed { left, right });
    }
    let reciprocal_rotations = reciprocal_rotations_from_operations(&operations);
    let time_reversal = symmetry.time_reversal
        && reciprocal_rotations.contains(&ReciprocalRotation::new(INVERSION));
    let crystal_rotations = symmetry
        .crystal_rotations
        .iter()
        .copied()
        .filter(|rotation| accepts(*rotation))
        .collect();
    Ok(Symmetry {
        operations,
        crystal_rotations,
        time_reversal,
        reciprocal_rotations,
        closure_tolerance: symmetry.closure_tolerance,
    })
}

fn reduce_full_mesh(
    rotations: &[ReciprocalRotation],
    full: &FullMesh,
) -> Result<Representatives, SymmetryError> {
    let points = full.points();
    let lookup = PointLookup::new(points);
    let count = points.len();
    let mut visited = vec![false; count];
    let mut representatives = Vec::new();
    for start in 0..count {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let mut stack = vec![start];
        let mut orbit = Vec::new();
        while let Some(current) = stack.pop() {
            orbit.push(current);
            let frac = points[current].frac;
            for rotation in rotations {
                let image = rotation.apply(frac);
                let Some(index) = lookup.find(image) else {
                    return Err(SymmetryError::KPointMappingFailed { point: current });
                };
                if !visited[index] {
                    visited[index] = true;
                    stack.push(index);
                }
            }
        }
        orbit.sort_unstable();
        let first_weight = points[orbit[0]].weight;
        let weight = if orbit
            .iter()
            .all(|&index| points[index].weight == first_weight)
        {
            first_weight * orbit.len() as f64
        } else {
            orbit.iter().map(|&index| points[index].weight).sum()
        };
        representatives.push((points[orbit[0]].frac, weight));
    }
    let mut reduced = Representatives::new(representatives).map_err(SymmetryError::from)?;
    reduced.set_source_full(full.clone());
    Ok(reduced)
}

fn translation_tolerance(cell: &Cell, symprec: f64) -> f64 {
    let max_reciprocal = cell
        .reciprocal()
        .iter()
        .map(|row| (row[0] * row[0] + row[1] * row[1] + row[2] * row[2]).sqrt())
        .fold(0.0_f64, f64::max);
    (symprec * max_reciprocal / (2.0 * PI)).max(GRID_COORD_TOL)
}

struct TranslationBucket {
    cells: i64,
    width: f64,
    tolerance: f64,
    buckets: HashMap<[i64; 3], Vec<Vector3>>,
}

impl TranslationBucket {
    fn new(translations: &[Vector3], tolerance: f64) -> Self {
        let cells = ((1.0 / (2.0 * tolerance)).ceil() as i64).max(1);
        let width = 1.0 / cells as f64;
        let mut buckets: HashMap<[i64; 3], Vec<Vector3>> = HashMap::new();
        for &translation in translations {
            let key = translation.map(|value| ((value / width).floor() as i64).rem_euclid(cells));
            buckets.entry(key).or_default().push(translation);
        }
        Self {
            cells,
            width,
            tolerance,
            buckets,
        }
    }

    fn bin_range(&self, value: f64) -> (i64, i64) {
        let lo = ((value - self.tolerance) / self.width).floor();
        let hi = ((value + self.tolerance) / self.width).floor();
        if !lo.is_finite() || !hi.is_finite() || hi - lo + 1.0 >= self.cells as f64 {
            (0, self.cells - 1)
        } else {
            (lo as i64, hi as i64)
        }
    }

    fn contains(&self, translation: Vector3) -> bool {
        let (x0, x1) = self.bin_range(translation[0]);
        let (y0, y1) = self.bin_range(translation[1]);
        let (z0, z1) = self.bin_range(translation[2]);
        for x in x0..=x1 {
            let x = x.rem_euclid(self.cells);
            for y in y0..=y1 {
                let y = y.rem_euclid(self.cells);
                for z in z0..=z1 {
                    let z = z.rem_euclid(self.cells);
                    if let Some(bucket) = self.buckets.get(&[x, y, z]) {
                        for &candidate in bucket {
                            if (0..3).all(|axis| {
                                circular_diff(candidate[axis], translation[axis]) <= self.tolerance
                            }) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }
}

struct OperationGroup {
    rotation: [[i32; 3]; 3],
    time_reversal: bool,
    entries: Vec<(usize, Vector3)>,
    translations: TranslationBucket,
}

fn first_nonclosed_pair(
    operations: &[SymmetryOperation],
    translation_tolerance: f64,
) -> Option<(usize, usize)> {
    let identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    let has_identity = operations.iter().any(|operation| {
        !operation.time_reversal
            && operation.rotation == identity
            && (0..3).all(|axis| {
                circular_diff(operation.translation[axis], 0.0) <= translation_tolerance
            })
    });
    if !has_identity {
        return Some((0, 0));
    }
    let mut group_index: HashMap<([[i32; 3]; 3], bool), usize> = HashMap::new();
    let mut groups: Vec<OperationGroup> = Vec::new();
    for (operation_index, operation) in operations.iter().enumerate() {
        let key = (operation.rotation, operation.time_reversal);
        let index = match group_index.get(&key) {
            Some(&index) => index,
            None => {
                let index = groups.len();
                group_index.insert(key, index);
                groups.push(OperationGroup {
                    rotation: operation.rotation,
                    time_reversal: operation.time_reversal,
                    entries: Vec::new(),
                    translations: TranslationBucket::new(&[], translation_tolerance),
                });
                index
            }
        };
        groups[index]
            .entries
            .push((operation_index, operation.translation));
    }
    for group in &mut groups {
        let translations: Vec<Vector3> = group
            .entries
            .iter()
            .map(|(_, translation)| *translation)
            .collect();
        group.translations = TranslationBucket::new(&translations, translation_tolerance);
    }
    let group_count = groups.len();
    let mut products: Vec<Vec<Option<usize>>> = vec![vec![None; group_count]; group_count];
    for (left_index, left) in groups.iter().enumerate() {
        for (right_index, right) in groups.iter().enumerate() {
            let rotation = mat_mul_integer(left.rotation, right.rotation);
            let time_reversal = left.time_reversal ^ right.time_reversal;
            products[left_index][right_index] =
                group_index.get(&(rotation, time_reversal)).copied();
        }
    }
    for (left_index, left) in groups.iter().enumerate() {
        for (right_index, right) in groups.iter().enumerate() {
            let Some(product_index) = products[left_index][right_index] else {
                return Some((left.entries[0].0, right.entries[0].0));
            };
            let product = &groups[product_index];
            for &(left_operation, left_translation) in &left.entries {
                for &(right_operation, right_translation) in &right.entries {
                    let rotated = apply_integer_to_fractional(left.rotation, right_translation);
                    let translation = [
                        wrap_fractional(rotated[0] + left_translation[0]),
                        wrap_fractional(rotated[1] + left_translation[1]),
                        wrap_fractional(rotated[2] + left_translation[2]),
                    ];
                    if !product.translations.contains(translation) {
                        return Some((left_operation, right_operation));
                    }
                }
            }
        }
    }
    None
}

// The fixed-size 3x3 crystallographic matrix helpers below (integer
// multiplication, determinant/inverse/cofactor, matrix-vector products and
// fractional application) are exact exceptions to the tenferro
// linear-algebra rule: routing these tiny coordinate operations through tensor
// machinery would add overhead and lose exact integer arithmetic.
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
    let rows = match row {
        0 => [1, 2],
        1 => [0, 2],
        _ => [0, 1],
    };
    let cols = match col {
        0 => [1, 2],
        1 => [0, 2],
        _ => [0, 1],
    };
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

fn cartesian_rotation_from_moyo(
    operation: &moyo::base::Operation,
    lattice: &MoyoLattice,
) -> Matrix3 {
    let matrix = operation.cartesian_rotation(lattice);
    [
        [matrix[(0, 0)], matrix[(0, 1)], matrix[(0, 2)]],
        [matrix[(1, 0)], matrix[(1, 1)], matrix[(1, 2)]],
        [matrix[(2, 0)], matrix[(2, 1)], matrix[(2, 2)]],
    ]
}

/// Replaces the stored translation with a snapped one and moves the atom
/// shifts by the same integer vector, then rebuilds the inverse shifts.
fn rebase_operation_translation(operation: &mut SymmetryOperation, translation: Vector3) {
    let integer_shift = [
        (translation[0] - operation.translation[0]).round() as i32,
        (translation[1] - operation.translation[1]).round() as i32,
        (translation[2] - operation.translation[2]).round() as i32,
    ];
    operation.translation = translation;
    for shift in &mut operation.atom_shifts {
        for axis in 0..3 {
            shift[axis] += integer_shift[axis];
        }
    }
    let inverse_rotation = transpose_integer(operation.reciprocal_rotation);
    for (atom, &image) in operation.atom_map.iter().enumerate() {
        let rotated_shift = mat_vec_integer(inverse_rotation, operation.atom_shifts[atom]);
        operation.inverse_atom_shifts[image] =
            [-rotated_shift[0], -rotated_shift[1], -rotated_shift[2]];
    }
}

fn build_symmetry_operation(
    cell: &Cell,
    rotation: [[i32; 3]; 3],
    translation: Vector3,
    cartesian_rotation: Matrix3,
    determinant: i32,
    atom_map_tolerance: f64,
    operation_index: usize,
) -> Result<SymmetryOperation, SymmetryError> {
    let inverse = inverse_integer(rotation).ok_or(SymmetryError::InvalidRotationDeterminant {
        operation: operation_index,
        determinant: i64::from(determinant),
    })?;
    let reciprocal_rotation = transpose_integer(inverse);
    let translation = translation.map(wrap_fractional);
    let (atom_map, atom_shifts) = find_atom_map(
        cell,
        rotation,
        translation,
        atom_map_tolerance,
        operation_index,
    )?;
    let atom_count = cell.atoms().len();
    let mut inverse_atom_map = vec![0_usize; atom_count];
    let mut inverse_atom_shifts = vec![[0_i32; 3]; atom_count];
    for (atom, &image) in atom_map.iter().enumerate() {
        inverse_atom_map[image] = atom;
        let rotated_shift = mat_vec_integer(inverse, atom_shifts[atom]);
        inverse_atom_shifts[image] = [-rotated_shift[0], -rotated_shift[1], -rotated_shift[2]];
    }
    Ok(SymmetryOperation {
        rotation,
        translation,
        reciprocal_rotation,
        cartesian_rotation,
        determinant,
        time_reversal: false,
        atom_map,
        atom_shifts,
        inverse_atom_map,
        inverse_atom_shifts,
    })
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

fn rotation_compatible_with_fft_grid(rotation: [[i32; 3]; 3], grid: [usize; 3]) -> bool {
    for (row, rotation_row) in rotation.iter().enumerate() {
        for (col, &entry) in rotation_row.iter().enumerate() {
            let coefficient = i64::from(entry) * grid[row] as i64;
            if coefficient % grid[col] as i64 != 0 {
                return false;
            }
        }
    }
    true
}

/// Returns the translation snapped to the nearest FFT-grid shift when the
/// rotation maps the grid onto itself and the translation misses a grid shift
/// by at most `tolerance` in fractional coordinates.
///
/// The tolerance comes from `symprec` (through moyo's closure bound), not from
/// the exact grid tolerance: moyo's translations carry a symmetry-search
/// error, and snapping accepted translations to exact grid shifts makes the
/// selected subset a subgroup instead of a tolerance slice that fails closure.
fn snap_translation_to_fft_grid(
    rotation: [[i32; 3]; 3],
    translation: Vector3,
    grid: [usize; 3],
    tolerance: f64,
) -> Option<Vector3> {
    if !rotation_compatible_with_fft_grid(rotation, grid) {
        return None;
    }
    let mut snapped = [0.0; 3];
    for axis in 0..3 {
        let grid_steps = translation[axis] * grid[axis] as f64;
        let rounded = grid_steps.round();
        if (grid_steps - rounded).abs() > tolerance * grid[axis] as f64 {
            return None;
        }
        snapped[axis] = wrap_fractional(rounded / grid[axis] as f64);
    }
    Some(snapped)
}

fn reduce_to_closed_subgroup(
    mut operations: Vec<SymmetryOperation>,
    tolerance: f64,
) -> Result<Vec<SymmetryOperation>, SymmetryError> {
    let identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    let Some(mut identity_index) = operations.iter().position(|operation| {
        !operation.time_reversal
            && operation.rotation == identity
            && (0..3).all(|axis| circular_diff(operation.translation[axis], 0.0) <= tolerance)
    }) else {
        return Err(SymmetryError::NotClosed { left: 0, right: 0 });
    };
    loop {
        let Some((left, right)) = first_nonclosed_pair(&operations, tolerance) else {
            return Ok(operations);
        };
        let remove_index = if left != identity_index && right != identity_index {
            left.max(right)
        } else if left != identity_index {
            left
        } else if right != identity_index {
            right
        } else {
            return Err(SymmetryError::NotClosed { left, right });
        };
        operations.remove(remove_index);
        if remove_index < identity_index {
            identity_index -= 1;
        }
    }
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

fn circular_diff(a: f64, b: f64) -> f64 {
    let diff = (a - b).rem_euclid(1.0);
    diff.min(1.0 - diff)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Atom, Cell};

    #[test]
    fn weighted_reduction_keeps_original_source_mesh() {
        let cell = Cell::new(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            vec![Atom::new([0.0, 0.0, 0.0], 0).unwrap()],
        )
        .unwrap();
        let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1e-5)).unwrap();
        let points = [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
            [0.5, 0.5, 0.5],
        ];
        let deviation = 0.4 * WEIGHT_TOL;
        let weights = [
            0.125,
            0.125 + deviation,
            0.125,
            0.125 - deviation,
            0.125,
            0.125,
            0.125,
            0.125,
        ];
        let full = FullMesh::from_explicit(&points, &weights).unwrap();
        assert!(full.uniform_mesh().is_some());

        let KList::Representatives(reduced) = symmetry
            .reduce_k_list(&KList::FullMesh(full.clone()))
            .unwrap()
        else {
            panic!("expected representatives");
        };
        assert_eq!(reduced.source_full(), Some(&full));

        let KList::Representatives(reduced_again) = symmetry
            .reduce_k_list(&KList::Representatives(reduced))
            .unwrap()
        else {
            panic!("expected representatives");
        };
        assert_eq!(reduced_again.source_full(), Some(&full));
    }
}
