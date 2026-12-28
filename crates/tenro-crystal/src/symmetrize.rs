//! Action of space-group operations on reciprocal-lattice vectors, phases,
//! and symmetrization of Cartesian vectors and tensors.
//!
//! Portions derived from SIRIUS `src/symmetry/symmetrize_pw_function.hpp`,
//! `src/symmetry/check_gvec.hpp`, `src/symmetry/symmetrize_forces.hpp` and
//! `src/symmetry/symmetrize_stress_tensor.hpp` at commit
//! 035af6f177f761aa2eb9fdb94b30921f9c0a6b2e.
//! Copyright (c), ETH Zurich. All rights reserved.
//! SPDX-License-Identifier: BSD-3-Clause

use std::collections::HashSet;
use std::f64::consts::PI;

use crate::{Matrix3, Symmetry, SymmetryError, SymmetryOperation, Vector3};

impl SymmetryOperation {
    /// Maps an integer reciprocal-lattice vector `g = [h, k, l]` by the
    /// spatial reciprocal rotation `R^{-T}`, without wrapping modulo a
    /// reciprocal lattice vector.
    ///
    /// This is the action on the G vectors of charge densities, potentials
    /// and other G-space fields. Time reversal is not a spatial operation and
    /// leaves such fields unchanged; the time-reversal flag of the record is
    /// ignored here. Use
    /// [`SymmetryOperation::effective_reciprocal_rotation`] for the action on
    /// k points.
    ///
    /// # Errors
    ///
    /// Returns [`SymmetryError::GVectorOverflow`] if an image component does
    /// not fit in `i32`.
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
    /// let inversion = symmetry
    ///     .operations()
    ///     .iter()
    ///     .find(|operation| operation.rotation() == [[-1, 0, 0], [0, -1, 0], [0, 0, -1]])
    ///     .unwrap();
    /// assert_eq!(
    ///     inversion.map_g_vector([1, -2, 3]).unwrap(),
    ///     [-1, 2, -3]
    /// );
    /// ```
    pub fn map_g_vector(&self, g: [i32; 3]) -> Result<[i32; 3], SymmetryError> {
        let rotation = self.reciprocal_rotation_matrix();
        let mut out = [0_i32; 3];
        for (row, value) in out.iter_mut().enumerate() {
            let mut sum = 0_i64;
            for (col, component) in g.iter().enumerate() {
                sum += i64::from(rotation[row][col]) * i64::from(*component);
            }
            *value =
                i32::try_from(sum).map_err(|_| SymmetryError::GVectorOverflow { vector: g })?;
        }
        Ok(out)
    }

    /// Phase factor `exp(-2 pi i g . t)` of the operation at an integer
    /// reciprocal-lattice vector `g`, returned as `[real, imaginary]`.
    ///
    /// `t` is the stored fractional translation of the operation. When a
    /// spatial function is transformed by the operation, the Fourier
    /// coefficient at the image `g' = map_g_vector(g)` acquires the phase at
    /// `g'`, `exp(-2 pi i g' . t)`.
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
    /// let identity = &symmetry.operations()[0];
    /// assert_eq!(identity.g_vector_phase([1, 2, 3]), [1.0, 0.0]);
    /// ```
    pub fn g_vector_phase(&self, g: [i32; 3]) -> [f64; 2] {
        let translation = self.translation();
        let cycles = f64::from(g[0]) * translation[0]
            + f64::from(g[1]) * translation[1]
            + f64::from(g[2]) * translation[2];
        let angle = -2.0 * PI * cycles;
        [angle.cos(), angle.sin()]
    }
}

impl Symmetry {
    /// Distinct spatial operations of the group, with combined
    /// time-reversal records collapsed to their spatial part.
    ///
    /// For an unfiltered group these are all operations. For a mesh-filtered
    /// group, [`Symmetry::operations`] can contain the same spatial operation
    /// with and without time reversal; this method keeps the first occurrence
    /// of each `(rotation, translation)` pair in group order. A combined
    /// record acts on k points by `-R^{-T}` but on time-even quantities
    /// (G-space fields, forces and stress) by the spatial rotation `R^{-T}`
    /// and translation `t`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_crystal::{Atom, Cell, Symmetry, SymmetryOptions, UniformMesh};
    ///
    /// let cell = Cell::new(
    ///     [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ///     vec![Atom::new([0.0, 0.0, 0.0], 0).unwrap()],
    /// )
    /// .unwrap();
    /// let symmetry = Symmetry::new(&cell, &SymmetryOptions::new(1.0e-5)).unwrap();
    /// let mesh = UniformMesh::new([4, 4, 4], [0.0; 3]).unwrap();
    /// let filtered = symmetry.filter_for_uniform_mesh(&mesh).unwrap();
    /// let spatial = filtered.spatial_operations();
    /// assert!(filtered.len() > spatial.len());
    /// assert_eq!(spatial.len(), symmetry.len());
    /// ```
    pub fn spatial_operations(&self) -> Vec<&SymmetryOperation> {
        let mut seen: HashSet<([[i32; 3]; 3], [u64; 3])> = HashSet::new();
        let mut operations = Vec::new();
        for operation in self.operations() {
            let key = (
                operation.rotation(),
                operation.translation().map(f64::to_bits),
            );
            if seen.insert(key) {
                operations.push(operation);
            }
        }
        operations
    }

    /// Averages per-atom Cartesian vectors (for example forces) over the
    /// spatial operations of the group.
    ///
    /// For an operation mapping atom `a` to `b`, the vector at `a` is rotated
    /// by the full Cartesian rotation (improper operations are not replaced by
    /// their proper part, as appropriate for a polar vector) and added to the
    /// result at `b`. The average is taken over
    /// [`Symmetry::spatial_operations`]. When the group was filtered for a k
    /// mesh, these are the spatial projection of the accepted reduction
    /// records, with the same atom maps and translations.
    ///
    /// # Errors
    ///
    /// Returns [`SymmetryError::ForceCountMismatch`] if `forces` does not
    /// have one vector per atom of the group.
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
    /// let mut forces = [[1.0, 2.0, 3.0]];
    /// symmetry.symmetrize_forces(&mut forces).unwrap();
    /// assert!(forces[0].iter().all(|component| component.abs() < 1.0e-12));
    /// ```
    pub fn symmetrize_forces(&self, forces: &mut [Vector3]) -> Result<(), SymmetryError> {
        let atom_count = self.operations()[0].atom_map().len();
        if forces.len() != atom_count {
            return Err(SymmetryError::ForceCountMismatch {
                atoms: atom_count,
                forces: forces.len(),
            });
        }
        let operations = self.spatial_operations();
        let mut result = vec![[0.0; 3]; atom_count];
        for operation in &operations {
            let rotation = operation.cartesian_rotation();
            let atom_map = operation.atom_map();
            for (atom, force) in forces.iter().enumerate() {
                let image = atom_map[atom];
                let rotated = rotate_vector(rotation, *force);
                for axis in 0..3 {
                    result[image][axis] += rotated[axis];
                }
            }
        }
        let scale = 1.0 / operations.len() as f64;
        for (target, summed) in forces.iter_mut().zip(result.iter()) {
            for axis in 0..3 {
                target[axis] = summed[axis] * scale;
            }
        }
        Ok(())
    }

    /// Averages a Cartesian stress tensor over the spatial operations of the
    /// group and returns its symmetric part.
    ///
    /// Each operation transforms the tensor as `R^T sigma R` with its
    /// Cartesian rotation `R`; the group average is then made symmetric in the
    /// off-diagonal components. The average uses
    /// [`Symmetry::spatial_operations`], the spatial projection of the
    /// accepted k-reduction records when the symmetry was filtered for a k
    /// mesh.
    ///
    /// A later step (cell gradient) will need the group average before this
    /// final symmetrization; this method returns only the symmetric part.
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
    /// let mut stress = [[1.0, 0.5, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
    /// symmetry.symmetrize_stress(&mut stress);
    /// assert!((stress[0][0] - 2.0).abs() < 1.0e-12);
    /// assert!(stress[0][1].abs() < 1.0e-12);
    /// ```
    pub fn symmetrize_stress(&self, stress: &mut Matrix3) {
        let operations = self.spatial_operations();
        let mut result = [[0.0; 3]; 3];
        for operation in &operations {
            let rotation = operation.cartesian_rotation();
            let transformed = rotate_tensor(rotation, *stress);
            for (row, result_row) in result.iter_mut().enumerate() {
                for (col, value) in result_row.iter_mut().enumerate() {
                    *value += transformed[row][col];
                }
            }
        }
        let scale = 1.0 / operations.len() as f64;
        for row in &mut result {
            for value in row {
                *value *= scale;
            }
        }
        for (row, col) in [(0, 1), (0, 2), (1, 2)] {
            let average = 0.5 * (result[row][col] + result[col][row]);
            result[row][col] = average;
            result[col][row] = average;
        }
        *stress = result;
    }
}

// The fixed-size 3x3 Cartesian matrix operations below are exact exceptions
// to the tenferro linear-algebra rule: routing these tiny coordinate
// operations through tensor machinery would add overhead.
fn rotate_vector(rotation: Matrix3, vector: Vector3) -> Vector3 {
    let mut out = [0.0; 3];
    for (row, value) in out.iter_mut().enumerate() {
        *value = rotation[row][0] * vector[0]
            + rotation[row][1] * vector[1]
            + rotation[row][2] * vector[2];
    }
    out
}

fn rotate_tensor(rotation: Matrix3, tensor: Matrix3) -> Matrix3 {
    let mut temp = [[0.0; 3]; 3];
    for (row, temp_row) in temp.iter_mut().enumerate() {
        for (col, value) in temp_row.iter_mut().enumerate() {
            *value = tensor[row][0] * rotation[0][col]
                + tensor[row][1] * rotation[1][col]
                + tensor[row][2] * rotation[2][col];
        }
    }
    let mut out = [[0.0; 3]; 3];
    for (row, out_row) in out.iter_mut().enumerate() {
        for (col, value) in out_row.iter_mut().enumerate() {
            *value = rotation[0][row] * temp[0][col]
                + rotation[1][row] * temp[1][col]
                + rotation[2][row] * temp[2][col];
        }
    }
    out
}
