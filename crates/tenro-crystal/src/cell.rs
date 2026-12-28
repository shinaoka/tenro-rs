//! Periodic cell, reciprocal cell, volume, and periodic neighbour search.
//!
//! Lattice vectors are stored as rows, in bohr. A fractional coordinate
//! `f = [f0, f1, f2]` is mapped to Cartesian space by
//! `r = f0 * a0 + f1 * a1 + f2 * a2`, and reciprocal vectors satisfy
//! `a_i . b_j = 2 pi delta_ij`. Reciprocal vectors are in bohr^-1.

use std::fmt;

use crate::wrap_fractional;

/// A three-component vector or a row of a 3x3 matrix.
pub type Vector3 = [f64; 3];

/// Three lattice vectors stored as rows.
pub type Matrix3 = [Vector3; 3];

/// One atom in the unit cell.
#[derive(Debug, Clone, PartialEq)]
pub struct Atom {
    /// Fractional coordinates, wrapped into `[0, 1)`.
    pub position: Vector3,
    /// Caller-defined species index.
    pub species: usize,
}

impl Atom {
    /// Creates an atom, wrapping its fractional position into `[0, 1)`.
    ///
    /// # Errors
    ///
    /// Returns [`CellError::NonFinitePosition`] if a position component is
    /// not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_crystal::Atom;
    ///
    /// let atom = Atom::new([-0.25, 1.25, 0.5], 7).unwrap();
    /// assert_eq!(atom.species, 7);
    /// assert_eq!(atom.position, [0.75, 0.25, 0.5]);
    /// ```
    pub fn new(position: Vector3, species: usize) -> Result<Self, CellError> {
        validate_vector(position).map_err(|_| CellError::NonFinitePosition)?;
        Ok(Self {
            position: position.map(wrap_fractional),
            species,
        })
    }
}

/// A periodic cell with lattice vectors, reciprocal vectors, and atoms.
///
/// # Examples
///
/// ```
/// use tenro_crystal::{Atom, Cell};
///
/// let cell = Cell::new(
///     [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
///     vec![Atom::new([0.0, 0.0, 0.0], 0).unwrap()],
/// )
/// .unwrap();
/// assert_eq!(cell.volume(), 8.0);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Cell {
    lattice: Matrix3,
    reciprocal: Matrix3,
    volume: f64,
    atoms: Vec<Atom>,
}

/// A periodic image of an atom within a cutoff radius.
#[derive(Debug, Clone, PartialEq)]
pub struct Neighbor {
    /// Index of the neighbouring atom in the cell.
    pub atom: usize,
    /// Integer lattice translation of the neighbouring atom.
    pub shift: [i32; 3],
    /// Distance in bohr.
    pub distance: f64,
}

/// Errors from cell construction and neighbour search.
#[derive(Debug, Clone, PartialEq)]
pub enum CellError {
    /// A lattice component is not finite.
    NonFiniteLattice,
    /// The lattice vectors are linearly dependent (or too close to it).
    SingularLattice,
    /// The derived reciprocal lattice contains a non-finite component.
    NonFiniteReciprocal,
    /// An atom position component is not finite (constructed without an atom
    /// index, as in [`Atom::new`]).
    NonFinitePosition,
    /// An atom position component is not finite.
    NonFiniteAtomPosition {
        /// Index of the offending atom.
        index: usize,
    },
    /// An atom index is outside the cell.
    AtomIndexOutOfBounds {
        /// Requested index.
        index: usize,
        /// Number of atoms in the cell.
        len: usize,
    },
    /// The cutoff radius is not finite.
    NonFiniteCutoff,
    /// The cutoff radius is negative.
    NegativeCutoff {
        /// Requested cutoff radius.
        cutoff: f64,
    },
    /// The cutoff radius is too large for the integer image shift.
    CutoffTooLarge,
}

impl fmt::Display for CellError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteLattice => write!(f, "lattice contains a non-finite component"),
            Self::SingularLattice => write!(f, "lattice vectors are singular"),
            Self::NonFiniteReciprocal => {
                write!(f, "reciprocal lattice contains a non-finite component")
            }
            Self::NonFinitePosition => {
                write!(f, "atom position contains a non-finite component")
            }
            Self::NonFiniteAtomPosition { index } => {
                write!(f, "atom {index} has a non-finite position")
            }
            Self::AtomIndexOutOfBounds { index, len } => {
                write!(
                    f,
                    "atom index {index} out of bounds for a cell with {len} atoms"
                )
            }
            Self::NonFiniteCutoff => write!(f, "cutoff radius is not finite"),
            Self::NegativeCutoff { cutoff } => {
                write!(f, "cutoff radius must be non-negative, got {cutoff}")
            }
            Self::CutoffTooLarge => write!(f, "cutoff radius is too large"),
        }
    }
}

impl std::error::Error for CellError {}

impl Cell {
    /// Builds a cell from lattice vectors (rows, bohr) and atoms.
    ///
    /// Atom positions are wrapped into `[0, 1)`. The lattice must be finite
    /// and non-singular; its orientation is free and the volume is positive.
    ///
    /// # Errors
    ///
    /// Returns [`CellError::NonFiniteLattice`] for a non-finite lattice
    /// component, [`CellError::SingularLattice`] if the lattice is linearly
    /// dependent, [`CellError::NonFiniteReciprocal`] if the reciprocal lattice
    /// overflows, and [`CellError::NonFiniteAtomPosition`] with the atom index
    /// for a non-finite atom position.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_crystal::Cell;
    ///
    /// let cell = Cell::new(
    ///     [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ///     Vec::new(),
    /// )
    /// .unwrap();
    /// assert_eq!(cell.volume(), 1.0);
    /// ```
    pub fn new(lattice: Matrix3, atoms: Vec<Atom>) -> Result<Self, CellError> {
        for row in &lattice {
            validate_vector(*row).map_err(|_| CellError::NonFiniteLattice)?;
        }

        let a0 = lattice[0];
        let a1 = lattice[1];
        let a2 = lattice[2];
        let cross12 = cross(a1, a2);
        let det = dot(a0, cross12);
        if !det.is_finite() {
            return Err(CellError::SingularLattice);
        }
        let scale = norm(a0) * norm(a1) * norm(a2);
        if det.abs() <= 1.0e-12 * scale {
            return Err(CellError::SingularLattice);
        }

        let cross20 = cross(a2, a0);
        let cross01 = cross(a0, a1);
        let reciprocal = [
            reciprocal_row(cross12, det)?,
            reciprocal_row(cross20, det)?,
            reciprocal_row(cross01, det)?,
        ];

        let mut normalized_atoms = Vec::with_capacity(atoms.len());
        for (index, atom) in atoms.into_iter().enumerate() {
            validate_vector(atom.position)
                .map_err(|_| CellError::NonFiniteAtomPosition { index })?;
            normalized_atoms.push(Atom {
                position: atom.position.map(wrap_fractional),
                species: atom.species,
            });
        }

        Ok(Self {
            lattice,
            reciprocal,
            volume: det.abs(),
            atoms: normalized_atoms,
        })
    }

    /// Lattice vectors (rows) in bohr.
    pub fn lattice(&self) -> &Matrix3 {
        &self.lattice
    }

    /// Reciprocal lattice vectors (rows) in bohr^-1, satisfying
    /// `a_i . b_j = 2 pi delta_ij`.
    pub fn reciprocal(&self) -> &Matrix3 {
        &self.reciprocal
    }

    /// Cell volume in bohr^3.
    pub fn volume(&self) -> f64 {
        self.volume
    }

    /// Atoms of the cell.
    pub fn atoms(&self) -> &[Atom] {
        &self.atoms
    }

    /// Maps fractional coordinates to Cartesian coordinates in bohr.
    pub fn fractional_to_cartesian(&self, frac: Vector3) -> Vector3 {
        let a0 = scale_vector(self.lattice[0], frac[0]);
        let a1 = scale_vector(self.lattice[1], frac[1]);
        let a2 = scale_vector(self.lattice[2], frac[2]);
        add(add(a0, a1), a2)
    }

    /// Maps Cartesian coordinates in bohr to fractional coordinates.
    pub fn cartesian_to_fractional(&self, cart: Vector3) -> Vector3 {
        let inv_two_pi = 1.0 / (2.0 * std::f64::consts::PI);
        [
            dot(cart, self.reciprocal[0]) * inv_two_pi,
            dot(cart, self.reciprocal[1]) * inv_two_pi,
            dot(cart, self.reciprocal[2]) * inv_two_pi,
        ]
    }

    /// Maps fractional reciprocal coordinates to Cartesian wave vectors in bohr^-1.
    pub fn reciprocal_to_cartesian(&self, frac: Vector3) -> Vector3 {
        let b0 = scale_vector(self.reciprocal[0], frac[0]);
        let b1 = scale_vector(self.reciprocal[1], frac[1]);
        let b2 = scale_vector(self.reciprocal[2], frac[2]);
        add(add(b0, b1), b2)
    }

    /// Maps a Cartesian wave vector in bohr^-1 to fractional reciprocal coordinates.
    pub fn cartesian_to_reciprocal(&self, cart: Vector3) -> Vector3 {
        let inv_two_pi = 1.0 / (2.0 * std::f64::consts::PI);
        [
            dot(cart, self.lattice[0]) * inv_two_pi,
            dot(cart, self.lattice[1]) * inv_two_pi,
            dot(cart, self.lattice[2]) * inv_two_pi,
        ]
    }

    /// Cartesian position of atom `index` in bohr.
    ///
    /// # Errors
    ///
    /// Returns [`CellError::AtomIndexOutOfBounds`] if `index` is not an atom
    /// of the cell.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_crystal::{Atom, Cell};
    ///
    /// let cell = Cell::new(
    ///     [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
    ///     vec![Atom::new([0.5, 0.0, 0.0], 0).unwrap()],
    /// )
    /// .unwrap();
    /// assert_eq!(cell.atom_cartesian(0).unwrap(), [1.0, 0.0, 0.0]);
    /// ```
    pub fn atom_cartesian(&self, index: usize) -> Result<Vector3, CellError> {
        let atom = self
            .atoms
            .get(index)
            .ok_or(CellError::AtomIndexOutOfBounds {
                index,
                len: self.atoms.len(),
            })?;
        Ok(self.fractional_to_cartesian(atom.position))
    }

    /// Finds all periodic images of atoms within `cutoff` of atom `atom`.
    ///
    /// The atom itself at zero shift is excluded; its periodic images are
    /// included when they lie within the cutoff. Results are sorted by
    /// distance, then by atom index and shift, so the order is deterministic.
    ///
    /// # Errors
    ///
    /// Returns [`CellError::AtomIndexOutOfBounds`] if `atom` is not an atom of
    /// the cell, [`CellError::NonFiniteCutoff`] for a non-finite cutoff,
    /// [`CellError::NegativeCutoff`] for a negative cutoff, and
    /// [`CellError::CutoffTooLarge`] if the cutoff needs integer shifts that
    /// do not fit in `i32`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenro_crystal::{Atom, Cell};
    ///
    /// let cell = Cell::new(
    ///     [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ///     vec![Atom::new([0.0, 0.0, 0.0], 0).unwrap()],
    /// )
    /// .unwrap();
    /// let neighbors = cell.neighbors(0, 1.05).unwrap();
    /// assert_eq!(neighbors.len(), 6);
    /// assert_eq!(neighbors[0].shift, [-1, 0, 0]);
    /// ```
    pub fn neighbors(&self, atom: usize, cutoff: f64) -> Result<Vec<Neighbor>, CellError> {
        if atom >= self.atoms.len() {
            return Err(CellError::AtomIndexOutOfBounds {
                index: atom,
                len: self.atoms.len(),
            });
        }
        if !cutoff.is_finite() {
            return Err(CellError::NonFiniteCutoff);
        }
        if cutoff < 0.0 {
            return Err(CellError::NegativeCutoff { cutoff });
        }

        let two_pi = 2.0 * std::f64::consts::PI;
        let mut bound = [0_i64; 3];
        for (axis, b) in self.reciprocal.iter().enumerate() {
            let max_shift = (cutoff * norm(*b) / two_pi).ceil() + 2.0;
            if max_shift > i32::MAX as f64 {
                return Err(CellError::CutoffTooLarge);
            }
            bound[axis] = max_shift as i64;
        }

        let cutoff_sq = cutoff * cutoff;
        let origin = self.atoms[atom].position;
        let mut result = Vec::new();
        for (other_index, other) in self.atoms.iter().enumerate() {
            let diff = sub(other.position, origin);
            for n0 in -bound[0]..=bound[0] {
                for n1 in -bound[1]..=bound[1] {
                    for n2 in -bound[2]..=bound[2] {
                        if other_index == atom && n0 == 0 && n1 == 0 && n2 == 0 {
                            continue;
                        }
                        let frac = [
                            diff[0] + n0 as f64,
                            diff[1] + n1 as f64,
                            diff[2] + n2 as f64,
                        ];
                        let cart = self.fractional_to_cartesian(frac);
                        let distance_sq = dot(cart, cart);
                        if distance_sq <= cutoff_sq {
                            result.push(Neighbor {
                                atom: other_index,
                                shift: [n0 as i32, n1 as i32, n2 as i32],
                                distance: distance_sq.sqrt(),
                            });
                        }
                    }
                }
            }
        }

        result.sort_by(|left, right| {
            left.distance
                .total_cmp(&right.distance)
                .then_with(|| left.atom.cmp(&right.atom))
                .then_with(|| left.shift.cmp(&right.shift))
        });
        Ok(result)
    }
}

fn reciprocal_row(cross_product: Vector3, det: f64) -> Result<Vector3, CellError> {
    let two_pi = 2.0 * std::f64::consts::PI;
    let row = [
        (cross_product[0] / det) * two_pi,
        (cross_product[1] / det) * two_pi,
        (cross_product[2] / det) * two_pi,
    ];
    if row.iter().all(|component| component.is_finite()) {
        Ok(row)
    } else {
        Err(CellError::NonFiniteReciprocal)
    }
}

fn validate_vector(v: Vector3) -> Result<(), ()> {
    if v.iter().all(|component| component.is_finite()) {
        Ok(())
    } else {
        Err(())
    }
}

fn dot(a: Vector3, b: Vector3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vector3, b: Vector3) -> Vector3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn add(a: Vector3, b: Vector3) -> Vector3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: Vector3, b: Vector3) -> Vector3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale_vector(v: Vector3, factor: f64) -> Vector3 {
    [v[0] * factor, v[1] * factor, v[2] * factor]
}

fn norm(v: Vector3) -> f64 {
    dot(v, v).sqrt()
}
