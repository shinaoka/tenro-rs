//! Local ionic potential `V_loc(G)` on the dense sphere.
//!
//! The radial bracket follows the published formula of the book
//! (Hamiltonian and density, "Atomic quantities in reciprocal space"):
//!
//! ```text
//! V_loc(G) = 4 pi / Omega * sum_a exp(-i G.R_a) * B_a(|G|)
//! B_a(0)   = int r^2 (V_loc(r) + Z_v / r) dr
//! B_a(q)   = int r^2 (V_loc(r) + Z_v erf(r) / r) j_0(q r) dr
//!            - Z_v exp(-q^2 / 4) / q^2      (q > 0)
//! ```
//!
//! The regular short-range transform `F_a(q) = int r^2 (V_loc + Z_v erf/r)
//! j_0(qr) dr` is tabulated once per species; the special value `B_a(0)` is
//! stored apart. Values outside the table range are a typed error.

use std::f64::consts::PI;
use std::sync::Arc;

use tenferro_tensor::Complex64;
use tenro_atomdata::bessel::{BesselTransformTable, DEFAULT_Q_SPACING};
use tenro_atomdata::{CubicSpline, Species};
use tenro_crystal::Cell;

use super::{StructureFactors, norm_sq, phase_from_fractional};
use crate::error::PlanewaveError;
use crate::fields::GField;
use crate::sphere::{GSphere, Sphere};

/// Radial transform table of one species for `V_loc(G)`.
///
/// # Radial cutoff
///
/// `VlocTable` integrates over the species' whole radial grid, whereas SIRIUS
/// cuts the local-potential grid at `pseudo_grid_cutoff` (10 bohr by default).
/// For the stored Si datasets this changes `B(0)` by about `7.8e-10` for
/// norm-conserving (`nc`), and by about `6e-4` (`5.9e-4` for `us`, `6.2e-4`
/// for `paw`). The radial cutoff for ultrasoft and PAW energy comparisons is
/// settled before those energies are compared.
#[derive(Clone, Debug)]
pub struct VlocTable {
    short_range: BesselTransformTable,
    zero: f64,
    z_valence: f64,
    q_max: f64,
}

impl VlocTable {
    /// Build the radial table of `species` on `[0, q_max]`.
    ///
    /// `q_max` is the upper end of the table; pass
    /// [`tenro_atomdata::bessel::extended_q_max`] of the cell's maximum `|G|`
    /// to leave the documented room for strain. No extrapolation is done.
    ///
    /// # Errors
    ///
    /// Returns [`PlanewaveError::InvalidQRange`] if `q_max` is not finite and
    /// positive, [`PlanewaveError::InvalidData`] if `species.z_valence` is not
    /// finite, [`PlanewaveError::ShapeMismatch`] if the local potential length
    /// does not match the radial grid, and propagates radial Bessel or spline
    /// errors.
    pub fn new(species: &Species, q_max: f64) -> Result<Self, PlanewaveError> {
        if !q_max.is_finite() || q_max <= 0.0 {
            return Err(PlanewaveError::InvalidQRange { q_max });
        }
        if !species.z_valence.is_finite() {
            return Err(PlanewaveError::InvalidData {
                what: "species valence charge",
            });
        }
        let grid = &species.grid;
        if species.local.radial.len() != grid.len() {
            return Err(PlanewaveError::ShapeMismatch {
                what: "local potential radial values",
                expected: grid.len(),
                actual: species.local.radial.len(),
            });
        }
        let mut short_values = Vec::with_capacity(grid.len());
        let mut zero_values = Vec::with_capacity(grid.len());
        for (&radius, &potential) in grid.r().iter().zip(&species.local.radial) {
            let r2v = radius * radius * potential;
            let zr = species.z_valence * radius;
            zero_values.push(r2v + zr);
            short_values.push(if radius == 0.0 {
                potential + species.z_valence * 2.0 / PI.sqrt()
            } else {
                potential + species.z_valence * tsci_specials::erf(radius) / radius
            });
        }
        let short_range =
            BesselTransformTable::new(grid, &short_values, 0, q_max, DEFAULT_Q_SPACING)?;
        let zero_spline = CubicSpline::new(grid, &zero_values)?;
        let zero = zero_spline.integrate(0)?;
        Ok(Self {
            short_range,
            zero,
            z_valence: species.z_valence,
            q_max,
        })
    }

    /// Upper end of the table range.
    pub fn q_max(&self) -> f64 {
        self.q_max
    }

    /// Special value `B(0) = int r^2 (V_loc(r) + Z_v / r) dr`, without
    /// `4 pi / Omega`.
    pub fn zero_bracket(&self) -> f64 {
        self.zero
    }

    /// Radial bracket `B(q)` without `4 pi / Omega`.
    ///
    /// At `q = 0` this is the special value [`Self::zero_bracket`]. For
    /// `q > 0` it is the regular short-range transform minus the Coulomb
    /// term. A `q` outside `[0, q_max]` is a typed error.
    ///
    /// # Errors
    ///
    /// Returns [`PlanewaveError::InvalidData`] if `q` is negative or not
    /// finite, [`PlanewaveError::QOutOfRange`] if `q > q_max`, and propagates
    /// radial table lookup errors.
    pub fn radial_bracket(&self, q: f64) -> Result<f64, PlanewaveError> {
        if !q.is_finite() || q < 0.0 {
            return Err(PlanewaveError::InvalidData {
                what: "V_loc wave number",
            });
        }
        if q == 0.0 {
            return Ok(self.zero);
        }
        if q > self.q_max {
            return Err(PlanewaveError::QOutOfRange {
                q,
                q_max: self.q_max,
            });
        }
        let transform = self.short_range.value(q)?;
        let q2 = q * q;
        Ok(transform - self.z_valence * (-q2 / 4.0).exp() / q2)
    }
}

/// Sum of `V_loc(G)` over the atoms of a cell on the dense sphere.
#[derive(Clone, Debug)]
pub struct VlocSum {
    tables: Vec<VlocTable>,
    atom_species: Vec<usize>,
    positions: Vec<[f64; 3]>,
    reciprocal: [[f64; 3]; 3],
    omega: f64,
}

impl VlocSum {
    /// Build one radial table per species of the cell.
    ///
    /// `q_max` is the upper end of each per-species table.
    ///
    /// # Errors
    ///
    /// Returns [`PlanewaveError::InvalidAtomSpecies`] if an atom references an
    /// out-of-range species index, and propagates any [`VlocTable::new`]
    /// error.
    pub fn new(cell: &Cell, species: &[Species], q_max: f64) -> Result<Self, PlanewaveError> {
        let mut tables = Vec::with_capacity(species.len());
        for item in species {
            tables.push(VlocTable::new(item, q_max)?);
        }
        let mut atom_species = Vec::with_capacity(cell.atoms().len());
        let mut positions = Vec::with_capacity(cell.atoms().len());
        for (atom, entry) in cell.atoms().iter().enumerate() {
            if entry.species >= species.len() {
                return Err(PlanewaveError::InvalidAtomSpecies {
                    atom,
                    species: entry.species,
                    species_count: species.len(),
                });
            }
            atom_species.push(entry.species);
            positions.push(entry.position);
        }
        Ok(Self {
            tables,
            atom_species,
            positions,
            reciprocal: *cell.reciprocal(),
            omega: cell.volume(),
        })
    }

    /// Per-species radial tables.
    pub fn tables(&self) -> &[VlocTable] {
        &self.tables
    }

    /// Cell volume `Omega`.
    pub fn omega(&self) -> f64 {
        self.omega
    }

    /// Evaluate `V_loc(G)` for every stored G vector of the dense sphere into
    /// `out` (one component).
    ///
    /// The sphere must be a full density sphere and `out` must have the same
    /// sphere and one component. Allocations happen only when the caller
    /// creates the output; this call allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`PlanewaveError::ModeMismatch`] if `sphere` is not
    /// [`GSphere::Full`], [`PlanewaveError::InvalidComponentCount`] if
    /// `out.ncomp() != 1`, [`PlanewaveError::IncompatibleBlocks`] if `out` is
    /// on a different sphere, [`PlanewaveError::QOutOfRange`] if any `|G|`
    /// exceeds the table range, or [`PlanewaveError::InvalidData`] for
    /// non-finite coordinates.
    pub fn evaluate_into(
        &self,
        sphere: &Arc<Sphere>,
        out: &mut GField,
    ) -> Result<(), PlanewaveError> {
        if sphere.mode() != GSphere::Full {
            return Err(PlanewaveError::ModeMismatch {
                expected: GSphere::Full,
                found: sphere.mode(),
            });
        }
        if out.ncomp() != 1 {
            return Err(PlanewaveError::InvalidComponentCount { ncomp: out.ncomp() });
        }
        if out.sphere().as_ref() != sphere.as_ref() {
            return Err(PlanewaveError::IncompatibleBlocks {
                what: "V_loc sphere",
            });
        }
        let prefactor = 4.0 * PI / self.omega;
        let reciprocal = self.reciprocal;
        let data = out.data_mut();
        for (row, &g) in sphere.g_vecs().iter().enumerate() {
            let q_frac = [f64::from(g[0]), f64::from(g[1]), f64::from(g[2])];
            let q_cart = [
                q_frac[0] * reciprocal[0][0]
                    + q_frac[1] * reciprocal[1][0]
                    + q_frac[2] * reciprocal[2][0],
                q_frac[0] * reciprocal[0][1]
                    + q_frac[1] * reciprocal[1][1]
                    + q_frac[2] * reciprocal[2][1],
                q_frac[0] * reciprocal[0][2]
                    + q_frac[1] * reciprocal[1][2]
                    + q_frac[2] * reciprocal[2][2],
            ];
            let q_norm = norm_sq(q_cart).sqrt();
            let mut re = 0.0;
            let mut im = 0.0;
            for atom in 0..self.atom_species.len() {
                let species_index = self.atom_species[atom];
                let bracket = self.tables[species_index].radial_bracket(q_norm)?;
                let phase = phase_from_fractional(self.positions[atom], q_frac)?;
                re += bracket * phase.re;
                im += bracket * phase.im;
            }
            data[row] = Complex64::new(prefactor * re, prefactor * im);
        }
        Ok(())
    }

    /// Convenience wrapper returning a new [`GField`] on `sphere`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`GField::zeros`] and [`Self::evaluate_into`].
    pub fn evaluate(&self, sphere: Arc<Sphere>) -> Result<GField, PlanewaveError> {
        let mut field = GField::zeros(Arc::clone(&sphere), 1)?;
        self.evaluate_into(&sphere, &mut field)?;
        Ok(field)
    }
}

/// Structure factors of the cell's atoms; kept here so callers that only need
/// the sum can inspect them without rebuilding.
impl VlocSum {
    /// Fractional positions used in the atom sum.
    pub fn structure_factors(&self) -> StructureFactors {
        StructureFactors::from_positions(self.positions.iter().copied())
    }
}
