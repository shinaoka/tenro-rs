//! Atom blocks of `D` and `q`: ionic part, overlap charges and the
//! augmentation integral of the local potential.
//!
//! Formulas of the specification book (Hamiltonian and density, `SPEC_VERSION`
//! `f48f8f6a72d37e251842fdb51e85fc624b3d71b4`):
//!
//! ```text
//! Q_ij(G)  = 4 pi sum_L (-i)^l G_ijL Y_L(G) int r^2 Q^l_ij(r) j_l(G r) dr
//! q_ij     = Q_ij(0)
//! D^aug_ij = int V Q^a_ij = sum_G V_G^* Q_ij(G) e^{-i G.R_a}
//! ```
//!
//! The blocks have the layout of [`crate::PlaneWaveOperator::new`]: projector
//! components in dataset order (channel, then real harmonic), spinor axis
//! outside, column-major. The PAW on-site part of `D` is not computed here.

use std::f64::consts::PI;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::Complex64;
use tenro_atomdata::bessel::DEFAULT_Q_SPACING;
use tenro_atomdata::harmonics::{MAX_HARMONIC_L, real_harmonics_into};
use tenro_atomdata::{
    Augmentation, AugmentationTransform, GauntTable, PairRadialFunction, PairTransformError,
    Species,
};
use tenro_crystal::Cell;

use super::{complex_mul, minus_i_pow, norm_sq, phase_from_fractional, species_projector_count};
use crate::error::PlanewaveError;
use crate::fields::GField;
use crate::scalar::WaveScalar;

const HARMONIC_SLOTS: usize = (MAX_HARMONIC_L + 1) * (MAX_HARMONIC_L + 1);

/// G vectors per matrix product of the augmentation integral.
const G_BLOCK: usize = 512;

/// One nonzero term of `Q_ij(G)`: `coeff * F[radial] * Y[harmonic]`, purely
/// real for even `l` and purely imaginary for odd `l`.
struct Term {
    pair: usize,
    radial: usize,
    harmonic: usize,
    coeff: Complex64,
}

/// Augmentation data of one species.
struct SpeciesAugmentation {
    transform: AugmentationTransform,
    n_basis: usize,
    /// Distinct `(channel_i, channel_j, l)` radial transforms.
    radials: Vec<(usize, usize, usize)>,
    terms: Vec<Term>,
    l_max: usize,
    /// Atoms of this species.
    atoms: Vec<usize>,
    /// `q_ij` of the packed pairs `i <= j`, pair `j (j + 1) / 2 + i`.
    q: Vec<f64>,
}

fn packed(i: usize, j: usize) -> usize {
    let (low, high) = if i <= j { (i, j) } else { (j, i) };
    high * (high + 1) / 2 + low
}

fn pair_error(error: PairTransformError) -> PlanewaveError {
    match error {
        PairTransformError::Bessel(error) => error.into(),
        PairTransformError::Harmonic(error) => error.into(),
        _ => PlanewaveError::InvalidData {
            what: "augmentation functions of a species",
        },
    }
}

fn reject_spin_orbit(species: &Species) -> Result<(), PlanewaveError> {
    if species.projectors.iter().any(|channel| channel.j.is_some()) {
        return Err(PlanewaveError::Unsupported {
            what: "atom blocks of j-resolved projectors",
        });
    }
    Ok(())
}

/// `(channel, l, mu)` of each projector component, in block order.
fn components(species: &Species) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    species
        .projectors
        .iter()
        .enumerate()
        .flat_map(|(channel, item)| (0..2 * item.l + 1).map(move |mu| (channel, item.l, mu)))
}

fn species_of<'a>(
    cell: &Cell,
    species: &'a [Species],
    atom: usize,
) -> Result<&'a Species, PlanewaveError> {
    let index = cell.atoms()[atom].species;
    species
        .get(index)
        .ok_or(PlanewaveError::InvalidAtomSpecies {
            atom,
            species: index,
            species_count: species.len(),
        })
}

fn check_spinor(spinor: usize) -> Result<(), PlanewaveError> {
    if spinor == 1 || spinor == 2 {
        Ok(())
    } else {
        Err(PlanewaveError::InvalidData {
            what: "spinor must be 1 or 2",
        })
    }
}

/// Ionic part `D^ion` of the atom blocks: the dataset matrix between radial
/// channels, diagonal in the harmonics and in spin.
///
/// # Errors
///
/// Returns [`PlanewaveError::InvalidAtomSpecies`] for an out-of-range species
/// index, [`PlanewaveError::InvalidData`] for a spinor size other than 1 or 2,
/// and [`PlanewaveError::Unsupported`] for `j`-resolved projectors.
pub fn ionic_d_blocks(
    cell: &Cell,
    species: &[Species],
    spinor: usize,
) -> Result<Vec<Vec<Complex64>>, PlanewaveError> {
    check_spinor(spinor)?;
    (0..cell.atoms().len())
        .map(|atom| {
            let item = species_of(cell, species, atom)?;
            reject_spin_orbit(item)?;
            let n = species_projector_count(item);
            let rows = n * spinor;
            let mut block = vec![Complex64::new(0.0, 0.0); rows * rows];
            for (row, (channel_i, l_i, mu_i)) in components(item).enumerate() {
                for (col, (channel_j, l_j, mu_j)) in components(item).enumerate() {
                    if l_i != l_j || mu_i != mu_j {
                        continue;
                    }
                    let value = item.d_ion.get(channel_i, channel_j);
                    for spin in 0..spinor {
                        block[row + n * spin + rows * (col + n * spin)].re = value;
                    }
                }
            }
            Ok(block)
        })
        .collect()
}

/// `q_ij` and `int V Q_ij` of the ultrasoft and PAW atoms of a cell.
pub struct AugmentationIntegrals {
    reciprocal: [[f64; 3]; 3],
    positions: Vec<[f64; 3]>,
    n_basis: Vec<usize>,
    species: Vec<SpeciesAugmentation>,
    /// Scratch: `V_G^* e^{-i G.R_a}` and `Q_ij(G)` of one G block, and the
    /// integrals `[atom of the species, pair]`.
    phased: Vec<Complex64>,
    q_block: Vec<Complex64>,
    sums: Vec<Complex64>,
    radial: Vec<f64>,
}

impl AugmentationIntegrals {
    /// Tabulate the augmentation functions of `species` up to `q_max`.
    ///
    /// Pass [`tenro_atomdata::bessel::extended_q_max`] of the largest `|G|` of
    /// the dense sphere. Species without augmentation have no blocks.
    ///
    /// # Errors
    ///
    /// Returns typed errors for an out-of-range species index, `j`-resolved
    /// projectors with augmentation, angular momenta above the harmonic range,
    /// and radial transform failures.
    pub fn new(cell: &Cell, species: &[Species], q_max: f64) -> Result<Self, PlanewaveError> {
        let n_atoms = cell.atoms().len();
        let mut n_basis = Vec::with_capacity(n_atoms);
        for atom in 0..n_atoms {
            n_basis.push(species_projector_count(species_of(cell, species, atom)?));
        }
        let mut tables = Vec::new();
        for (index, item) in species.iter().enumerate() {
            let atoms: Vec<usize> = (0..n_atoms)
                .filter(|&atom| cell.atoms()[atom].species == index)
                .collect();
            if let Some(augmentation) = &item.augmentation
                && !atoms.is_empty()
            {
                tables.push(SpeciesAugmentation::new(item, augmentation, atoms, q_max)?);
            }
        }
        Ok(Self {
            reciprocal: *cell.reciprocal(),
            positions: cell.atoms().iter().map(|atom| atom.position).collect(),
            n_basis,
            species: tables,
            phased: Vec::new(),
            q_block: Vec::new(),
            sums: Vec::new(),
            radial: Vec::new(),
        })
    }

    /// Whether no atom has augmentation, so that `S = 1`.
    pub fn is_empty(&self) -> bool {
        self.species.is_empty()
    }

    /// Overlap blocks `q_ij` of all atoms for
    /// [`crate::PlaneWaveOperator::set_overlap`]; zero for atoms without
    /// augmentation.
    ///
    /// # Errors
    ///
    /// Returns [`PlanewaveError::InvalidData`] for a spinor size other than 1
    /// or 2.
    pub fn overlap_blocks(&self, spinor: usize) -> Result<Vec<Vec<Complex64>>, PlanewaveError> {
        check_spinor(spinor)?;
        let mut blocks: Vec<Vec<Complex64>> = self
            .n_basis
            .iter()
            .map(|&n| vec![Complex64::new(0.0, 0.0); n * spinor * n * spinor])
            .collect();
        for item in &self.species {
            let n = item.n_basis;
            let rows = n * spinor;
            for &atom in &item.atoms {
                for j in 0..n {
                    for i in 0..n {
                        for spin in 0..spinor {
                            blocks[atom][i + n * spin + rows * (j + n * spin)].re =
                                item.q[packed(i, j)];
                        }
                    }
                }
            }
        }
        Ok(blocks)
    }

    /// Add `int V Q^a_ij` of the dense-grid potential `v` to `d_blocks`.
    ///
    /// `v` holds `V_G = (1/N) sum_r V(r) e^{-i G.r}` with the components of
    /// [`crate::WavefunctionFft::apply_local`]. With `spinor = 1` the blocks are
    /// `n_atoms` per component (spin up, then spin down). With `spinor = 2`
    /// there are `n_atoms` blocks; four components `(v_0, v_x, v_y, v_z)` give
    /// `D = D_0 + D_x sigma_x + D_y sigma_y + D_z sigma_z`.
    ///
    /// The sum runs over the whole sphere of `v` on the calling rank; the dense
    /// grid is serial in this step. After the first call nothing is allocated.
    ///
    /// # Errors
    ///
    /// Returns typed errors for a wrong component count, block count or block
    /// size, a `|G|` above the table range, and tensor failures. `d_blocks` may
    /// then be partly updated.
    pub fn add_potential_integrals(
        &mut self,
        engine: &mut CpuEngine,
        v: &GField,
        spinor: usize,
        d_blocks: &mut [Vec<Complex64>],
    ) -> Result<(), PlanewaveError> {
        check_spinor(spinor)?;
        let ncomp = v.ncomp();
        if !matches!((spinor, ncomp), (1, 1 | 2) | (2, 1 | 4)) {
            return Err(PlanewaveError::InvalidComponentCount { ncomp });
        }
        let n_atoms = self.n_basis.len();
        let expected = if spinor == 1 {
            n_atoms * ncomp
        } else {
            n_atoms
        };
        if d_blocks.len() != expected {
            return Err(PlanewaveError::ShapeMismatch {
                what: "D block count",
                expected,
                actual: d_blocks.len(),
            });
        }
        for (index, block) in d_blocks.iter().enumerate() {
            let rows = self.n_basis[index % n_atoms] * spinor;
            if block.len() != rows * rows {
                return Err(PlanewaveError::ShapeMismatch {
                    what: "D block length",
                    expected: rows * rows,
                    actual: block.len(),
                });
            }
        }
        for index in 0..self.species.len() {
            for comp in 0..ncomp {
                self.integrate(engine, v, index, comp)?;
                let item = &self.species[index];
                let n = item.n_basis;
                let rows = n * spinor;
                let n_species = item.atoms.len();
                for (position, &atom) in item.atoms.iter().enumerate() {
                    let block = if spinor == 1 {
                        &mut d_blocks[atom + n_atoms * comp]
                    } else {
                        &mut d_blocks[atom]
                    };
                    for j in 0..n {
                        for i in 0..n {
                            // The integral of a real potential is real.
                            let value = self.sums[position + n_species * packed(i, j)].re;
                            let mut add = |row_spin: usize, col_spin: usize, factor: Complex64| {
                                let entry =
                                    &mut block[i + n * row_spin + rows * (j + n * col_spin)];
                                *entry += factor * value;
                            };
                            let one = Complex64::new(1.0, 0.0);
                            let i_unit = Complex64::new(0.0, 1.0);
                            match (spinor, comp) {
                                (1, _) => add(0, 0, one),
                                (_, 0) => {
                                    add(0, 0, one);
                                    add(1, 1, one);
                                }
                                (_, 1) => {
                                    add(0, 1, one);
                                    add(1, 0, one);
                                }
                                (_, 2) => {
                                    add(0, 1, -i_unit);
                                    add(1, 0, i_unit);
                                }
                                _ => {
                                    add(0, 0, one);
                                    add(1, 1, -one);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// `sums[atom of species, pair] = sum_G w_G V_G^* e^{-i G.R_a} Q_pair(G)`.
    /// Its real part is the integral on a full and on a half sphere.
    fn integrate(
        &mut self,
        engine: &mut CpuEngine,
        v: &GField,
        species: usize,
        comp: usize,
    ) -> Result<(), PlanewaveError> {
        let Self {
            reciprocal,
            positions,
            species: tables,
            phased,
            q_block,
            sums,
            radial,
            ..
        } = self;
        let item = &tables[species];
        let n_atoms = item.atoms.len();
        let n_pairs = item.q.len();
        let zero = Complex64::new(0.0, 0.0);
        phased.resize(G_BLOCK * n_atoms, zero);
        q_block.resize(G_BLOCK * n_pairs, zero);
        sums.clear();
        sums.resize(n_atoms * n_pairs, zero);
        let sphere = v.sphere();
        let g_vecs = sphere.g_vecs();
        let weights = sphere.weights();
        let values = &v.data_slice()[g_vecs.len() * comp..][..g_vecs.len()];
        for start in (0..g_vecs.len()).step_by(G_BLOCK) {
            let count = G_BLOCK.min(g_vecs.len() - start);
            q_block.fill(zero);
            for row in 0..count {
                let g = g_vecs[start + row];
                let frac = [f64::from(g[0]), f64::from(g[1]), f64::from(g[2])];
                let value = values[start + row];
                let weight = weights[start + row];
                let factor = Complex64::new(weight * value.re, -weight * value.im);
                for (column, &atom) in item.atoms.iter().enumerate() {
                    let phase = phase_from_fractional(positions[atom], frac)?;
                    phased[row + G_BLOCK * column] = complex_mul(factor, phase);
                }
                let cart = std::array::from_fn(|axis| {
                    frac[0] * reciprocal[0][axis]
                        + frac[1] * reciprocal[1][axis]
                        + frac[2] * reciprocal[2][axis]
                });
                item.evaluate(cart, radial, |pair, value| {
                    q_block[row + G_BLOCK * pair] += value;
                })?;
            }
            f64::gemm_into(
                engine,
                [count, n_atoms],
                [1, G_BLOCK as isize],
                0,
                phased,
                [count, n_pairs],
                [1, G_BLOCK as isize],
                0,
                q_block,
                [n_atoms, n_pairs],
                [1, n_atoms as isize],
                0,
                sums,
                0,
                0,
                false,
                true,
            )?;
        }
        Ok(())
    }
}

impl SpeciesAugmentation {
    fn new(
        species: &Species,
        augmentation: &Augmentation,
        atoms: Vec<usize>,
        q_max: f64,
    ) -> Result<Self, PlanewaveError> {
        reject_spin_orbit(species)?;
        let channel_l: Vec<usize> = species.projectors.iter().map(|item| item.l).collect();
        let l_proj = channel_l.iter().copied().max().unwrap_or(0);
        let l_max = 2 * l_proj;
        if l_max > MAX_HARMONIC_L {
            return Err(PlanewaveError::InvalidData {
                what: "augmentation angular momentum above the supported maximum",
            });
        }
        // Shape functions are pair functions Delta_ijl g_l(r).
        let shaped: Vec<PairRadialFunction>;
        let functions = match augmentation {
            Augmentation::Pairwise { q_ijl, .. } => q_ijl,
            Augmentation::Shape { g_l, delta_ijl, .. } => {
                shaped = delta_ijl
                    .iter()
                    .map(|delta| {
                        let shape = g_l.get(delta.l).ok_or(PlanewaveError::InvalidData {
                            what: "augmentation shape function",
                        })?;
                        Ok(PairRadialFunction {
                            channel_i: delta.channel_i,
                            channel_j: delta.channel_j,
                            l: delta.l,
                            values: shape.iter().map(|value| delta.value * value).collect(),
                        })
                    })
                    .collect::<Result<_, PlanewaveError>>()?;
                &shaped
            }
        };
        let transform = AugmentationTransform::from_pair_functions(
            &species.grid,
            &channel_l,
            functions,
            q_max,
            DEFAULT_Q_SPACING,
        )
        .map_err(pair_error)?;
        let gaunt = GauntTable::new(l_proj, l_proj).map_err(|error| pair_error(error.into()))?;

        let basis: Vec<(usize, usize, usize)> = components(species).collect();
        let n_basis = basis.len();
        let mut radials: Vec<(usize, usize, usize)> = Vec::new();
        let mut terms = Vec::new();
        let mut q = vec![0.0; n_basis * (n_basis + 1) / 2];
        for (j, &(channel_j, l_j, mu_j)) in basis.iter().enumerate() {
            for (i, &(channel_i, l_i, mu_i)) in basis.iter().enumerate().take(j + 1) {
                let pair = packed(i, j);
                if l_i == l_j && mu_i == mu_j {
                    q[pair] = transform
                        .monopole_moment(channel_i, channel_j)
                        .map_err(pair_error)?;
                }
                let blocks = gaunt
                    .l_blocks(l_i, l_j)
                    .map_err(|error| pair_error(error.into()))?;
                for (l, entries) in blocks {
                    for entry in entries {
                        if entry.mu1 != mu_i || entry.mu2 != mu_j {
                            continue;
                        }
                        let key = (channel_i, channel_j, *l);
                        let radial = radials.iter().position(|item| *item == key);
                        let radial = radial.unwrap_or_else(|| {
                            radials.push(key);
                            radials.len() - 1
                        });
                        terms.push(Term {
                            pair,
                            radial,
                            harmonic: l * l + entry.lambda,
                            coeff: minus_i_pow(*l) * (4.0 * PI * entry.coeff),
                        });
                    }
                }
            }
        }
        Ok(Self {
            transform,
            n_basis,
            radials,
            terms,
            l_max,
            atoms,
            q,
        })
    }

    /// Add the terms of `Q_pair(G)` through `add(pair, value)`.
    fn evaluate(
        &self,
        g: [f64; 3],
        radial: &mut Vec<f64>,
        mut add: impl FnMut(usize, Complex64),
    ) -> Result<(), PlanewaveError> {
        let norm = norm_sq(g).sqrt();
        if norm == 0.0 {
            for (pair, &value) in self.q.iter().enumerate() {
                add(pair, Complex64::new(value, 0.0));
            }
            return Ok(());
        }
        let mut harmonics = [0.0f64; HARMONIC_SLOTS];
        for l in 0..=self.l_max {
            real_harmonics_into(l, g, &mut harmonics[l * l..(l + 1) * (l + 1)])?;
        }
        radial.clear();
        for &(channel_i, channel_j, l) in &self.radials {
            radial.push(
                self.transform
                    .radial_value(channel_i, channel_j, l, norm)
                    .map_err(pair_error)?,
            );
        }
        for term in &self.terms {
            add(
                term.pair,
                term.coeff * (radial[term.radial] * harmonics[term.harmonic]),
            );
        }
        Ok(())
    }
}
