//! Stored projector blocks in chunks of atom ranges.
//!
//! Each chunk holds `<G+k|beta>` for the atoms of a contiguous atom range and
//! all k/spin slots of the table. The data shape is
//! `[G_local_max, projector, slot]` in column-major order; the first `n_g`
//! rows of a slot are valid and the remaining rows are padding. Global G
//! indices come from the explicit [`GMap`], and every rank in a process row
//! (same `rank_g`, different `rank_b`) holds the same read-only projector rows.

use std::collections::BTreeMap;
use std::sync::Arc;

use tenferro_tensor::Complex64;
use tenro_atomdata::Species;
use tenro_atomdata::bessel::{BesselTransformTable, DEFAULT_Q_SPACING};
use tenro_atomdata::harmonics::{MAX_HARMONIC_L, real_harmonics_into};
use tenro_crystal::Cell;

use super::{complex_mul, minus_i_pow, norm_sq, phase_from_fractional, species_projector_count};
use crate::comm::ProcessGrid;
use crate::error::PlanewaveError;
use crate::sphere::{GMap, GSphere, KsId, Sphere};

const HARMONIC_SLOTS: usize = (MAX_HARMONIC_L + 1) * (MAX_HARMONIC_L + 1);

/// One chunk of projector values for an atom range.
///
/// The tensor is `[g_max, n_projectors, n_slots]` column-major. For a single
/// k/spin slot this is the book's `[G_local, projector]` block. Rows at or
/// beyond `n_g[slot]` are padding and must not be read.
#[derive(Clone, Debug)]
pub struct ProjectorChunk {
    atom_start: usize,
    atom_count: usize,
    atom_basis: Vec<usize>,
    slots: Vec<KsId>,
    n_g: Vec<usize>,
    g_owner: Arc<GMap>,
    g_max: usize,
    n_projectors: usize,
    data: Vec<Complex64>,
}

impl ProjectorChunk {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        atom_start: usize,
        atom_basis: Vec<usize>,
        slots: Vec<KsId>,
        n_g: Vec<usize>,
        g_owner: Arc<GMap>,
        g_max: usize,
        n_projectors: usize,
        data: Vec<Complex64>,
    ) -> Self {
        Self {
            atom_start,
            atom_count: atom_basis.len(),
            atom_basis,
            slots,
            n_g,
            g_owner,
            g_max,
            n_projectors,
            data,
        }
    }

    /// First atom index of the chunk.
    pub fn atom_start(&self) -> usize {
        self.atom_start
    }

    /// Number of atoms in the chunk.
    pub fn atom_count(&self) -> usize {
        self.atom_count
    }

    /// Projector column count of each atom in the chunk, in atom order.
    pub fn atom_basis(&self) -> &[usize] {
        &self.atom_basis
    }

    /// Slots carried by the chunk.
    pub fn slots(&self) -> &[KsId] {
        &self.slots
    }

    /// Valid local G rows per slot.
    pub fn n_g(&self) -> &[usize] {
        &self.n_g
    }

    /// Valid local G rows of one slot.
    ///
    /// # Errors
    ///
    /// Returns [`PlanewaveError::InvalidSlot`] for an out-of-range slot.
    pub fn valid_rows(&self, slot: usize) -> Result<usize, PlanewaveError> {
        self.n_g
            .get(slot)
            .copied()
            .ok_or(PlanewaveError::InvalidSlot {
                slot,
                slots: self.n_g.len(),
            })
    }

    /// Explicit global G indices of the valid rows of one slot.
    ///
    /// # Errors
    ///
    /// Returns [`PlanewaveError::InvalidSlot`] or [`PlanewaveError::MissingKsId`].
    pub fn global_g(&self, slot: usize) -> Result<&[usize], PlanewaveError> {
        let id = *self.slots.get(slot).ok_or(PlanewaveError::InvalidSlot {
            slot,
            slots: self.slots.len(),
        })?;
        self.g_owner.local_slot(id)
    }

    /// Tensor shape `[G_local_max, projector, slot]`.
    pub fn shape(&self) -> [usize; 3] {
        [self.g_max, self.n_projectors, self.slots.len()]
    }

    /// Padded G extent (`shape[0]`).
    pub fn g_max(&self) -> usize {
        self.g_max
    }

    /// Number of projector columns in this chunk.
    pub fn n_projectors(&self) -> usize {
        self.n_projectors
    }

    /// Number of slots.
    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    /// Flat data slice of the whole chunk.
    pub fn data_slice(&self) -> &[Complex64] {
        &self.data
    }

    /// Data of one slot, laid out `[g_max, n_projectors]` column-major.
    ///
    /// Element `(row, projector)` is at `row + g_max * projector`.
    ///
    /// # Errors
    ///
    /// Returns [`PlanewaveError::InvalidSlot`] for an out-of-range slot.
    pub fn slot_slice(&self, slot: usize) -> Result<&[Complex64], PlanewaveError> {
        let n_slots = self.slots.len();
        if slot >= n_slots {
            return Err(PlanewaveError::InvalidSlot {
                slot,
                slots: n_slots,
            });
        }
        let stride = self
            .g_max
            .checked_mul(self.n_projectors)
            .ok_or(PlanewaveError::BoxOverflow)?;
        let start = slot
            .checked_mul(stride)
            .ok_or(PlanewaveError::BoxOverflow)?;
        Ok(&self.data[start..start + stride])
    }

    /// One projector value `(slot, row, projector)`.
    ///
    /// # Errors
    ///
    /// Returns a typed error for an out-of-range index.
    pub fn value(
        &self,
        slot: usize,
        row: usize,
        projector: usize,
    ) -> Result<Complex64, PlanewaveError> {
        let n_slots = self.slots.len();
        if slot >= n_slots {
            return Err(PlanewaveError::InvalidSlot {
                slot,
                slots: n_slots,
            });
        }
        if row >= self.n_g[slot] {
            return Err(PlanewaveError::ShapeMismatch {
                what: "projector valid G rows",
                expected: self.n_g[slot],
                actual: row + 1,
            });
        }
        if projector >= self.n_projectors {
            return Err(PlanewaveError::ShapeMismatch {
                what: "projector column",
                expected: self.n_projectors,
                actual: projector + 1,
            });
        }
        let stride = self
            .g_max
            .checked_mul(self.n_projectors)
            .ok_or(PlanewaveError::BoxOverflow)?;
        Ok(self.data[slot * stride + row + self.g_max * projector])
    }
}

/// One interface delivering projector chunks by atom ranges.
///
/// The returned chunk borrows the source, so the caller returns it before
/// asking for the next chunk. Stored and generated chunks have the same type
/// and the caller cannot tell which one it received.
pub trait ProjectorChunkSource {
    /// Next chunk, or `None` after the last one.
    ///
    /// # Errors
    ///
    /// Returns a [`PlanewaveError`] if a chunk cannot be produced (for example
    /// when a generated source fails to evaluate radial tables or allocate
    /// within its budget).
    fn next_chunk(&mut self) -> Result<Option<&ProjectorChunk>, PlanewaveError>;

    /// Start again from the first chunk.
    fn reset(&mut self);
}

/// Chunk source over the stored chunks of a [`ProjectorTable`].
#[derive(Debug)]
pub struct StoredProjectorChunks<'a> {
    chunks: &'a [ProjectorChunk],
    next: usize,
}

impl ProjectorChunkSource for StoredProjectorChunks<'_> {
    fn next_chunk(&mut self) -> Result<Option<&ProjectorChunk>, PlanewaveError> {
        let chunk = self.chunks.get(self.next);
        if chunk.is_some() {
            self.next += 1;
        }
        Ok(chunk)
    }

    fn reset(&mut self) {
        self.next = 0;
    }
}

/// Stored projector tables of a cell for a set of k/spin slots.
///
/// Constructed once for a cell, a set of slots/spheres and their explicit
/// [`GMap`]. The table is read-only and is identical on all ranks of a process
/// row. Its radial tables have their own range `[0, q_max]` and never
/// extrapolate.
#[derive(Clone, Debug)]
pub struct ProjectorTable {
    grid: Arc<ProcessGrid>,
    g_owner: Arc<GMap>,
    slots: Vec<KsId>,
    q_max: f64,
    chunks: Vec<ProjectorChunk>,
}

impl ProjectorTable {
    /// Build the stored projector chunks.
    ///
    /// `q_max` is the upper end of the radial transform tables; pass
    /// [`tenro_atomdata::bessel::extended_q_max`] of the cell's maximum
    /// `|k + G|` to leave the documented room for strain. A value of `|k + G|`
    /// above `q_max` is a typed error, never an extrapolation.
    ///
    /// Chunks split the cell atoms into contiguous ranges of
    /// `atom_chunk_size` atoms. Within an atom, columns follow the species
    /// projector channels in dataset order and, for each channel, the real
    /// harmonics in the book's order (`S_{l,mu}`).
    ///
    /// # Errors
    ///
    /// Returns [`PlanewaveError::InvalidBlockSize`] if `atom_chunk_size == 0`,
    /// [`PlanewaveError::InvalidQRange`] if `q_max` is not finite and
    /// positive, [`PlanewaveError::IncompatibleBlocks`],
    /// [`PlanewaveError::MissingKsId`], or [`PlanewaveError::ShapeMismatch`]
    /// if `g_owner`, `grid`, and `spheres` disagree,
    /// [`PlanewaveError::Unsupported`] for `GSphere::RealGamma`,
    /// [`PlanewaveError::InvalidAtomSpecies`] for an out-of-range species
    /// index, [`PlanewaveError::QOutOfRange`] if any `|k + G|` exceeds
    /// `q_max`, [`PlanewaveError::InvalidData`] or
    /// [`PlanewaveError::BoxOverflow`] for invalid indices or sizes, and
    /// propagates radial Bessel or spherical-harmonic errors.
    pub fn new(
        cell: &Cell,
        species: &[Species],
        grid: Arc<ProcessGrid>,
        g_owner: Arc<GMap>,
        spheres: &[(KsId, Arc<Sphere>)],
        atom_chunk_size: usize,
        q_max: f64,
    ) -> Result<Self, PlanewaveError> {
        if atom_chunk_size == 0 {
            return Err(PlanewaveError::InvalidBlockSize { block_size: 0 });
        }
        if !q_max.is_finite() || q_max <= 0.0 {
            return Err(PlanewaveError::InvalidQRange { q_max });
        }
        if g_owner.pg() != grid.pg() || g_owner.rank_g() != grid.rank_g() {
            return Err(PlanewaveError::IncompatibleBlocks { what: "GMap grid" });
        }
        let mut sphere_map = BTreeMap::new();
        for (id, sphere) in spheres {
            if sphere_map.insert(*id, Arc::clone(sphere)).is_some() {
                return Err(PlanewaveError::InvalidData {
                    what: "duplicate Sphere for a projector slot",
                });
            }
        }
        if sphere_map.len() != g_owner.n_slots() {
            return Err(PlanewaveError::IncompatibleBlocks {
                what: "projector slots and GMap",
            });
        }
        for id in g_owner.slots() {
            let sphere = sphere_map
                .get(id)
                .ok_or(PlanewaveError::MissingKsId { id: *id })?;
            if sphere.mode() != GSphere::Full {
                return Err(PlanewaveError::Unsupported {
                    what: "projectors on the half sphere at Gamma (step 2b.2)",
                });
            }
            let owned = g_owner.owner_slot(*id)?.len();
            if sphere.len() != owned {
                return Err(PlanewaveError::ShapeMismatch {
                    what: "projector sphere and GMap owner table",
                    expected: owned,
                    actual: sphere.len(),
                });
            }
        }
        for (atom, entry) in cell.atoms().iter().enumerate() {
            if entry.species >= species.len() {
                return Err(PlanewaveError::InvalidAtomSpecies {
                    atom,
                    species: entry.species,
                    species_count: species.len(),
                });
            }
        }

        let mut max_l = 0usize;
        for item in species {
            for channel in &item.projectors {
                if channel.l > MAX_HARMONIC_L {
                    return Err(PlanewaveError::InvalidData {
                        what: "projector angular momentum above the supported maximum",
                    });
                }
                max_l = max_l.max(channel.l);
            }
        }
        let mut channel_tables: Vec<Vec<BesselTransformTable>> = Vec::with_capacity(species.len());
        for item in species {
            let mut tables = Vec::with_capacity(item.projectors.len());
            for channel in &item.projectors {
                tables.push(BesselTransformTable::new(
                    &item.grid,
                    &channel.radial,
                    channel.l,
                    q_max,
                    DEFAULT_Q_SPACING,
                )?);
            }
            channel_tables.push(tables);
        }

        let atom_basis: Vec<usize> = cell
            .atoms()
            .iter()
            .map(|entry| species_projector_count(&species[entry.species]))
            .collect();
        let reciprocal = *cell.reciprocal();
        let volume = cell.volume();
        let prefactor = 4.0 * std::f64::consts::PI / volume.sqrt();
        let slots = g_owner.slots().to_vec();
        let n_slots = slots.len();

        let mut chunks = Vec::new();
        let mut atom_start = 0usize;
        while atom_start < cell.atoms().len() {
            let atom_end = (atom_start + atom_chunk_size).min(cell.atoms().len());
            let atom_basis_chunk = atom_basis[atom_start..atom_end].to_vec();
            let n_projectors: usize = atom_basis_chunk.iter().sum();

            let mut n_g = Vec::with_capacity(n_slots);
            for id in &slots {
                n_g.push(g_owner.local_slot(*id)?.len());
            }
            let g_max = n_g.iter().copied().max().unwrap_or(0);
            let total = g_max
                .checked_mul(n_projectors)
                .and_then(|value| value.checked_mul(n_slots))
                .ok_or(PlanewaveError::BoxOverflow)?;
            let mut data = vec![Complex64::new(0.0, 0.0); total];
            let stride = g_max
                .checked_mul(n_projectors)
                .ok_or(PlanewaveError::BoxOverflow)?;

            let mut harmonics = [0.0f64; HARMONIC_SLOTS];
            for (slot, id) in slots.iter().enumerate() {
                let sphere = sphere_map
                    .get(id)
                    .ok_or(PlanewaveError::MissingKsId { id: *id })?;
                let k_frac = sphere.k_frac();
                let g_local = g_owner.local_slot(*id)?;
                for (row, &global_g) in g_local.iter().enumerate() {
                    let g_miller = sphere.g_vecs().get(global_g).copied().ok_or(
                        PlanewaveError::InvalidData {
                            what: "projector global G index",
                        },
                    )?;
                    let q_frac = [
                        k_frac[0] + f64::from(g_miller[0]),
                        k_frac[1] + f64::from(g_miller[1]),
                        k_frac[2] + f64::from(g_miller[2]),
                    ];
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
                    if !q_norm.is_finite() {
                        return Err(PlanewaveError::InvalidData {
                            what: "projector wave number",
                        });
                    }
                    if q_norm > q_max {
                        return Err(PlanewaveError::QOutOfRange { q: q_norm, q_max });
                    }
                    if q_norm == 0.0 {
                        harmonics.fill(0.0);
                        harmonics[0] = 1.0 / (4.0 * std::f64::consts::PI).sqrt();
                    } else {
                        for l in 0..=max_l {
                            let offset = l * l;
                            real_harmonics_into(
                                l,
                                q_cart,
                                &mut harmonics[offset..offset + 2 * l + 1],
                            )?;
                        }
                    }

                    let mut column = 0usize;
                    for atom in &cell.atoms()[atom_start..atom_end] {
                        let species_index = atom.species;
                        let phase = phase_from_fractional(atom.position, q_frac)?;
                        let tables = &channel_tables[species_index];
                        let item = &species[species_index];
                        for (channel_index, channel) in item.projectors.iter().enumerate() {
                            let radial = tables[channel_index].value(q_norm)?;
                            let l = channel.l;
                            let angular = &harmonics[l * l..l * l + 2 * l + 1];
                            let angular_factor = prefactor * radial;
                            let phase_factor = minus_i_pow(l);
                            for &harmonic in angular {
                                let amplitude = angular_factor * harmonic;
                                let value = complex_mul(
                                    phase_factor,
                                    complex_mul(phase, Complex64::new(amplitude, 0.0)),
                                );
                                data[slot * stride + row + g_max * column] = value;
                                column += 1;
                            }
                        }
                    }
                    debug_assert_eq!(column, n_projectors);
                }
            }

            chunks.push(ProjectorChunk::from_parts(
                atom_start,
                atom_basis_chunk,
                slots.clone(),
                n_g,
                Arc::clone(&g_owner),
                g_max,
                n_projectors,
                data,
            ));
            atom_start = atom_end;
        }

        Ok(Self {
            grid,
            g_owner,
            slots,
            q_max,
            chunks,
        })
    }

    /// Process grid of the k group.
    pub fn grid(&self) -> &Arc<ProcessGrid> {
        &self.grid
    }

    /// Explicit G ownership map.
    pub fn g_owner(&self) -> &Arc<GMap> {
        &self.g_owner
    }

    /// Slots of the table.
    pub fn slots(&self) -> &[KsId] {
        &self.slots
    }

    /// Upper end of the radial transform table range.
    pub fn q_max(&self) -> f64 {
        self.q_max
    }

    /// Number of stored chunks.
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Stored chunks in atom-range order.
    pub fn chunks(&self) -> StoredProjectorChunks<'_> {
        StoredProjectorChunks {
            chunks: &self.chunks,
            next: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenro_atomdata::synthetic;
    use tenro_crystal::{Atom, Cell};

    fn consume(source: &mut dyn ProjectorChunkSource) -> f64 {
        let mut sum = 0.0;
        while let Some(chunk) = source.next_chunk().unwrap() {
            for slot in 0..chunk.n_slots() {
                let valid = chunk.valid_rows(slot).unwrap();
                let slice = chunk.slot_slice(slot).unwrap();
                let g_max = chunk.g_max();
                for row in 0..valid {
                    for projector in 0..chunk.n_projectors() {
                        let value = slice[row + g_max * projector];
                        sum += value.re + value.im;
                    }
                }
            }
        }
        sum
    }

    struct GeneratedChunks {
        chunk: ProjectorChunk,
        done: bool,
    }

    impl ProjectorChunkSource for GeneratedChunks {
        fn next_chunk(&mut self) -> Result<Option<&ProjectorChunk>, PlanewaveError> {
            if self.done {
                Ok(None)
            } else {
                self.done = true;
                Ok(Some(&self.chunk))
            }
        }

        fn reset(&mut self) {
            self.done = false;
        }
    }

    #[test]
    fn padding_rows_with_nan_do_not_change_consumer_results() {
        let cell = Cell::new(
            [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            vec![Atom::new([0.0, 0.0, 0.0], 0).unwrap()],
        )
        .unwrap();
        let sphere = Arc::new(Sphere::new([0.1, -0.2, 0.3], 1.0, GSphere::Full, &cell).unwrap());
        let grid = ProcessGrid::serial();
        let id = KsId { k: 0, spin: 0 };
        let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&sphere))], &grid).unwrap());
        let valid = g_map.local_slot(id).unwrap().len();
        let g_max = valid + 2;
        let mut clean = vec![Complex64::new(0.0, 0.0); g_max];
        let mut poisoned = vec![Complex64::new(0.0, 0.0); g_max];
        for row in 0..valid {
            let value = Complex64::new(row as f64 + 1.0, -0.5 * row as f64);
            clean[row] = value;
            poisoned[row] = value;
        }
        for value in poisoned.iter_mut().skip(valid).take(g_max - valid) {
            *value = Complex64::new(f64::NAN, f64::NAN);
        }
        let clean_chunk = ProjectorChunk::from_parts(
            0,
            vec![1],
            vec![id],
            vec![valid],
            Arc::clone(&g_map),
            g_max,
            1,
            clean,
        );
        let poisoned_chunk = ProjectorChunk::from_parts(
            0,
            vec![1],
            vec![id],
            vec![valid],
            Arc::clone(&g_map),
            g_max,
            1,
            poisoned,
        );
        let mut clean_source = GeneratedChunks {
            chunk: clean_chunk,
            done: false,
        };
        let mut poisoned_source = GeneratedChunks {
            chunk: poisoned_chunk,
            done: false,
        };
        let expected = consume(&mut clean_source);
        let actual = consume(&mut poisoned_source);
        assert_eq!(actual, expected);
        assert!(actual.is_finite());
    }

    #[test]
    fn stored_and_generated_sources_are_indistinguishable() {
        let species = synthetic::norm_conserving().unwrap();
        let cell = Cell::new(
            [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            vec![Atom::new([0.0, 0.0, 0.0], 0).unwrap()],
        )
        .unwrap();
        let grid = ProcessGrid::serial();
        let id = KsId { k: 0, spin: 0 };
        let sphere = Arc::new(Sphere::new([0.1, -0.2, 0.3], 1.0, GSphere::Full, &cell).unwrap());
        let entries = vec![(id, Arc::clone(&sphere))];
        let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
        let table = ProjectorTable::new(
            &cell,
            std::slice::from_ref(&species),
            Arc::clone(&grid),
            g_map,
            &entries,
            1,
            2.0,
        )
        .unwrap();
        let stored_value = consume(&mut table.chunks());
        let mut stored = table.chunks();
        let first = stored.next_chunk().unwrap().unwrap().clone();
        let mut generated = GeneratedChunks {
            chunk: first,
            done: false,
        };
        let generated_value = consume(&mut generated);
        assert_eq!(stored_value, generated_value);
        assert_eq!(stored_value, consume(&mut table.chunks()));
    }
}
