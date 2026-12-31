//! G and k+G spheres, FFT boxes, ownership maps and wavefunction blocks.

use std::collections::BTreeMap;
use std::sync::Arc;

use tenferro_tensor::{Complex, TypedTensor};
use tenro_crystal::Cell;

use crate::comm::ProcessGrid;
use crate::error::PlanewaveError;
use crate::scalar::WaveScalar;

/// Identity of one k point and spin slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KsId {
    /// k-point index.
    pub k: usize,
    /// Spin index.
    pub spin: usize,
}

/// Sphere storage mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GSphere {
    /// Full complex sphere.
    Full,
    /// Real Γ half sphere: one of each ±G pair and G = 0 once.
    RealGamma,
}

/// Three-dimensional column-major FFT box `[n0, n1, n2]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FftBox {
    dims: [usize; 3],
}

impl FftBox {
    /// Build a box; every extent must be at least 2.
    pub fn new(dims: [usize; 3]) -> Result<Self, PlanewaveError> {
        for (axis, &len) in dims.iter().enumerate() {
            if len < 2 {
                return Err(PlanewaveError::InvalidBoxDim { axis, len });
            }
        }
        let mut len = 1usize;
        for &extent in &dims {
            len = len.checked_mul(extent).ok_or(PlanewaveError::BoxOverflow)?;
        }
        Ok(Self { dims })
    }

    /// Box extents `[n0, n1, n2]`.
    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// Number of grid points `n0 * n1 * n2`.
    pub fn len(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    /// Whether the box is empty (never for a valid box).
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Wrapped index of `[i0, i1, i2]` on each axis.
    pub fn wrap_axes(&self, index: [i32; 3]) -> [usize; 3] {
        [
            index[0].rem_euclid(self.dims[0] as i32) as usize,
            index[1].rem_euclid(self.dims[1] as i32) as usize,
            index[2].rem_euclid(self.dims[2] as i32) as usize,
        ]
    }

    /// Flat column-major index of `[i0, i1, i2]` wrapped into the box.
    pub fn wrap_index(&self, index: [i32; 3]) -> usize {
        let [i0, i1, i2] = self.wrap_axes(index);
        i0 + self.dims[0] * (i1 + self.dims[1] * i2)
    }

    /// Whether a wrapped index lies on a Nyquist plane of any axis.
    pub fn hits_nyquist(&self, index: [i32; 3]) -> bool {
        let [i0, i1, i2] = self.wrap_axes(index);
        let wrapped = [i0, i1, i2];
        wrapped
            .iter()
            .zip(self.dims.iter())
            .any(|(&i, &n)| n % 2 == 0 && i == n / 2)
    }

    /// Whether `index` is strictly inside the box on every axis (`2 |g| < N`).
    pub fn strictly_contains(&self, index: [i32; 3]) -> bool {
        index
            .iter()
            .zip(self.dims.iter())
            .all(|(&g, &n)| 2 * (g as i64).abs() < n as i64)
    }
}

/// Integer G sphere (or k+G sphere) stored in canonical `(g2, g1, g0)` order.
#[derive(Clone, Debug, PartialEq)]
pub struct Sphere {
    k_frac: [f64; 3],
    mode: GSphere,
    g_vecs: Vec<[i32; 3]>,
    weights: Vec<f64>,
    g0_index: Option<usize>,
}

fn vector_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn canonical_half(g: [i32; 3]) -> bool {
    g[2] > 0 || (g[2] == 0 && (g[1] > 0 || (g[1] == 0 && g[0] >= 0)))
}

impl Sphere {
    /// Build a wavefunction sphere `|k + G|^2 / 2 <= cutoff_ha`.
    ///
    /// `k_frac` is in fractional reciprocal coordinates. `RealGamma` requires
    /// `k_frac == [0, 0, 0]`, stores one of each ±G pair and G = 0 once.
    pub fn new(
        k_frac: [f64; 3],
        cutoff_ha: f64,
        mode: GSphere,
        cell: &Cell,
    ) -> Result<Self, PlanewaveError> {
        if k_frac.iter().any(|value| !value.is_finite()) {
            return Err(PlanewaveError::NonFinite { what: "k_frac" });
        }
        if !cutoff_ha.is_finite() || cutoff_ha < 0.0 {
            return Err(PlanewaveError::InvalidCutoff { cutoff_ha });
        }
        if mode == GSphere::RealGamma && k_frac != [0.0, 0.0, 0.0] {
            return Err(PlanewaveError::InvalidKPointForRealGamma { k_frac });
        }
        let reciprocal = *cell.reciprocal();
        let lattice = *cell.lattice();
        let two_e = 2.0 * cutoff_ha;
        let tolerance = 1.0e-12 * two_e.max(1.0);
        let q_bound = two_e.sqrt();
        let ranges: Vec<(i32, i32)> = (0..3)
            .map(|axis| {
                let bound = q_bound * vector_norm(lattice[axis]) / (2.0 * std::f64::consts::PI);
                let lo = (-k_frac[axis] - bound).floor() as i32;
                let hi = (-k_frac[axis] + bound).ceil() as i32;
                (lo, hi)
            })
            .collect();

        let mut g_vecs = Vec::new();
        for g2 in ranges[2].0..=ranges[2].1 {
            for g1 in ranges[1].0..=ranges[1].1 {
                for g0 in ranges[0].0..=ranges[0].1 {
                    let g = [g0, g1, g2];
                    if mode == GSphere::RealGamma && !canonical_half(g) {
                        continue;
                    }
                    let v = [
                        k_frac[0] + f64::from(g0),
                        k_frac[1] + f64::from(g1),
                        k_frac[2] + f64::from(g2),
                    ];
                    let mut q = [0.0f64; 3];
                    for (coeff, row) in v.iter().zip(reciprocal.iter()) {
                        q[0] += coeff * row[0];
                        q[1] += coeff * row[1];
                        q[2] += coeff * row[2];
                    }
                    let norm2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
                    if norm2 <= two_e + tolerance {
                        g_vecs.push(g);
                    }
                }
            }
        }
        if g_vecs.is_empty() {
            return Err(PlanewaveError::EmptySphere);
        }
        g_vecs.sort_by(|a, b| (a[2], a[1], a[0]).cmp(&(b[2], b[1], b[0])));
        let g0_index = g_vecs.iter().position(|&g| g == [0, 0, 0]);
        let weights = g_vecs
            .iter()
            .map(|&g| {
                if mode == GSphere::RealGamma && g != [0, 0, 0] {
                    2.0
                } else {
                    1.0
                }
            })
            .collect();
        Ok(Self {
            k_frac,
            mode,
            g_vecs,
            weights,
            g0_index,
        })
    }

    /// Build the full density sphere `|G|^2 / 2 <= cutoff_ha` (Full mode, G = 0 once).
    pub fn density(cutoff_ha: f64, cell: &Cell) -> Result<Self, PlanewaveError> {
        Self::new([0.0, 0.0, 0.0], cutoff_ha, GSphere::Full, cell)
    }

    /// Number of stored G vectors.
    pub fn len(&self) -> usize {
        self.g_vecs.len()
    }

    /// Whether the sphere is empty (never for a valid sphere).
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Stored integer G vectors in canonical order.
    pub fn g_vecs(&self) -> &[[i32; 3]] {
        &self.g_vecs
    }

    /// Index of G = 0, when it is stored.
    pub fn g0_index(&self) -> Option<usize> {
        self.g0_index
    }

    /// Fractional k point.
    pub fn k_frac(&self) -> [f64; 3] {
        self.k_frac
    }

    /// Sphere mode.
    pub fn mode(&self) -> GSphere {
        self.mode
    }

    /// Per-G weight of the inner product (1 for Full; 2 for ±G pairs, 1 for G = 0 in RealGamma).
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Number of independent coefficients per band without the spinor factor.
    pub fn independent_count(&self) -> usize {
        match self.mode {
            GSphere::Full => self.g_vecs.len(),
            GSphere::RealGamma => 2 * self.g_vecs.len() - 1,
        }
    }
}

/// Map between a stored sphere and an FFT box.
#[derive(Clone, Debug)]
pub struct SphereBoxMap {
    sphere: Arc<Sphere>,
    box_: FftBox,
    box_indices: Vec<usize>,
    partners: Vec<Option<usize>>,
}

impl SphereBoxMap {
    /// Coarse-box map: every difference of two retained wavefunction components
    /// must be strictly inside the box. A Full sphere retains only its stored
    /// `k + G` set; a RealGamma sphere stands for the full ±G set, so its
    /// partners are included in the difference rule.
    pub fn coarse(sphere: Arc<Sphere>, box_: FftBox) -> Result<Self, PlanewaveError> {
        let mut min = [i32::MAX; 3];
        let mut max = [i32::MIN; 3];
        let signs: &[i32] = if sphere.mode() == GSphere::RealGamma {
            &[1, -1]
        } else {
            &[1]
        };
        for &g in sphere.g_vecs() {
            for &sign in signs {
                for axis in 0..3 {
                    let value = sign * g[axis];
                    min[axis] = min[axis].min(value);
                    max[axis] = max[axis].max(value);
                }
            }
        }
        let dims = box_.dims();
        for axis in 0..3 {
            let max_diff = i64::from(max[axis]) - i64::from(min[axis]);
            if 2 * max_diff >= dims[axis] as i64 {
                return Err(PlanewaveError::BoxTooSmall {
                    rule: "coarse difference",
                    axis,
                    max_index: max_diff,
                    box_len: dims[axis],
                });
            }
        }
        let mut box_indices = Vec::with_capacity(sphere.len());
        let mut partners = Vec::with_capacity(sphere.len());
        for &g in sphere.g_vecs() {
            box_indices.push(box_.wrap_index(g));
            if sphere.mode() == GSphere::RealGamma && g != [0, 0, 0] {
                partners.push(Some(box_.wrap_index([-g[0], -g[1], -g[2]])));
            } else {
                partners.push(None);
            }
        }
        Ok(Self {
            sphere,
            box_,
            box_indices,
            partners,
        })
    }

    /// Dense-box map: the whole density sphere must be strictly inside the box.
    pub fn dense(sphere: Arc<Sphere>, box_: FftBox) -> Result<Self, PlanewaveError> {
        if sphere.mode() != GSphere::Full {
            return Err(PlanewaveError::ModeMismatch {
                expected: GSphere::Full,
                found: sphere.mode(),
            });
        }
        let mut max_abs = [0i64; 3];
        for &g in sphere.g_vecs() {
            for axis in 0..3 {
                max_abs[axis] = max_abs[axis].max(i64::from(g[axis]).abs());
            }
        }
        let dims = box_.dims();
        for axis in 0..3 {
            if 2 * max_abs[axis] >= dims[axis] as i64 {
                return Err(PlanewaveError::BoxTooSmall {
                    rule: "dense containment",
                    axis,
                    max_index: max_abs[axis],
                    box_len: dims[axis],
                });
            }
        }
        let mut box_indices = Vec::with_capacity(sphere.len());
        let mut partners = Vec::with_capacity(sphere.len());
        for &g in sphere.g_vecs() {
            box_indices.push(box_.wrap_index(g));
            partners.push(None);
        }
        Ok(Self {
            sphere,
            box_,
            box_indices,
            partners,
        })
    }

    /// Sphere of this map.
    pub fn sphere(&self) -> &Arc<Sphere> {
        &self.sphere
    }

    /// FFT box of this map.
    pub fn box_(&self) -> FftBox {
        self.box_
    }

    /// Stored row to flat box index.
    pub fn box_index(&self, row: usize) -> usize {
        self.box_indices[row]
    }

    /// All stored row to flat box index mappings.
    pub fn box_indices(&self) -> &[usize] {
        &self.box_indices
    }

    /// Box index of the partner `-G` (RealGamma only; `None` for Full and G = 0).
    pub fn partner_box_index(&self, row: usize) -> Option<usize> {
        self.partners[row]
    }
}

/// Explicit G ownership map, indexed by [`KsId`] rather than slot position.
///
/// One map can serve every block of a k group, including a block that holds only
/// a subset of its slots.
#[derive(Clone, Debug)]
pub struct GMap {
    slots: Vec<KsId>,
    local: Vec<Vec<usize>>,
    owner: Vec<Vec<usize>>,
    index: BTreeMap<KsId, usize>,
    pg: usize,
    rank_g: usize,
}

impl GMap {
    /// Partition each `(KsId, sphere)` entry's G vectors over the `P_G` process
    /// columns.
    ///
    /// Whole sticks (fixed `(g1, g2)`) are balanced by weight, deterministically.
    pub fn partition(
        slots: &[(KsId, Arc<Sphere>)],
        grid: &ProcessGrid,
    ) -> Result<Self, PlanewaveError> {
        let pg = grid.pg();
        let rank_g = grid.rank_g();
        let mut ids = Vec::with_capacity(slots.len());
        let mut locals = Vec::with_capacity(slots.len());
        let mut owners = Vec::with_capacity(slots.len());
        let mut index = BTreeMap::new();
        for (id, sphere) in slots {
            if index.insert(*id, ids.len()).is_some() {
                return Err(PlanewaveError::InvalidData {
                    what: "duplicate KsId in GMap",
                });
            }
            let mut sticks: BTreeMap<(i32, i32), Vec<usize>> = BTreeMap::new();
            for (global, &g) in sphere.g_vecs().iter().enumerate() {
                sticks.entry((g[2], g[1])).or_default().push(global);
            }
            let mut stick_list: Vec<((i32, i32), Vec<usize>, f64)> = sticks
                .into_iter()
                .map(|(key, indices)| {
                    let load: f64 = indices.iter().map(|&i| sphere.weights()[i]).sum();
                    (key, indices, load)
                })
                .collect();
            stick_list.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            let mut loads = vec![0.0f64; pg];
            let mut per_rank = vec![Vec::new(); pg];
            let mut slot_owner = vec![0usize; sphere.len()];
            for (_, indices, load) in stick_list {
                let mut target = 0usize;
                for rank in 1..pg {
                    if loads[rank] < loads[target] {
                        target = rank;
                    }
                }
                loads[target] += load;
                for &global in &indices {
                    slot_owner[global] = target;
                    per_rank[target].push(global);
                }
            }
            for list in per_rank.iter_mut() {
                list.sort_unstable();
            }
            ids.push(*id);
            locals.push(per_rank[rank_g].clone());
            owners.push(slot_owner);
        }
        Ok(Self {
            slots: ids,
            local: locals,
            owner: owners,
            index,
            pg,
            rank_g,
        })
    }

    /// Slot identities stored in this map, in partition order.
    pub fn slots(&self) -> &[KsId] {
        &self.slots
    }

    /// Local row to global G index for `id`, or `None` when absent.
    pub fn local(&self, id: KsId) -> Option<&[usize]> {
        self.index.get(&id).map(|&slot| self.local[slot].as_slice())
    }

    /// Global G index to process-column owner for `id`, or `None` when absent.
    pub fn owner(&self, id: KsId) -> Option<&[usize]> {
        self.index.get(&id).map(|&slot| self.owner[slot].as_slice())
    }

    /// Local list for one slot identity.
    pub fn local_slot(&self, id: KsId) -> Result<&[usize], PlanewaveError> {
        self.local(id).ok_or(PlanewaveError::MissingKsId { id })
    }

    /// Owner table for one slot identity.
    pub fn owner_slot(&self, id: KsId) -> Result<&[usize], PlanewaveError> {
        self.owner(id).ok_or(PlanewaveError::MissingKsId { id })
    }

    /// Whether the map contains `id`.
    pub fn contains(&self, id: KsId) -> bool {
        self.index.contains_key(&id)
    }

    /// Number of stored slot identities.
    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    /// Number of process columns along G.
    pub fn pg(&self) -> usize {
        self.pg
    }

    /// Rank along G that built this map.
    pub fn rank_g(&self) -> usize {
        self.rank_g
    }
}

/// Owner and lock state of one global band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BandEntry {
    /// Process column (band rank `rank_b` in `0..P_b`) that owns the band.
    pub owner: usize,
    /// Whether the band is locked.
    pub locked: bool,
}

/// Explicit block-cyclic band ownership map per slot.
///
/// Global band ids are stable column indices. For a basis block the global
/// band id is the basis column index.
#[derive(Clone, Debug)]
pub struct BandMap {
    global: Vec<Vec<BandEntry>>,
    local: Vec<Vec<usize>>,
    block_size: usize,
    gamma_pairs: bool,
    pb: usize,
    rank_b: usize,
}

impl BandMap {
    /// Block-cyclic band division over the `P_b` band ranks.
    ///
    /// With `gamma_pairs`, consecutive bands form pairs in one column and the
    /// odd last band stays alone; an odd `block_size` is rejected.
    pub fn block_cyclic(
        n_bands: &[usize],
        grid: &ProcessGrid,
        block_size: usize,
        gamma_pairs: bool,
    ) -> Result<Self, PlanewaveError> {
        if block_size == 0 {
            return Err(PlanewaveError::InvalidBlockSize { block_size });
        }
        if gamma_pairs && !block_size.is_multiple_of(2) {
            return Err(PlanewaveError::OddBlockSizeWithGammaPairs { block_size });
        }
        let pb = grid.pb();
        let rank_b = grid.rank_b();
        let mut global = Vec::with_capacity(n_bands.len());
        let mut local = Vec::with_capacity(n_bands.len());
        for &count in n_bands {
            let mut entries = Vec::with_capacity(count);
            let mut slot_local = Vec::new();
            for band in 0..count {
                let owner = (band / block_size) % pb;
                entries.push(BandEntry {
                    owner,
                    locked: false,
                });
                if owner == rank_b {
                    slot_local.push(band);
                }
            }
            global.push(entries);
            local.push(slot_local);
        }
        Ok(Self {
            global,
            local,
            block_size,
            gamma_pairs,
            pb,
            rank_b,
        })
    }

    /// Global band table per slot (same on all ranks of the k group).
    pub fn global(&self) -> &[Vec<BandEntry>] {
        &self.global
    }

    /// Local band ids per slot (identical only within a process column).
    pub fn local(&self) -> &[Vec<usize>] {
        &self.local
    }

    /// Global table for one slot.
    pub fn global_slot(&self, slot: usize) -> &[BandEntry] {
        &self.global[slot]
    }

    /// Local band ids for one slot.
    pub fn local_slot(&self, slot: usize) -> &[usize] {
        &self.local[slot]
    }

    /// Number of slots.
    pub fn n_slots(&self) -> usize {
        self.global.len()
    }

    /// Block size.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Whether Γ band pairs are kept in one column.
    pub fn gamma_pairs(&self) -> bool {
        self.gamma_pairs
    }

    /// Number of band ranks (`P_b`).
    pub fn pb(&self) -> usize {
        self.pb
    }

    /// Rank along bands that built this map.
    pub fn rank_b(&self) -> usize {
        self.rank_b
    }

    /// Set the lock state of one global band; global ids and local order stay.
    pub fn lock(&mut self, slot: usize, band: usize, locked: bool) -> Result<(), PlanewaveError> {
        let n_slots = self.global.len();
        let entries = self
            .global
            .get_mut(slot)
            .ok_or(PlanewaveError::InvalidSlot {
                slot,
                slots: n_slots,
            })?;
        let n_bands = entries.len();
        let entry = entries.get_mut(band).ok_or(PlanewaveError::InvalidBandId {
            slot,
            band,
            n_bands,
        })?;
        entry.locked = locked;
        Ok(())
    }

    /// Append `count` new global band columns to a slot.
    ///
    /// New global band ids continue from the current table length; their owners
    /// follow the stored block-cyclic division. For a basis block the global
    /// band id is the basis column index.
    pub fn append(&mut self, slot: usize, count: usize) -> Result<(), PlanewaveError> {
        let pb = self.pb;
        let rank_b = self.rank_b;
        let block_size = self.block_size;
        let n_slots = self.global.len();
        let entries = self
            .global
            .get_mut(slot)
            .ok_or(PlanewaveError::InvalidSlot {
                slot,
                slots: n_slots,
            })?;
        let start = entries.len();
        let local = &mut self.local[slot];
        for offset in 0..count {
            let band = start + offset;
            let owner = (band / block_size) % pb;
            entries.push(BandEntry {
                owner,
                locked: false,
            });
            if owner == rank_b {
                local.push(band);
            }
        }
        Ok(())
    }

    /// Release the lock of one global band.
    pub fn unlock(&mut self, slot: usize, band: usize) -> Result<(), PlanewaveError> {
        self.lock(slot, band, false)
    }

    /// Remove one slot from the map, shifting later slots down.
    pub fn remove_slot(&mut self, slot: usize) -> Result<(), PlanewaveError> {
        if slot >= self.global.len() {
            return Err(PlanewaveError::InvalidSlot {
                slot,
                slots: self.global.len(),
            });
        }
        self.global.remove(slot);
        self.local.remove(slot);
        Ok(())
    }

    /// Compact the local list of a slot to the kept global band ids owned by
    /// this column. Global ids and the global table are preserved.
    ///
    /// # Errors
    ///
    /// Returns an invalid slot or band id error for an out-of-range slot or
    /// kept band.  Dropping an occupied band is not itself an error here, but a
    /// later [`crate::density::Density::compute_coarse`] with nonzero weight
    /// for that band returns [`PlanewaveError::OccupiedBandNotLocal`].
    pub fn compact(&mut self, slot: usize, keep: &[usize]) -> Result<(), PlanewaveError> {
        let entries = self.global.get(slot).ok_or(PlanewaveError::InvalidSlot {
            slot,
            slots: self.global.len(),
        })?;
        for &band in keep {
            if band >= entries.len() {
                return Err(PlanewaveError::InvalidBandId {
                    slot,
                    band,
                    n_bands: entries.len(),
                });
            }
        }
        let mut kept: Vec<usize> = keep
            .iter()
            .copied()
            .filter(|&band| entries[band].owner == self.rank_b)
            .collect();
        kept.sort_unstable();
        kept.dedup();
        self.local[slot] = kept;
        Ok(())
    }
}

/// Wavefunction block `[G_local_max, spinor, band_local_max, slot]`, column-major.
#[derive(Debug)]
pub struct WaveBlock<T> {
    data: TypedTensor<Complex<T>>,
    sphere: GSphere,
    slots: Vec<KsId>,
    grid: Arc<ProcessGrid>,
    g_owner: Arc<GMap>,
    band_owner: BandMap,
    n_g: Vec<usize>,
    dim: Vec<usize>,
    n_band: Vec<usize>,
    spinor: usize,
}

impl<T: WaveScalar> WaveBlock<T> {
    /// Allocate a zero-filled block with the minimal padding.
    pub fn zeros(
        slots: Vec<KsId>,
        sphere: GSphere,
        spinor: usize,
        grid: Arc<ProcessGrid>,
        g_owner: Arc<GMap>,
        band_owner: BandMap,
    ) -> Result<Self, PlanewaveError> {
        let (g_local_max, band_local_max) =
            validate_metadata(&slots, sphere, spinor, &grid, &g_owner, &band_owner)?;
        let shape = [g_local_max, spinor, band_local_max, slots.len()];
        let len = g_local_max
            .checked_mul(spinor)
            .and_then(|v| v.checked_mul(band_local_max))
            .and_then(|v| v.checked_mul(slots.len()))
            .ok_or(PlanewaveError::BoxOverflow)?;
        let zero = Complex::new(T::zero(), T::zero());
        let data = TypedTensor::from_vec_col_major(shape, vec![zero; len])
            .map_err(PlanewaveError::Tensor)?;
        Self::from_data(data, slots, sphere, spinor, grid, g_owner, band_owner)
    }

    /// Adopt caller-provided data, validating shape and invariants.
    ///
    /// The data shape must be `[G_local_max, spinor, band_local_max, slot]`
    /// with `G_local_max` and `band_local_max` at least the minimal sizes;
    /// larger padding axes are allowed and may hold NaN.
    pub fn from_data(
        data: TypedTensor<Complex<T>>,
        slots: Vec<KsId>,
        sphere: GSphere,
        spinor: usize,
        grid: Arc<ProcessGrid>,
        g_owner: Arc<GMap>,
        band_owner: BandMap,
    ) -> Result<Self, PlanewaveError> {
        let (min_g, min_band) =
            validate_metadata(&slots, sphere, spinor, &grid, &g_owner, &band_owner)?;
        let shape = data.shape();
        if shape.len() != 4 {
            return Err(PlanewaveError::ShapeMismatch {
                what: "WaveBlock rank",
                expected: 4,
                actual: shape.len(),
            });
        }
        if shape[0] < min_g {
            return Err(PlanewaveError::ShapeMismatch {
                what: "WaveBlock G_local_max",
                expected: min_g,
                actual: shape[0],
            });
        }
        if shape[1] != spinor {
            return Err(PlanewaveError::ShapeMismatch {
                what: "WaveBlock spinor",
                expected: spinor,
                actual: shape[1],
            });
        }
        if shape[2] < min_band {
            return Err(PlanewaveError::ShapeMismatch {
                what: "WaveBlock band_local_max",
                expected: min_band,
                actual: shape[2],
            });
        }
        if shape[3] != slots.len() {
            return Err(PlanewaveError::ShapeMismatch {
                what: "WaveBlock slots",
                expected: slots.len(),
                actual: shape[3],
            });
        }
        let mut n_g = Vec::with_capacity(slots.len());
        let mut dim = Vec::with_capacity(slots.len());
        let mut n_band = Vec::with_capacity(slots.len());
        for (slot, id) in slots.iter().enumerate() {
            let local_g = g_owner.local_slot(*id)?.len();
            let global_g = g_owner.owner_slot(*id)?.len();
            let local_bands = band_owner.local_slot(slot);
            n_g.push(local_g);
            dim.push(match sphere {
                GSphere::Full => global_g * spinor,
                GSphere::RealGamma => 2 * global_g - 1,
            });
            n_band.push(local_bands.len());
        }
        Ok(Self {
            data,
            sphere,
            slots,
            grid,
            g_owner,
            band_owner,
            n_g,
            dim,
            n_band,
            spinor,
        })
    }

    /// Underlying tensor.
    pub fn data(&self) -> &TypedTensor<Complex<T>> {
        &self.data
    }

    /// Mutable host slice of the data (shape cannot be changed).
    pub fn data_mut(&mut self) -> &mut [Complex<T>] {
        self.data
            .host_data_mut()
            .expect("WaveBlock data is host-resident")
    }

    /// Host slice of the data.
    pub fn data_slice(&self) -> &[Complex<T>] {
        self.data
            .as_slice()
            .expect("WaveBlock data is host-resident")
    }

    /// Sphere mode.
    pub fn sphere(&self) -> GSphere {
        self.sphere
    }

    /// Slots in strictly increasing `(k, spin)` order.
    pub fn slots(&self) -> &[KsId] {
        &self.slots
    }

    /// Process grid.
    pub fn grid(&self) -> &Arc<ProcessGrid> {
        &self.grid
    }

    /// G ownership map.
    pub fn g_owner(&self) -> &Arc<GMap> {
        &self.g_owner
    }

    /// Band ownership map.
    pub fn band_owner(&self) -> &BandMap {
        &self.band_owner
    }

    /// Number of valid local G rows per slot.
    pub fn n_g(&self) -> &[usize] {
        &self.n_g
    }

    /// Global number of independent coefficients per band per slot (with spinor factor).
    pub fn dim(&self) -> &[usize] {
        &self.dim
    }

    /// Number of valid local band columns per slot, including locked columns.
    pub fn n_band(&self) -> &[usize] {
        &self.n_band
    }

    /// Number of unlocked local band columns of one slot, from the lock table.
    pub fn n_unlocked(&self, slot: usize) -> usize {
        let entries = self.band_owner.global_slot(slot);
        self.band_owner
            .local_slot(slot)
            .iter()
            .filter(|&&band| !entries[band].locked)
            .count()
    }

    /// Spinor axis length (1 or 2).
    pub fn spinor(&self) -> usize {
        self.spinor
    }

    /// Fixed band capacity of the data tensor (the band axis length).
    pub fn band_capacity(&self) -> usize {
        self.data.shape()[2]
    }

    /// Number of valid local band columns per slot (active plus locked).
    pub fn band_local(&self, slot: usize) -> usize {
        self.band_owner.local_slot(slot).len()
    }

    /// Replace the band map in place, checking that every local band width fits
    /// the fixed band capacity. The data tensor is not reallocated or moved.
    pub fn set_band_map(&mut self, band_owner: BandMap) -> Result<(), PlanewaveError> {
        if band_owner.n_slots() != self.slots.len() {
            return Err(PlanewaveError::ShapeMismatch {
                what: "BandMap slots",
                expected: self.slots.len(),
                actual: band_owner.n_slots(),
            });
        }
        if band_owner.gamma_pairs() != (self.sphere == GSphere::RealGamma) {
            return Err(PlanewaveError::IncompatibleBlocks {
                what: "band_owner gamma_pairs does not match sphere mode",
            });
        }
        if band_owner.pb() != self.grid.pb() || band_owner.rank_b() != self.grid.rank_b() {
            return Err(PlanewaveError::IncompatibleBlocks {
                what: "BandMap grid",
            });
        }
        let capacity = self.band_capacity();
        for slot in 0..self.slots.len() {
            let entries = band_owner.global_slot(slot);
            let local = band_owner.local_slot(slot);
            for &band in local {
                if band >= entries.len() {
                    return Err(PlanewaveError::InvalidBandId {
                        slot,
                        band,
                        n_bands: entries.len(),
                    });
                }
                if entries[band].owner != band_owner.rank_b() {
                    return Err(PlanewaveError::IncompatibleBlocks {
                        what: "BandMap local band is owned by another column",
                    });
                }
            }
            if local.len() > capacity {
                return Err(PlanewaveError::BandCapacityExceeded {
                    slot,
                    needed: local.len(),
                    capacity,
                });
            }
        }
        self.n_band = (0..self.slots.len())
            .map(|slot| band_owner.local_slot(slot).len())
            .collect();
        self.band_owner = band_owner;
        Ok(())
    }

    /// Set the local band width of one slot in place, reusing the fixed
    /// capacity of the band map. The local list becomes the first `width`
    /// global bands owned by this process column; no allocation happens once
    /// the block was created.
    pub(crate) fn set_local_width(
        &mut self,
        slot: usize,
        width: usize,
    ) -> Result<(), PlanewaveError> {
        if slot >= self.slots.len() {
            return Err(PlanewaveError::InvalidSlot {
                slot,
                slots: self.slots.len(),
            });
        }
        let capacity = self.band_capacity();
        if width > capacity {
            return Err(PlanewaveError::BandCapacityExceeded {
                slot,
                needed: width,
                capacity,
            });
        }
        let rank_b = self.grid.rank_b();
        let BandMap { global, local, .. } = &mut self.band_owner;
        let entries = &global[slot];
        let local = &mut local[slot];
        local.clear();
        for (band, entry) in entries.iter().enumerate() {
            if local.len() == width {
                break;
            }
            if entry.owner == rank_b {
                local.push(band);
            }
        }
        if local.len() != width {
            return Err(PlanewaveError::ShapeMismatch {
                what: "WaveBlock local band width",
                expected: width,
                actual: local.len(),
            });
        }
        self.n_band[slot] = width;
        Ok(())
    }

    /// Checked in-place change of one slot's local band width.
    ///
    /// The width may not exceed the fixed band capacity or the slot's current
    /// local band list. The local list keeps its first `width` global ids; use
    /// [`Self::set_band_map`] with [`BandMap::compact`] or [`BandMap::append`]
    /// to change which bands are local.
    pub fn set_band_width(&mut self, slot: usize, width: usize) -> Result<(), PlanewaveError> {
        if slot >= self.slots.len() {
            return Err(PlanewaveError::InvalidSlot {
                slot,
                slots: self.slots.len(),
            });
        }
        let capacity = self.band_capacity();
        if width > capacity {
            return Err(PlanewaveError::BandCapacityExceeded {
                slot,
                needed: width,
                capacity,
            });
        }
        let local_len = self.band_owner.local_slot(slot).len();
        if width > local_len {
            return Err(PlanewaveError::ShapeMismatch {
                what: "WaveBlock local band width",
                expected: local_len,
                actual: width,
            });
        }
        self.band_owner.local[slot].truncate(width);
        self.n_band[slot] = width;
        Ok(())
    }

    /// Remove one slot in place, shifting later slots down. The fixed G, spinor
    /// and band axes of the data tensor stay unchanged.
    pub fn remove_slot(&mut self, index: usize) -> Result<(), PlanewaveError> {
        let n_slots = self.slots.len();
        if index >= n_slots {
            return Err(PlanewaveError::InvalidSlot {
                slot: index,
                slots: n_slots,
            });
        }
        let shape = self.data.shape();
        let g_max = shape[0];
        let spinor = shape[1];
        let band_cap = shape[2];
        let stride = g_max * spinor * band_cap;
        let empty = TypedTensor::from_vec_col_major([0usize; 4], Vec::new())
            .map_err(PlanewaveError::Tensor)?;
        let old = std::mem::replace(&mut self.data, empty);
        let (_, mut values) = old
            .into_vec_col_major()
            .map_err(|failure| PlanewaveError::Tensor(failure.into_parts().1))?;
        if index + 1 < n_slots {
            let start = (index + 1) * stride;
            let end = n_slots * stride;
            values.copy_within(start..end, index * stride);
        }
        values.truncate((n_slots - 1) * stride);
        self.data = TypedTensor::from_vec_col_major([g_max, spinor, band_cap, n_slots - 1], values)
            .map_err(PlanewaveError::Tensor)?;
        self.slots.remove(index);
        self.n_g.remove(index);
        self.dim.remove(index);
        self.n_band.remove(index);
        self.band_owner.remove_slot(index)?;
        Ok(())
    }

    /// Check that two blocks can be combined (same sphere mode, spinor, slots,
    /// grid and ownership maps, same data shape).
    pub fn ensure_compatible(&self, other: &Self) -> Result<(), PlanewaveError> {
        if self.sphere != other.sphere {
            return Err(PlanewaveError::ModeMismatch {
                expected: self.sphere,
                found: other.sphere,
            });
        }
        if self.spinor != other.spinor {
            return Err(PlanewaveError::IncompatibleBlocks {
                what: "spinor size",
            });
        }
        if self.slots != other.slots {
            return Err(PlanewaveError::IncompatibleBlocks { what: "slots" });
        }
        if self.grid.pg() != other.grid.pg()
            || self.grid.pb() != other.grid.pb()
            || self.grid.rank_g() != other.grid.rank_g()
            || self.grid.rank_b() != other.grid.rank_b()
        {
            return Err(PlanewaveError::IncompatibleBlocks {
                what: "process grid",
            });
        }
        for id in &self.slots {
            if self.g_owner.local_slot(*id)? != other.g_owner.local_slot(*id)?
                || self.g_owner.owner_slot(*id)? != other.g_owner.owner_slot(*id)?
            {
                return Err(PlanewaveError::IncompatibleBlocks {
                    what: "G ownership",
                });
            }
        }
        if self.band_owner.global != other.band_owner.global
            || self.band_owner.local != other.band_owner.local
            || self.band_owner.block_size != other.band_owner.block_size
            || self.band_owner.gamma_pairs != other.band_owner.gamma_pairs
        {
            return Err(PlanewaveError::IncompatibleBlocks {
                what: "band ownership",
            });
        }
        if self.n_g != other.n_g || self.dim != other.dim || self.n_band != other.n_band {
            return Err(PlanewaveError::IncompatibleBlocks {
                what: "block dimensions",
            });
        }
        if self.data.shape() != other.data.shape() {
            return Err(PlanewaveError::IncompatibleBlocks { what: "data shape" });
        }
        Ok(())
    }
}

fn validate_metadata(
    slots: &[KsId],
    sphere: GSphere,
    spinor: usize,
    grid: &ProcessGrid,
    g_owner: &GMap,
    band_owner: &BandMap,
) -> Result<(usize, usize), PlanewaveError> {
    if spinor != 1 && spinor != 2 {
        return Err(PlanewaveError::InvalidData {
            what: "spinor must be 1 or 2",
        });
    }
    if sphere == GSphere::RealGamma && spinor == 2 {
        return Err(PlanewaveError::SpinorRealGamma);
    }
    if band_owner.gamma_pairs() != (sphere == GSphere::RealGamma) {
        return Err(PlanewaveError::IncompatibleBlocks {
            what: "band_owner gamma_pairs does not match sphere mode",
        });
    }
    if slots.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(PlanewaveError::InvalidSlots);
    }
    for id in slots {
        if !g_owner.contains(*id) {
            return Err(PlanewaveError::MissingKsId { id: *id });
        }
    }
    if band_owner.n_slots() != slots.len() {
        return Err(PlanewaveError::ShapeMismatch {
            what: "BandMap slots",
            expected: slots.len(),
            actual: band_owner.n_slots(),
        });
    }
    if g_owner.pg() != grid.pg() || g_owner.rank_g() != grid.rank_g() {
        return Err(PlanewaveError::IncompatibleBlocks { what: "GMap grid" });
    }
    if band_owner.pb() != grid.pb() || band_owner.rank_b() != grid.rank_b() {
        return Err(PlanewaveError::IncompatibleBlocks {
            what: "BandMap grid",
        });
    }
    let mut max_g = 0usize;
    let mut max_band = 0usize;
    for (slot, id) in slots.iter().enumerate() {
        max_g = max_g.max(g_owner.local_slot(*id)?.len());
        max_band = max_band.max(band_owner.local_slot(slot).len());
    }
    Ok((max_g, max_band))
}
