//! Smooth valence density from wavefunction blocks.
//!
//! The smooth part is accumulated in real space on the coarse box and then
//! zero-padded to the dense box through [`BoxMap`].  The occupations are the
//! integration weights `F = w_k f` returned by `tenro-scf-tools`; `f` already
//! contains the spin degeneracy, so no further factor of two is applied.
//! Real orbitals on the half sphere at Gamma are transformed two per box.
//! Augmentation charge, occupation matrices and symmetrization belong to later
//! steps.

use std::collections::BTreeMap;
use std::sync::Arc;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex, Complex64, TypedTensor};

use crate::comm::ProcessGrid;
use crate::error::PlanewaveError;
use crate::fft::{DenseLayout, WavefunctionFft};
use crate::fields::{BoxMap, RealField};
use crate::scalar::WaveScalar;
use crate::sphere::{BandMap, FftBox, GMap, GSphere, KsId, SphereBoxMap, WaveBlock};

struct SlotOwners {
    global_by_owner: Vec<Vec<usize>>,
    counts: Vec<usize>,
    send_counts: Vec<usize>,
    send_displs: Vec<usize>,
    recv_counts: Vec<usize>,
    recv_displs: Vec<usize>,
}

/// Gathered simulated-rank path for `P_G > 1`.
///
/// Known limitation (issue #82, to be fixed or replaced in step 2b.10): every
/// rank in the column receives and transforms all of the column's bands and
/// then gives weight 0 to the bands it does not own, so the FFT work is `P_G`
/// times too large.  The `global_band % pg` weight split can also give one
/// rank all bands (for example `P_G = P_b = 2` with block size 1).  This path
/// exists for the simulated ownership tests only and must not become the
/// step 2b.10 MPI implementation.
struct GatherState<T: WaveScalar> {
    pg: usize,
    rank_g: usize,
    slots: Vec<KsId>,
    serial_grid: Arc<ProcessGrid>,
    serial_g_map: Arc<GMap>,
    serial_fft: WavefunctionFft<T>,
    serial_block: Option<WaveBlock<T>>,
    serial_weights: Vec<Vec<T>>,
    local_counts: Vec<usize>,
    slot_owners: Vec<SlotOwners>,
    send_buf: Vec<Complex64>,
    recv_buf: Vec<Complex64>,
}

enum Kernel<T: WaveScalar> {
    Direct(Box<WavefunctionFft<T>>),
    Gather(Box<GatherState<T>>),
}

/// Smooth valence density plan on the coarse and dense boxes.
///
/// Accumulation uses the scalar `T`, so `Density<f32>` accumulates in `f32`
/// (electron-number error around 1e-7).  `docs/performance.md` keeps the
/// density in `f64`; `f32` is not used in part 2a, and callers that need a
/// `f64` density use `Density<f64>`.  See issue #82.
pub struct Density<T: WaveScalar> {
    volume: f64,
    coarse: FftBox,
    dense: FftBox,
    grid: Arc<ProcessGrid>,
    slots: Vec<KsId>,
    g_map: Arc<GMap>,
    kernel: Kernel<T>,
    box_map: BoxMap,
    local_weights: Vec<Vec<T>>,
    scratch_rho: Option<TypedTensor<T>>,
    reduce_buf: Vec<f64>,
    coarse_scratch: Option<RealField>,
}

impl<T: WaveScalar> Density<T> {
    /// Build a density plan from the wavefunction layout and the two boxes.
    ///
    /// `volume` is the cell volume in bohr^3 and is used for the `1/Ω`
    /// normalization of the real-space density.  `grid` must have `P_G = 1`
    /// for the direct path; larger simulated grids use a gathered path whose
    /// result is reduced over the column and row communicators.  Real MPI is
    /// step 2b.7/2b.10.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        engine: &mut CpuEngine,
        volume: f64,
        coarse: FftBox,
        dense: FftBox,
        dense_layout: Arc<DenseLayout>,
        grid: Arc<ProcessGrid>,
        slots: Vec<KsId>,
        g_map: Arc<GMap>,
        maps: Vec<(KsId, Arc<SphereBoxMap>)>,
        batch_size: usize,
    ) -> Result<Self, PlanewaveError> {
        if !volume.is_finite() || volume <= 0.0 {
            return Err(PlanewaveError::InvalidData {
                what: "cell volume must be positive and finite",
            });
        }
        let box_map = BoxMap::new(coarse, dense, dense_layout, Arc::clone(&grid))?;
        let kernel = if grid.pg() == 1 {
            let fft = WavefunctionFft::new(
                engine,
                coarse,
                Arc::clone(&grid),
                slots.clone(),
                Arc::clone(&g_map),
                maps,
                batch_size,
            )?;
            Kernel::Direct(Box::new(fft))
        } else {
            let mut map_by_slot: BTreeMap<KsId, Arc<SphereBoxMap>> = BTreeMap::new();
            for (id, map) in &maps {
                if map_by_slot.insert(*id, Arc::clone(map)).is_some() {
                    return Err(PlanewaveError::InvalidData {
                        what: "duplicate SphereBoxMap for a slot",
                    });
                }
            }
            let mut serial_entries = Vec::with_capacity(slots.len());
            let mut slot_owners = Vec::with_capacity(slots.len());
            let pg = grid.pg();
            let rank_g = grid.rank_g();
            for id in &slots {
                let map = map_by_slot.get(id).ok_or(PlanewaveError::InvalidData {
                    what: "missing SphereBoxMap for a slot",
                })?;
                let sphere = Arc::clone(map.sphere());
                let owner = g_map.owner_slot(*id)?;
                if owner.len() != sphere.len() {
                    return Err(PlanewaveError::ShapeMismatch {
                        what: "GMap owner table",
                        expected: sphere.len(),
                        actual: owner.len(),
                    });
                }
                let mut global_by_owner = vec![Vec::new(); pg];
                for (global, &owner_rank) in owner.iter().enumerate() {
                    if owner_rank >= pg {
                        return Err(PlanewaveError::InvalidData {
                            what: "GMap owner rank out of range",
                        });
                    }
                    global_by_owner[owner_rank].push(global);
                }
                let local = g_map.local_slot(*id)?;
                if local != global_by_owner[rank_g].as_slice() {
                    return Err(PlanewaveError::InvalidData {
                        what: "GMap local list disagrees with owner table",
                    });
                }
                let counts: Vec<usize> = global_by_owner.iter().map(Vec::len).collect();
                slot_owners.push(SlotOwners {
                    global_by_owner,
                    counts,
                    send_counts: vec![0; pg],
                    send_displs: vec![0; pg],
                    recv_counts: vec![0; pg],
                    recv_displs: vec![0; pg],
                });
                serial_entries.push((*id, sphere));
            }
            let serial_grid = ProcessGrid::serial();
            let serial_g_map = Arc::new(GMap::partition(&serial_entries, &serial_grid)?);
            let serial_fft = WavefunctionFft::new(
                engine,
                coarse,
                Arc::clone(&serial_grid),
                slots.clone(),
                Arc::clone(&serial_g_map),
                maps,
                batch_size,
            )?;
            Kernel::Gather(Box::new(GatherState {
                pg,
                rank_g,
                slots: slots.clone(),
                serial_grid,
                serial_g_map,
                serial_fft,
                serial_block: None,
                serial_weights: Vec::new(),
                local_counts: vec![0; slots.len()],
                slot_owners,
                send_buf: Vec::new(),
                recv_buf: Vec::new(),
            }))
        };
        let local_weights = vec![Vec::new(); slots.len()];
        Ok(Self {
            volume,
            coarse,
            dense,
            grid,
            slots,
            g_map,
            kernel,
            box_map,
            local_weights,
            scratch_rho: None,
            reduce_buf: Vec::new(),
            coarse_scratch: None,
        })
    }

    /// Coarse wavefunction box.
    pub fn coarse(&self) -> FftBox {
        self.coarse
    }

    /// Dense box.
    pub fn dense(&self) -> FftBox {
        self.dense
    }

    /// Process grid.
    pub fn grid(&self) -> &Arc<ProcessGrid> {
        &self.grid
    }

    /// Slot identities of this plan.
    pub fn slots(&self) -> &[KsId] {
        &self.slots
    }

    /// Cell volume in bohr^3.
    pub fn volume(&self) -> f64 {
        self.volume
    }

    /// Zero-pad a coarse-box field to the dense box.
    pub fn coarse_to_dense(
        &mut self,
        engine: &mut CpuEngine,
        coarse: &RealField,
        dense: &mut RealField,
    ) -> Result<(), PlanewaveError> {
        self.box_map.coarse_to_dense(engine, coarse, dense)
    }

    /// Drop dense-box components outside the coarse box (adjoint of
    /// [`Self::coarse_to_dense`]).
    pub fn dense_to_coarse(
        &mut self,
        engine: &mut CpuEngine,
        dense: &RealField,
        coarse: &mut RealField,
    ) -> Result<(), PlanewaveError> {
        self.box_map.dense_to_coarse(engine, dense, coarse)
    }

    fn validate_block(&self, psi: &WaveBlock<T>) -> Result<(), PlanewaveError> {
        if psi.slots() != self.slots.as_slice() {
            return Err(PlanewaveError::IncompatibleBlocks { what: "slots" });
        }
        if psi.grid().pg() != self.grid.pg()
            || psi.grid().pb() != self.grid.pb()
            || psi.grid().rank_g() != self.grid.rank_g()
            || psi.grid().rank_b() != self.grid.rank_b()
        {
            return Err(PlanewaveError::IncompatibleBlocks {
                what: "process grid",
            });
        }
        for id in &self.slots {
            if psi.g_owner().local_slot(*id)? != self.g_map.local_slot(*id)?
                || psi.g_owner().owner_slot(*id)? != self.g_map.owner_slot(*id)?
            {
                return Err(PlanewaveError::IncompatibleBlocks {
                    what: "G ownership",
                });
            }
        }
        Ok(())
    }

    fn validate_weights(
        &self,
        psi: &WaveBlock<T>,
        weights: &[Vec<f64>],
    ) -> Result<(), PlanewaveError> {
        if weights.len() != psi.slots().len() {
            return Err(PlanewaveError::ShapeMismatch {
                what: "density weights slots",
                expected: psi.slots().len(),
                actual: weights.len(),
            });
        }
        let band_owner = psi.band_owner();
        let rank_b = band_owner.rank_b();
        let mut local_missing = None;
        for (slot, slot_weights) in weights.iter().enumerate() {
            let entries = band_owner.global_slot(slot);
            let expected = entries.len();
            if slot_weights.len() != expected {
                return Err(PlanewaveError::ShapeMismatch {
                    what: "density weights bands",
                    expected,
                    actual: slot_weights.len(),
                });
            }
            let local = band_owner.local_slot(slot);
            for (band, (&entry, &weight)) in entries.iter().zip(slot_weights.iter()).enumerate() {
                if entry.owner == rank_b
                    && weight != 0.0
                    && local.binary_search(&band).is_err()
                    && local_missing.is_none()
                {
                    local_missing = Some((slot, band));
                }
            }
        }
        // Agree over the band row before any rank returns: a missing band is
        // detected only by its owning column, while the other columns would
        // otherwise continue to the density reduction and wait there forever.
        // All ranks of a column share the same local list, so a row reduction
        // covers every column of the grid.
        let mut found = [if local_missing.is_some() { 1.0 } else { 0.0 }];
        self.grid.row().all_reduce_sum_f64(&mut found)?;
        if found[0] == 0.0 {
            return Ok(());
        }
        // Error path: gather the missing occupied bands over the row and agree
        // on the first one in (slot, band) order.
        let total: usize = (0..weights.len())
            .map(|slot| band_owner.global_slot(slot).len())
            .sum();
        let mut missing = vec![0.0f64; total];
        let mut offset = 0usize;
        for (slot, slot_weights) in weights.iter().enumerate() {
            let entries = band_owner.global_slot(slot);
            let local = band_owner.local_slot(slot);
            for (band, (&entry, &weight)) in entries.iter().zip(slot_weights.iter()).enumerate() {
                if entry.owner == rank_b && weight != 0.0 && local.binary_search(&band).is_err() {
                    missing[offset + band] = 1.0;
                }
            }
            offset += entries.len();
        }
        self.grid.row().all_reduce_sum_f64(&mut missing)?;
        let mut offset = 0usize;
        for slot in 0..weights.len() {
            let entries = band_owner.global_slot(slot);
            if let Some(band) = missing[offset..offset + entries.len()]
                .iter()
                .position(|&value| value > 0.0)
            {
                return Err(PlanewaveError::OccupiedBandNotLocal { slot, band });
            }
            offset += entries.len();
        }
        Ok(())
    }

    /// Compute the smooth valence density on the coarse box, overwriting `out`.
    ///
    /// `weights[slot][global_band]` holds `F = w_k f` for the global band id of
    /// that slot, including locked bands.  The output is the physical density
    /// `n(r)` (already divided by the cell volume) with `ncomp = 1`, or `4` in
    /// the spinor order `(charge, m_x, m_y, m_z)`.
    ///
    /// # Errors
    ///
    /// Returns typed errors for incompatible blocks, a wrong output box or
    /// component count, weight shape mismatches, and
    /// [`PlanewaveError::OccupiedBandNotLocal`] when a band owned by this
    /// column has nonzero weight but is not local (for example after
    /// [`BandMap::compact`] dropped it).  That decision is agreed over the band
    /// row, so every rank of the row returns the error before any rank
    /// continues.  Propagates communication, FFT and tensor errors.
    pub fn compute_coarse(
        &mut self,
        engine: &mut CpuEngine,
        psi: &WaveBlock<T>,
        weights: &[Vec<f64>],
        out: &mut RealField,
    ) -> Result<(), PlanewaveError> {
        self.validate_block(psi)?;
        self.validate_weights(psi, weights)?;
        if out.box_() != self.coarse {
            return Err(PlanewaveError::ShapeMismatch {
                what: "coarse density box",
                expected: self.coarse.len(),
                actual: out.box_().len(),
            });
        }
        let spinor = psi.spinor();
        let ncomp = out.ncomp();
        if !(ncomp == 1 || (spinor == 2 && ncomp == 4)) {
            return Err(PlanewaveError::InvalidComponentCount { ncomp });
        }
        let dims = self.coarse.dims();
        let needed = self.coarse.len() * ncomp;
        let shape = [dims[0], dims[1], dims[2], ncomp];
        let shape_matches = self
            .scratch_rho
            .as_ref()
            .is_some_and(|tensor| tensor.shape() == shape);
        if !shape_matches {
            let data = TypedTensor::from_vec_col_major(shape, vec![T::zero(); needed])
                .map_err(PlanewaveError::Tensor)?;
            self.scratch_rho = Some(data);
        }
        if let Some(scratch) = self.scratch_rho.as_mut() {
            scratch
                .host_data_mut()
                .map_err(PlanewaveError::Tensor)?
                .fill(T::zero());
        }

        let Self {
            volume,
            coarse: _,
            dense: _,
            grid,
            slots: _,
            g_map: _,
            kernel,
            box_map: _,
            local_weights,
            scratch_rho,
            reduce_buf,
            coarse_scratch: _,
        } = self;
        let scratch = scratch_rho.as_mut().ok_or(PlanewaveError::InvalidData {
            what: "density scratch buffer",
        })?;
        match kernel {
            Kernel::Direct(fft) => {
                for (slot, slot_weights) in weights.iter().enumerate() {
                    let local_bands = psi.band_owner().local_slot(slot);
                    if local_weights[slot].len() != local_bands.len() {
                        local_weights[slot].resize(local_bands.len(), T::zero());
                    }
                    for (band, &global_band) in local_bands.iter().enumerate() {
                        local_weights[slot][band] = T::from_f64(slot_weights[global_band]);
                    }
                }
                fft.accumulate_density(engine, psi, local_weights, scratch)?;
            }
            Kernel::Gather(gather) => {
                gather.compute(engine, grid, psi, weights, scratch)?;
            }
        }

        if reduce_buf.len() != needed {
            reduce_buf.resize(needed, 0.0);
        }
        let scratch_slice = scratch.as_slice().map_err(PlanewaveError::Tensor)?;
        for (dst, value) in reduce_buf[..needed].iter_mut().zip(scratch_slice.iter()) {
            *dst = value.to_f64();
        }
        if grid.pg() > 1 {
            grid.column()
                .all_reduce_sum_f64(&mut reduce_buf[..needed])?;
        }
        if grid.pb() > 1 {
            grid.row().all_reduce_sum_f64(&mut reduce_buf[..needed])?;
        }
        let inv_volume = 1.0 / *volume;
        let out_data = out.data_mut();
        for (dst, &value) in out_data[..needed].iter_mut().zip(reduce_buf.iter()) {
            *dst = value * inv_volume;
        }
        Ok(())
    }

    /// Compute the smooth valence density and zero-pad it to the dense box,
    /// overwriting `out`.
    ///
    /// # Errors
    ///
    /// Returns a shape error for a wrong dense box, and propagates the errors
    /// of [`Self::compute_coarse`] (including
    /// [`PlanewaveError::OccupiedBandNotLocal`]) and [`BoxMap::coarse_to_dense`].
    pub fn compute_dense(
        &mut self,
        engine: &mut CpuEngine,
        psi: &WaveBlock<T>,
        weights: &[Vec<f64>],
        out: &mut RealField,
    ) -> Result<(), PlanewaveError> {
        if out.box_() != self.dense {
            return Err(PlanewaveError::ShapeMismatch {
                what: "dense density box",
                expected: self.dense.len(),
                actual: out.box_().len(),
            });
        }
        let ncomp = out.ncomp();
        let need_new = self
            .coarse_scratch
            .as_ref()
            .is_none_or(|field| field.ncomp() != ncomp);
        if need_new {
            self.coarse_scratch = Some(RealField::zeros(self.coarse, ncomp)?);
        }
        let mut coarse = self
            .coarse_scratch
            .take()
            .ok_or(PlanewaveError::InvalidData {
                what: "coarse density scratch",
            })?;
        let result = self
            .compute_coarse(engine, psi, weights, &mut coarse)
            .and_then(|()| self.box_map.coarse_to_dense(engine, &coarse, out));
        self.coarse_scratch = Some(coarse);
        result
    }
}

impl<T: WaveScalar> GatherState<T> {
    fn ensure_serial_block(&mut self, psi: &WaveBlock<T>) -> Result<(), PlanewaveError> {
        let spinor = psi.spinor();
        let slots_len = self.slots.len();
        for (slot, count) in self.local_counts.iter_mut().enumerate().take(slots_len) {
            *count = psi.band_local(slot);
        }
        let rebuild = match &self.serial_block {
            Some(block) => {
                block.spinor() != spinor
                    || block.sphere() != psi.sphere()
                    || block.slots() != self.slots.as_slice()
                    || (0..slots_len).any(|slot| block.band_local(slot) != self.local_counts[slot])
            }
            None => true,
        };
        if rebuild {
            let (block_size, gamma_pairs) = match psi.sphere() {
                GSphere::Full => (1, false),
                GSphere::RealGamma => (2, true),
            };
            let band_map = BandMap::block_cyclic(
                &self.local_counts,
                &self.serial_grid,
                block_size,
                gamma_pairs,
            )?;
            let block = WaveBlock::zeros(
                self.slots.clone(),
                psi.sphere(),
                spinor,
                Arc::clone(&self.serial_grid),
                Arc::clone(&self.serial_g_map),
                band_map,
            )?;
            self.serial_block = Some(block);
            if self.serial_weights.len() != slots_len {
                self.serial_weights.resize_with(slots_len, Vec::new);
            }
            for slot in 0..slots_len {
                if self.serial_weights[slot].len() != self.local_counts[slot] {
                    self.serial_weights[slot].resize(self.local_counts[slot], T::zero());
                }
            }
        }
        Ok(())
    }

    fn update_counts(&mut self, spinor: usize) -> (usize, usize) {
        let mut max_send = 0usize;
        let mut max_recv = 0usize;
        for owners in &mut self.slot_owners {
            let local_count = owners.counts[self.rank_g] * spinor;
            let mut send_disp = 0usize;
            for dst in 0..self.pg {
                owners.send_counts[dst] = local_count;
                owners.send_displs[dst] = send_disp;
                send_disp += local_count;
            }
            let mut recv_disp = 0usize;
            for src in 0..self.pg {
                let count = owners.counts[src] * spinor;
                owners.recv_counts[src] = count;
                owners.recv_displs[src] = recv_disp;
                recv_disp += count;
            }
            max_send = max_send.max(send_disp);
            max_recv = max_recv.max(recv_disp);
        }
        (max_send, max_recv)
    }

    fn gather_into_serial_block(
        &mut self,
        grid: &ProcessGrid,
        psi: &WaveBlock<T>,
        weights: &[Vec<f64>],
    ) -> Result<(), PlanewaveError> {
        let spinor = psi.spinor();
        let pg = self.pg;
        let rank_g = self.rank_g;
        let slots_len = self.slots.len();
        let block_shape = psi.data().shape();
        let g_max_orig = block_shape[0];
        let band_cap_orig = block_shape[2];
        let block_data = psi.data_slice();

        let GatherState {
            slot_owners,
            send_buf,
            recv_buf,
            serial_block,
            serial_weights,
            ..
        } = self;
        let serial_block = serial_block.as_mut().ok_or(PlanewaveError::InvalidData {
            what: "serial density block",
        })?;
        let serial_shape = serial_block.data().shape();
        let g_max_serial = serial_shape[0];
        let band_cap_serial = serial_shape[2];
        for slot in 0..slots_len {
            let owners = &slot_owners[slot];
            let local_bands = psi.band_owner().local_slot(slot);
            let local_g = owners.counts[rank_g];
            if local_g != psi.n_g()[slot] {
                return Err(PlanewaveError::IncompatibleBlocks {
                    what: "GMap local row count",
                });
            }
            let slot_weights = &weights[slot];
            for (band, &global_band) in local_bands.iter().enumerate() {
                let weight = if global_band % pg == rank_g {
                    slot_weights[global_band]
                } else {
                    0.0
                };
                serial_weights[slot][band] = T::from_f64(weight);

                for &base in &owners.send_displs {
                    for spin_axis in 0..spinor {
                        for row in 0..local_g {
                            let src = row
                                + g_max_orig * (spin_axis + spinor * (band + band_cap_orig * slot));
                            let value = block_data[src];
                            send_buf[base + row + local_g * spin_axis] =
                                Complex64::new(value.re.to_f64(), value.im.to_f64());
                        }
                    }
                }
                let send_len = owners.send_displs[pg - 1] + owners.send_counts[pg - 1];
                let recv_len = owners.recv_displs[pg - 1] + owners.recv_counts[pg - 1];
                grid.column().all_to_all_v_c64(
                    &send_buf[..send_len],
                    &owners.send_counts,
                    &owners.send_displs,
                    &mut recv_buf[..recv_len],
                    &owners.recv_counts,
                    &owners.recv_displs,
                )?;
                let serial_data = serial_block.data_mut();
                for src in 0..pg {
                    let list = &owners.global_by_owner[src];
                    let n_src_g = owners.counts[src];
                    let offset = owners.recv_displs[src];
                    for spin_axis in 0..spinor {
                        for k in 0..n_src_g {
                            let global_g = list[k];
                            let dst = global_g
                                + g_max_serial
                                    * (spin_axis + spinor * (band + band_cap_serial * slot));
                            let value = recv_buf[offset + k + n_src_g * spin_axis];
                            serial_data[dst] =
                                Complex::new(T::from_f64(value.re), T::from_f64(value.im));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn compute(
        &mut self,
        engine: &mut CpuEngine,
        grid: &ProcessGrid,
        psi: &WaveBlock<T>,
        weights: &[Vec<f64>],
        scratch: &mut TypedTensor<T>,
    ) -> Result<(), PlanewaveError> {
        self.ensure_serial_block(psi)?;
        let spinor = psi.spinor();
        let (max_send, max_recv) = self.update_counts(spinor);
        if self.send_buf.len() < max_send {
            self.send_buf.resize(max_send, Complex64::new(0.0, 0.0));
        }
        if self.recv_buf.len() < max_recv {
            self.recv_buf.resize(max_recv, Complex64::new(0.0, 0.0));
        }
        let total_local_bands: usize = (0..self.slots.len()).map(|s| psi.band_local(s)).sum();
        if total_local_bands > 0 {
            self.gather_into_serial_block(grid, psi, weights)?;
            let block = self
                .serial_block
                .as_ref()
                .ok_or(PlanewaveError::InvalidData {
                    what: "serial density block",
                })?;
            self.serial_fft
                .accumulate_density(engine, block, &self.serial_weights, scratch)?;
        }
        Ok(())
    }
}
