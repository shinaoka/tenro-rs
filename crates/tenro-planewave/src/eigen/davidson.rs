#![allow(clippy::needless_range_loop)]
//! Block Davidson over the T0.5 traits.

use crate::eigen::dense::SharedEngine;
use crate::eigen::error::{EigenError, Result};
use crate::eigen::linalg::{SubspaceLinalg, is_identity_like};
use crate::eigen::scalar::{RealScalar, c_conj, c_div_real, c_new, c_scale, c_sub, c_zero};
use crate::eigen::traits::{BlockMetric, BlockOperator};
use crate::eigen::types::{GSphere, KsId, RitzValues, SubspaceBlock, Tensor, WaveBlock};

/// Options of one Davidson solve.
#[derive(Clone, Debug)]
pub struct DavidsonOptions {
    /// Number of requested (wanted) bands per slot.
    pub n_band: usize,
    /// Added bands beyond the requested ones, with their own looser tolerance.
    pub n_added: usize,
    /// Residual norm tolerance of the requested bands.
    pub tol_wanted: f64,
    /// Residual norm tolerance of the added bands.
    pub tol_added: f64,
    /// Maximum number of Davidson iterations.
    pub max_iter: usize,
    /// Maximum subspace width including added bands and expansion vectors.
    /// `None` uses `min(2 * (n_band + n_added), dimension)` per slot, which is
    /// also the smallest accepted value: one block of residuals must fit.
    pub max_subspace: Option<usize>,
    /// Deterministic seed for the random start vectors that fill a short basis.
    pub seed: u64,
    /// Whether the operator has a non-trivial overlap `S` (`S != 1`).
    pub has_overlap: bool,
}

impl DavidsonOptions {
    /// Options with the given number of requested bands and defaults for the
    /// rest (`n_added = 0`, residual tolerance `1e-10` for requested bands,
    /// `1e-6` for added bands, 100 iterations, no overlap, seed 1).
    pub fn new(n_band: usize) -> Self {
        Self {
            n_band,
            n_added: 0,
            tol_wanted: 1e-10,
            tol_added: 1e-6,
            max_iter: 100,
            max_subspace: None,
            seed: 1,
            has_overlap: false,
        }
    }
}

/// Result of one band.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BandResult {
    /// Stable band identity through locking, restart and warm start.
    pub identity: usize,
    /// Ritz value.
    pub value: f64,
    /// Residual norm computed from the stored `H Phi` and `S Phi`.
    pub residual_norm: f64,
    /// Whether the residual norm met the tolerance of this band.
    pub converged: bool,
}

/// Result of one k/spin slot, bands sorted by Ritz value.
#[derive(Clone, Debug)]
pub struct SlotResult {
    /// Slot identity.
    pub slot: KsId,
    /// Per-band results, sorted ascending by Ritz value.
    pub bands: Vec<BandResult>,
    /// Whether every band (requested and added) converged.
    pub converged: bool,
}

/// Result of a Davidson solve.
#[derive(Clone, Debug)]
pub struct DavidsonResult<T: RealScalar> {
    /// Ritz vectors per original slot, `n_band + n_added` active columns.
    pub ritz: WaveBlock<T>,
    /// Per-slot band results in the original slot order.
    pub slots: Vec<SlotResult>,
    /// Number of Davidson iterations performed.
    pub iterations: usize,
    /// Total number of near-zero directions dropped by the orthonormalizations
    /// and by the generalized projected solves. A dependent direction that stays
    /// in the basis is counted in each projected solve that drops it.
    pub dropped_directions: usize,
    /// Whether every slot converged.
    pub all_converged: bool,
}

struct SlotState {
    initialized: bool,
    identities: Vec<usize>,
    previous_identities: Vec<usize>,
    values: Vec<f64>,
    residual_norms: Vec<f64>,
    converged: Vec<bool>,
    used: Vec<bool>,
}

impl SlotState {
    fn new(n_total: usize) -> Self {
        Self {
            initialized: false,
            identities: (0..n_total).collect(),
            previous_identities: vec![0; n_total],
            values: vec![0.0; n_total],
            residual_norms: vec![0.0; n_total],
            converged: vec![false; n_total],
            used: vec![false; n_total],
        }
    }
}

/// Reusable block Davidson solver with preallocated workspaces.
pub struct DavidsonSolver<T: RealScalar> {
    options: DavidsonOptions,
    n_total: usize,
    n_band: usize,
    original_slots: Vec<KsId>,
    original_n_g: Vec<usize>,
    original_dims: Vec<usize>,
    n_spinor: usize,
    sphere: GSphere,
    orig_n_slots: usize,
    max_cap: usize,
    max_subspace_by_orig: Vec<usize>,
    active_orig: Vec<usize>,
    // Working basis and rotated Ritz vectors.
    v: WaveBlock<T>,
    hv: WaveBlock<T>,
    sv: Option<WaveBlock<T>>,
    phi: WaveBlock<T>,
    hphi: WaveBlock<T>,
    sphi: Option<WaveBlock<T>>,
    old_phi: WaveBlock<T>,
    old_sphi: Option<WaveBlock<T>>,
    res_v: WaveBlock<T>,
    new_v: WaveBlock<T>,
    new_hv: WaveBlock<T>,
    new_sv: Option<WaveBlock<T>>,
    scratch_v: WaveBlock<T>,
    scratch_hv: WaveBlock<T>,
    scratch_sv: Option<WaveBlock<T>>,
    // Subspace blocks (replicated in 2a).
    h_proj: SubspaceBlock<T>,
    s_proj: SubspaceBlock<T>,
    z_block: SubspaceBlock<T>,
    c_block: SubspaceBlock<T>,
    gram_tmp: SubspaceBlock<T>,
    ritz_values: RitzValues,
    norms_tensor: Tensor<T>,
    diag_h: Tensor<T>,
    diag_s: Option<Tensor<T>>,
    engine: SharedEngine,
    linalg: SubspaceLinalg<T>,
    slot_states: Vec<SlotState>,
    remove_list: Vec<usize>,
    restart_list: Vec<usize>,
    unconverged_positions: Vec<usize>,
    result: DavidsonResult<T>,
    dropped_total: usize,
    iterations: usize,
}

fn reset_wave_metadata<T: RealScalar>(
    block: &mut WaveBlock<T>,
    slots: &[KsId],
    n_g: &[usize],
    dim: &[usize],
) {
    block.slots.clear();
    block.slots.extend_from_slice(slots);
    block.n_g.clear();
    block.n_g.extend_from_slice(n_g);
    block.dim.clear();
    block.dim.extend_from_slice(dim);
    block.n_band.clear();
    block.n_band.resize(slots.len(), 0);
}

fn reset_subspace_metadata<T: RealScalar>(block: &mut SubspaceBlock<T>, n_slots: usize) {
    block.n_rows.clear();
    block.n_rows.resize(n_slots, 0);
    block.n_cols.clear();
    block.n_cols.resize(n_slots, 0);
}

fn zero_subspace_slot<T: RealScalar>(block: &mut SubspaceBlock<T>, slot: usize) {
    for col in 0..block.max_cols {
        for row in 0..block.max_rows {
            block.set(slot, row, col, c_zero());
        }
    }
}

fn copy_columns<T: RealScalar>(
    dst: &mut WaveBlock<T>,
    dst_slot: usize,
    dst_band: usize,
    src: &WaveBlock<T>,
    src_slot: usize,
    src_band: usize,
    n_cols: usize,
) {
    let rows = dst.rows_alloc();
    for col in 0..n_cols {
        let s = src.column(src_slot, src_band + col);
        let d = dst.column_mut(dst_slot, dst_band + col);
        d[..rows].copy_from_slice(&s[..rows]);
    }
}

/// Copy the leading `q x q` block of one slot.
fn copy_projected<T: RealScalar>(
    dst: &mut SubspaceBlock<T>,
    src: &SubspaceBlock<T>,
    slot: usize,
    q: usize,
) {
    for col in 0..q {
        for row in 0..q {
            dst.set(slot, row, col, src.get(slot, row, col));
        }
    }
}

/// Copy the valid rows of the caller's columns and zero the padding. The two
/// blocks may be allocated with different row spacing.
fn copy_start_columns<T: RealScalar>(
    dst: &mut WaveBlock<T>,
    start: &WaveBlock<T>,
    slot: usize,
    n_cols: usize,
) {
    let n_g = start.n_g[slot];
    let (dst_stride, src_stride) = (dst.n_g_max(), start.n_g_max());
    for band in 0..n_cols {
        let src = start.column(slot, band);
        let out = dst.column_mut(slot, band);
        out.fill(c_zero());
        for spinor in 0..start.n_spinor {
            let (d, s) = (dst_stride * spinor, src_stride * spinor);
            out[d..d + n_g].copy_from_slice(&src[s..s + n_g]);
        }
    }
}

fn compact_norms_column<T: RealScalar>(tensor: &mut Tensor<T>, index: usize) {
    let n_band = tensor.shape[0];
    let n_slots = tensor.shape[1];
    if index + 1 < n_slots {
        for slot in index..(n_slots - 1) {
            for band in 0..n_band {
                let dst = band + n_band * slot;
                let src = band + n_band * (slot + 1);
                tensor.data[dst] = tensor.data[src];
            }
        }
    }
    let last_slot = n_slots - 1;
    for band in 0..n_band {
        tensor.data[band + n_band * last_slot] = T::zero();
    }
    tensor.shape[1] = n_slots - 1;
}

fn hash_u64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn random_unit<T: RealScalar>(
    seed: u64,
    orig_slot: usize,
    round: usize,
    band: usize,
    row: usize,
    component: u64,
) -> T {
    let key = seed
        ^ (orig_slot as u64).wrapping_mul(0x9e3779b97f4a7c15)
        ^ (round as u64).wrapping_mul(0xbf58476d1ce4e5b9)
        ^ (band as u64).wrapping_mul(0x94d049bb133111eb)
        ^ (row as u64).wrapping_mul(0xd6e8feb86659fd93)
        ^ component.wrapping_mul(0xa0761d6478bd642f);
    let bits = hash_u64(key);
    // Map to [-1, 1).
    let unit = ((bits >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    T::from_f64(2.0 * unit - 1.0)
}

impl<T: RealScalar> DavidsonSolver<T> {
    /// Allocate the solver and its workspaces for `start` and `options`.
    ///
    /// The subspace algebra runs on the caller's `engine`; pass the handle the
    /// metric uses, so that both share one thread team.
    ///
    /// # Errors
    ///
    /// [`EigenError::Unsupported`] for a half-sphere block,
    /// [`EigenError::TooManyBands`] for more bands than the dimension of a
    /// slot, [`EigenError::SubspaceTooSmall`] when no residual block fits, and
    /// [`EigenError::InvalidInput`] for other invalid options.
    pub fn new(
        options: DavidsonOptions,
        engine: SharedEngine,
        start: &WaveBlock<T>,
    ) -> Result<Self> {
        if start.sphere == GSphere::RealGamma {
            return Err(EigenError::Unsupported {
                context: "DavidsonSolver::new",
                feature: "real wavefunctions on the half sphere (GSphere::RealGamma)",
            });
        }
        if start.n_slots() == 0 {
            return Err(EigenError::InvalidInput {
                context: "DavidsonOptions",
                message: "start block has no slots".to_string(),
            });
        }
        if options.n_band == 0 {
            return Err(EigenError::InvalidInput {
                context: "DavidsonOptions::n_band",
                message: "number of requested bands must be positive".to_string(),
            });
        }
        if !(options.tol_wanted.is_finite() && options.tol_wanted > 0.0) {
            return Err(EigenError::InvalidInput {
                context: "DavidsonOptions::tol_wanted",
                message: "tolerance must be finite and positive".to_string(),
            });
        }
        if !(options.tol_added.is_finite() && options.tol_added > 0.0) {
            return Err(EigenError::InvalidInput {
                context: "DavidsonOptions::tol_added",
                message: "tolerance must be finite and positive".to_string(),
            });
        }
        if options.max_iter == 0 {
            return Err(EigenError::InvalidInput {
                context: "DavidsonOptions::max_iter",
                message: "maximum iterations must be positive".to_string(),
            });
        }
        if start.n_spinor != 1 && start.n_spinor != 2 {
            return Err(EigenError::InvalidInput {
                context: "WaveBlock::n_spinor",
                message: "spinor axis must be 1 or 2".to_string(),
            });
        }
        let n_total = options.n_band + options.n_added;
        let n_band_options = options.n_band;
        let orig_n_slots = start.n_slots();
        let mut max_subspace_by_orig = Vec::with_capacity(orig_n_slots);
        for (slot, &dim) in start.dim.iter().enumerate() {
            if n_total > dim {
                return Err(EigenError::TooManyBands {
                    slot: start.slots[slot],
                    requested: n_total,
                    dimension: dim,
                });
            }
            // One block of residuals must fit, up to the dimension.
            let required = (2 * n_total).min(dim);
            let max_sub = options.max_subspace.unwrap_or(required).min(dim);
            if max_sub < required {
                return Err(EigenError::SubspaceTooSmall {
                    slot: start.slots[slot],
                    max_subspace: max_sub,
                    required,
                });
            }
            if start.n_band[slot] > max_sub {
                return Err(EigenError::InvalidInput {
                    context: "start block width",
                    message: "start block has more active columns than the maximum subspace"
                        .to_string(),
                });
            }
            max_subspace_by_orig.push(max_sub);
        }
        let max_cap = max_subspace_by_orig
            .iter()
            .copied()
            .max()
            .unwrap_or(n_total);
        let n_g_max = start.n_g_max();
        let slots = start.slots.clone();
        let n_g = start.n_g.clone();
        let dims = start.dim.clone();
        let sphere = start.sphere;
        let n_spinor = start.n_spinor;

        let v = WaveBlock::new(slots.clone(), n_g.clone(), n_spinor, max_cap, sphere);
        let hv = WaveBlock::new(slots.clone(), n_g.clone(), n_spinor, max_cap, sphere);
        let sv = if options.has_overlap {
            Some(WaveBlock::new(
                slots.clone(),
                n_g.clone(),
                n_spinor,
                max_cap,
                sphere,
            ))
        } else {
            None
        };
        let phi = WaveBlock::new(slots.clone(), n_g.clone(), n_spinor, max_cap, sphere);
        let hphi = WaveBlock::new(slots.clone(), n_g.clone(), n_spinor, max_cap, sphere);
        let sphi = if options.has_overlap {
            Some(WaveBlock::new(
                slots.clone(),
                n_g.clone(),
                n_spinor,
                max_cap,
                sphere,
            ))
        } else {
            None
        };
        let old_phi = WaveBlock::new(slots.clone(), n_g.clone(), n_spinor, max_cap, sphere);
        let old_sphi = if options.has_overlap {
            Some(WaveBlock::new(
                slots.clone(),
                n_g.clone(),
                n_spinor,
                max_cap,
                sphere,
            ))
        } else {
            None
        };
        let res_v = WaveBlock::new(slots.clone(), n_g.clone(), n_spinor, max_cap, sphere);
        let new_v = WaveBlock::new(slots.clone(), n_g.clone(), n_spinor, max_cap, sphere);
        let new_hv = WaveBlock::new(slots.clone(), n_g.clone(), n_spinor, max_cap, sphere);
        let new_sv = if options.has_overlap {
            Some(WaveBlock::new(
                slots.clone(),
                n_g.clone(),
                n_spinor,
                max_cap,
                sphere,
            ))
        } else {
            None
        };
        let scratch_v = WaveBlock::new(slots.clone(), n_g.clone(), n_spinor, max_cap, sphere);
        let scratch_hv = WaveBlock::new(slots.clone(), n_g.clone(), n_spinor, max_cap, sphere);
        let scratch_sv = if options.has_overlap {
            Some(WaveBlock::new(
                slots.clone(),
                n_g.clone(),
                n_spinor,
                max_cap,
                sphere,
            ))
        } else {
            None
        };

        let h_proj = SubspaceBlock::zeros(orig_n_slots, max_cap, max_cap);
        let s_proj = SubspaceBlock::zeros(orig_n_slots, max_cap, max_cap);
        let z_block = SubspaceBlock::zeros(orig_n_slots, max_cap, max_cap);
        let c_block = SubspaceBlock::zeros(orig_n_slots, max_cap, max_cap);
        let gram_tmp = SubspaceBlock::zeros(orig_n_slots, max_cap, max_cap);
        let ritz_values = RitzValues::new(orig_n_slots, n_total);
        let norms_tensor = Tensor::zeros(vec![n_total, orig_n_slots]);
        let diag_h = Tensor::zeros(vec![n_g_max, n_spinor, orig_n_slots]);
        let diag_s = if options.has_overlap {
            Some(Tensor::zeros(vec![n_g_max, n_spinor, orig_n_slots]))
        } else {
            None
        };

        let mut result_ritz = WaveBlock::new(slots.clone(), n_g.clone(), n_spinor, n_total, sphere);
        result_ritz.n_band.fill(n_total);
        let mut result_slots = Vec::with_capacity(orig_n_slots);
        for &slot in &slots {
            result_slots.push(SlotResult {
                slot,
                bands: vec![BandResult::default(); n_total],
                converged: false,
            });
        }
        let result = DavidsonResult {
            ritz: result_ritz,
            slots: result_slots,
            iterations: 0,
            dropped_directions: 0,
            all_converged: false,
        };
        let slot_states = (0..orig_n_slots).map(|_| SlotState::new(n_total)).collect();
        let mut active_orig = Vec::with_capacity(orig_n_slots);
        active_orig.extend(0..orig_n_slots);
        let remove_list = Vec::with_capacity(orig_n_slots);
        let restart_list = Vec::with_capacity(orig_n_slots);
        let unconverged_positions = Vec::with_capacity(n_total);

        Ok(Self {
            options,
            n_total,
            n_band: n_band_options,
            original_slots: slots,
            original_n_g: n_g,
            original_dims: dims,
            n_spinor,
            sphere,
            orig_n_slots,
            max_cap,
            max_subspace_by_orig,
            active_orig,
            v,
            hv,
            sv,
            phi,
            hphi,
            sphi,
            old_phi,
            old_sphi,
            res_v,
            new_v,
            new_hv,
            new_sv,
            scratch_v,
            scratch_hv,
            scratch_sv,
            h_proj,
            s_proj,
            z_block,
            c_block,
            gram_tmp,
            ritz_values,
            norms_tensor,
            diag_h,
            diag_s,
            engine,
            linalg: SubspaceLinalg::new(max_cap),
            slot_states,
            remove_list,
            restart_list,
            unconverged_positions,
            result,
            dropped_total: 0,
            iterations: 0,
        })
    }

    /// Result of the last solve.
    pub fn result(&self) -> &DavidsonResult<T> {
        &self.result
    }

    fn reset_for_solve(&mut self, start: &WaveBlock<T>) -> Result<()> {
        if start.slots != self.original_slots
            || start.n_g != self.original_n_g
            || start.n_spinor != self.n_spinor
            || start.sphere != self.sphere
        {
            return Err(EigenError::DimensionMismatch {
                context: "DavidsonSolver::solve start layout",
                expected: self.orig_n_slots,
                actual: start.n_slots(),
            });
        }
        for slot in 0..self.orig_n_slots {
            if start.n_band[slot] > self.max_subspace_by_orig[slot] {
                return Err(EigenError::InvalidInput {
                    context: "start block width",
                    message: "start block has more active columns than the maximum subspace"
                        .to_string(),
                });
            }
        }
        self.active_orig.clear();
        self.active_orig.extend(0..self.orig_n_slots);
        self.dropped_total = 0;
        self.iterations = 0;
        self.result.iterations = 0;
        self.result.dropped_directions = 0;
        self.result.all_converged = false;
        for (slot, state) in self.slot_states.iter_mut().enumerate() {
            state.initialized = false;
            for j in 0..self.n_total {
                state.identities[j] = j;
                state.previous_identities[j] = j;
                state.values[j] = 0.0;
                state.residual_norms[j] = 0.0;
                state.converged[j] = false;
                state.used[j] = false;
            }
            for band in &mut self.result.slots[slot].bands {
                *band = BandResult::default();
            }
            self.result.slots[slot].converged = false;
        }
        self.result.ritz.n_band.fill(self.n_total);
        // Reset metadata of every working block to all original slots.
        reset_wave_metadata(
            &mut self.v,
            &self.original_slots,
            &self.original_n_g,
            &self.original_dims,
        );
        reset_wave_metadata(
            &mut self.hv,
            &self.original_slots,
            &self.original_n_g,
            &self.original_dims,
        );
        reset_wave_metadata(
            &mut self.phi,
            &self.original_slots,
            &self.original_n_g,
            &self.original_dims,
        );
        reset_wave_metadata(
            &mut self.hphi,
            &self.original_slots,
            &self.original_n_g,
            &self.original_dims,
        );
        reset_wave_metadata(
            &mut self.old_phi,
            &self.original_slots,
            &self.original_n_g,
            &self.original_dims,
        );
        reset_wave_metadata(
            &mut self.res_v,
            &self.original_slots,
            &self.original_n_g,
            &self.original_dims,
        );
        reset_wave_metadata(
            &mut self.new_v,
            &self.original_slots,
            &self.original_n_g,
            &self.original_dims,
        );
        reset_wave_metadata(
            &mut self.new_hv,
            &self.original_slots,
            &self.original_n_g,
            &self.original_dims,
        );
        reset_wave_metadata(
            &mut self.scratch_v,
            &self.original_slots,
            &self.original_n_g,
            &self.original_dims,
        );
        reset_wave_metadata(
            &mut self.scratch_hv,
            &self.original_slots,
            &self.original_n_g,
            &self.original_dims,
        );
        if let Some(ref mut block) = self.sv {
            reset_wave_metadata(
                block,
                &self.original_slots,
                &self.original_n_g,
                &self.original_dims,
            );
        }
        if let Some(ref mut block) = self.sphi {
            reset_wave_metadata(
                block,
                &self.original_slots,
                &self.original_n_g,
                &self.original_dims,
            );
        }
        if let Some(ref mut block) = self.old_sphi {
            reset_wave_metadata(
                block,
                &self.original_slots,
                &self.original_n_g,
                &self.original_dims,
            );
        }
        if let Some(ref mut block) = self.new_sv {
            reset_wave_metadata(
                block,
                &self.original_slots,
                &self.original_n_g,
                &self.original_dims,
            );
        }
        if let Some(ref mut block) = self.scratch_sv {
            reset_wave_metadata(
                block,
                &self.original_slots,
                &self.original_n_g,
                &self.original_dims,
            );
        }
        reset_subspace_metadata(&mut self.h_proj, self.orig_n_slots);
        reset_subspace_metadata(&mut self.s_proj, self.orig_n_slots);
        reset_subspace_metadata(&mut self.z_block, self.orig_n_slots);
        reset_subspace_metadata(&mut self.c_block, self.orig_n_slots);
        reset_subspace_metadata(&mut self.gram_tmp, self.orig_n_slots);
        self.ritz_values.n_band.clear();
        self.ritz_values.n_band.resize(self.orig_n_slots, 0);
        self.ritz_values.dropped.clear();
        self.ritz_values.dropped.resize(self.orig_n_slots, 0);
        self.norms_tensor.shape[0] = self.n_total;
        self.norms_tensor.shape[1] = self.orig_n_slots;
        self.norms_tensor.data.fill(T::zero());
        Ok(())
    }

    /// Run Davidson from `start`, reusing all workspaces.
    pub fn solve<M: BlockMetric<T>, O: BlockOperator<T>>(
        &mut self,
        metric: &M,
        operator: &mut O,
        start: &WaveBlock<T>,
    ) -> Result<()> {
        self.reset_for_solve(start)?;
        // Copy the start columns into the working basis.
        for slot in 0..self.orig_n_slots {
            let active = start.n_band[slot];
            self.v.n_band[slot] = active;
            self.hv.n_band[slot] = active;
            if let Some(ref mut sv) = self.sv {
                sv.n_band[slot] = active;
            }
            copy_start_columns(&mut self.v, start, slot, active);
        }
        self.v.zero_unused_columns();
        // Apply H and S to the start columns.
        {
            let Self { v, hv, sv, .. } = self;
            operator.apply(v, hv, sv.as_mut())?;
        }
        // Compute diagonals once for the original slots.
        {
            let Self { diag_h, diag_s, .. } = self;
            operator.diagonals(&self.original_slots, diag_h, diag_s.as_mut())?;
        }

        // Initial S-orthonormalization of the start basis.
        {
            let Self {
                v,
                hv,
                sv,
                scratch_v,
                scratch_hv,
                scratch_sv,
                gram_tmp,
                c_block,
                engine,
                linalg,
                dropped_total,
                active_orig,
                ..
            } = self;
            let n_active = active_orig.len();
            let s_ref = sv.as_ref().map_or(&*v, |s| s);
            metric.gram(v, s_ref, gram_tmp)?;
            for slot in 0..n_active {
                let p = v.n_band[slot];
                if p == 0 {
                    c_block.n_rows[slot] = 0;
                    c_block.n_cols[slot] = 0;
                    continue;
                }
                let ks = v.slots[slot];
                let mut dropped_here = 0usize;
                linalg.orthonormalize_slot(
                    &mut engine.borrow_mut(),
                    gram_tmp,
                    slot,
                    p,
                    ks,
                    c_block,
                    &mut dropped_here,
                )?;
                *dropped_total += dropped_here;
            }
            // Rotate the three sets with the same orthonormalization transform.
            metric.rotate(v, c_block, scratch_v)?;
            metric.rotate(hv, c_block, scratch_hv)?;
            if let (Some(sv), Some(sv_out)) = (sv.as_ref(), scratch_sv.as_mut()) {
                metric.rotate(sv, c_block, sv_out)?;
            }
            std::mem::swap(v, scratch_v);
            std::mem::swap(hv, scratch_hv);
            if let (Some(sv), Some(scratch)) = (sv.as_mut(), scratch_sv.as_mut()) {
                std::mem::swap(sv, scratch);
            }
            v.zero_unused_columns();
            hv.zero_unused_columns();
            if let Some(sv) = sv.as_mut() {
                sv.zero_unused_columns();
            }
        }

        // Fill a short or rank-deficient basis up to n_total with random vectors.
        let mut fill_round = 0usize;
        loop {
            let n_active = self.active_orig.len();
            let mut any_missing = false;
            for slot in 0..n_active {
                if self.v.n_band[slot] < self.n_total {
                    any_missing = true;
                }
            }
            if !any_missing {
                break;
            }
            if fill_round >= 16 * self.max_cap.max(1) {
                let slot = (0..n_active)
                    .find(|&slot| self.v.n_band[slot] < self.n_total)
                    .unwrap_or(0);
                let orig = self.active_orig[slot];
                return Err(EigenError::RankDeficientStart {
                    slot: self.original_slots[orig],
                    needed: self.n_total,
                    got: self.v.n_band[slot],
                });
            }
            {
                let n_total = self.n_total;
                let seed = self.options.seed;
                let Self {
                    v,
                    hv,
                    sv,
                    new_v,
                    new_hv,
                    new_sv,
                    scratch_v,
                    scratch_hv,
                    scratch_sv,
                    gram_tmp,
                    c_block,
                    engine,
                    linalg,
                    dropped_total,
                    active_orig,
                    original_slots,
                    original_n_g,
                    ..
                } = self;
                let n_active = active_orig.len();
                for slot in 0..n_active {
                    let missing = n_total.saturating_sub(v.n_band[slot]);
                    new_v.n_band[slot] = missing;
                    new_hv.n_band[slot] = missing;
                    if let Some(block) = new_sv.as_mut() {
                        block.n_band[slot] = missing;
                    }
                    let orig = active_orig[slot];
                    let rows = v.rows_alloc();
                    let g_max = v.n_g_max();
                    let g_valid = original_n_g[orig];
                    let n_spinor = v.n_spinor;
                    for band in 0..missing {
                        let col = new_v.column_mut(slot, band);
                        col.fill(c_zero());
                        for spinor in 0..n_spinor {
                            for g in 0..g_valid {
                                let r = g + g_max * spinor;
                                let re = random_unit::<T>(
                                    seed,
                                    orig,
                                    fill_round,
                                    v.n_band[slot] + band,
                                    r,
                                    0,
                                );
                                let im = random_unit::<T>(
                                    seed,
                                    orig,
                                    fill_round,
                                    v.n_band[slot] + band,
                                    r,
                                    1,
                                );
                                col[r] = c_new(re, im);
                            }
                        }
                        let _ = rows;
                    }
                }
                new_v.zero_unused_columns();
                // Project the random block out of the current basis.
                let s_ref = sv.as_ref().map_or(&*v, |s| s);
                metric.gram(s_ref, new_v, gram_tmp)?;
                metric.rotate(v, gram_tmp, scratch_v)?;
                for slot in 0..n_active {
                    let width = new_v.n_band[slot];
                    for band in 0..width {
                        let rows = new_v.rows_alloc();
                        let dst = new_v.column_mut(slot, band);
                        let proj = scratch_v.column(slot, band);
                        for r in 0..rows {
                            dst[r] = c_sub(dst[r], proj[r]);
                        }
                    }
                }
                operator.apply(new_v, new_hv, new_sv.as_mut())?;
                // Orthonormalize the new block.
                let s_ref = new_sv.as_ref().map_or(&*new_v, |s| s);
                metric.gram(new_v, s_ref, gram_tmp)?;
                for slot in 0..n_active {
                    let p = new_v.n_band[slot];
                    let mut dropped_here = 0usize;
                    linalg.orthonormalize_slot(
                        &mut engine.borrow_mut(),
                        gram_tmp,
                        slot,
                        p,
                        original_slots[active_orig[slot]],
                        c_block,
                        &mut dropped_here,
                    )?;
                    *dropped_total += dropped_here;
                }
                metric.rotate(new_v, c_block, scratch_v)?;
                metric.rotate(new_hv, c_block, scratch_hv)?;
                if let (Some(sv_new), Some(sv_out)) = (new_sv.as_ref(), scratch_sv.as_mut()) {
                    metric.rotate(sv_new, c_block, sv_out)?;
                }
                std::mem::swap(new_v, scratch_v);
                std::mem::swap(new_hv, scratch_hv);
                if let (Some(sv_new), Some(scratch)) = (new_sv.as_mut(), scratch_sv.as_mut()) {
                    std::mem::swap(sv_new, scratch);
                }
                new_v.zero_unused_columns();
                new_hv.zero_unused_columns();
                if let Some(sv_new) = new_sv.as_mut() {
                    sv_new.zero_unused_columns();
                }
                // Append kept columns to the basis.
                for slot in 0..n_active {
                    let kept = new_v.n_band[slot];
                    if kept == 0 {
                        continue;
                    }
                    let old_m = v.n_band[slot];
                    copy_columns(v, slot, old_m, new_v, slot, 0, kept);
                    copy_columns(hv, slot, old_m, new_hv, slot, 0, kept);
                    if let (Some(sv), Some(new_sv)) = (sv.as_mut(), new_sv.as_ref()) {
                        copy_columns(sv, slot, old_m, new_sv, slot, 0, kept);
                    }
                    v.n_band[slot] = old_m + kept;
                    hv.n_band[slot] = old_m + kept;
                    if let Some(sv) = sv.as_mut() {
                        sv.n_band[slot] = old_m + kept;
                    }
                }
                v.zero_unused_columns();
                hv.zero_unused_columns();
                if let Some(sv) = sv.as_mut() {
                    sv.zero_unused_columns();
                }
            }
            fill_round += 1;
        }
        // Check rank after filling.
        for slot in 0..self.active_orig.len() {
            if self.v.n_band[slot] < self.n_total {
                let orig = self.active_orig[slot];
                return Err(EigenError::RankDeficientStart {
                    slot: self.original_slots[orig],
                    needed: self.n_total,
                    got: self.v.n_band[slot],
                });
            }
        }
        // Full projected Gram matrices of the initial basis.
        {
            let Self {
                v,
                hv,
                sv,
                h_proj,
                s_proj,
                ..
            } = self;
            metric.gram(v, hv, h_proj)?;
            let s_ref = sv.as_ref().map_or(&*v, |s| s);
            metric.gram(v, s_ref, s_proj)?;
        }

        // Main Davidson loop.
        for iter in 0..self.options.max_iter {
            if self.active_orig.is_empty() {
                break;
            }
            self.iterations = iter + 1;
            let n_active = self.active_orig.len();
            // Decide whether the projected overlap is the identity to tolerance.
            let mut generalized = false;
            for slot in 0..n_active {
                let p = self.v.n_band[slot];
                if !is_identity_like(&self.s_proj, slot, p) {
                    generalized = true;
                }
            }
            // Solve the projected problem.
            for slot in 0..n_active {
                let p = self.v.n_band[slot];
                self.z_block.n_rows[slot] = p;
                self.z_block.n_cols[slot] = self.n_total.min(p);
            }
            self.ritz_values.reset(self.n_total);
            if generalized {
                metric.solve(
                    &self.h_proj,
                    Some(&self.s_proj),
                    &mut self.z_block,
                    &mut self.ritz_values,
                )?;
            } else {
                metric.solve(&self.h_proj, None, &mut self.z_block, &mut self.ritz_values)?;
            }
            self.dropped_total += self.ritz_values.dropped[..n_active].iter().sum::<usize>();
            // Sort Ritz pairs ascending by value and keep Z in the same order.
            for slot in 0..n_active {
                let q = self.z_block.n_cols[slot];
                let p = self.z_block.n_rows[slot];
                for i in 0..q {
                    let mut best = i;
                    let mut best_val =
                        self.ritz_values.values[slot * self.ritz_values.max_band + i];
                    for j in (i + 1)..q {
                        let value = self.ritz_values.values[slot * self.ritz_values.max_band + j];
                        if value < best_val {
                            best = j;
                            best_val = value;
                        }
                    }
                    if best != i {
                        let vi = self.ritz_values.values[slot * self.ritz_values.max_band + i];
                        self.ritz_values.values[slot * self.ritz_values.max_band + i] = best_val;
                        self.ritz_values.values[slot * self.ritz_values.max_band + best] = vi;
                        for row in 0..p {
                            let a = self.z_block.get(slot, row, i);
                            let b = self.z_block.get(slot, row, best);
                            self.z_block.set(slot, row, i, b);
                            self.z_block.set(slot, row, best, a);
                        }
                    }
                }
            }
            // Rotate V, HV and SV with the same Z into Phi, HPhi and SPhi.
            {
                let Self {
                    v,
                    hv,
                    sv,
                    phi,
                    hphi,
                    sphi,
                    z_block,
                    ..
                } = self;
                metric.rotate(v, z_block, phi)?;
                metric.rotate(hv, z_block, hphi)?;
                if let (Some(sv), Some(sphi)) = (sv.as_ref(), sphi.as_mut()) {
                    metric.rotate(sv, z_block, sphi)?;
                }
            }
            // Residual R = H Phi - eps S Phi from the stored HPhi and SPhi.
            {
                let Self {
                    phi,
                    hphi,
                    sphi,
                    res_v,
                    ritz_values,
                    ..
                } = self;
                let n_active = phi.n_slots();
                let rows = phi.rows_alloc();
                for slot in 0..n_active {
                    let q = phi.n_band[slot];
                    res_v.n_band[slot] = q;
                    for band in 0..q {
                        let eps = ritz_values.values[slot * ritz_values.max_band + band];
                        let eps_t = T::from_f64(eps);
                        let h_col = hphi.column(slot, band);
                        let s_col = sphi
                            .as_ref()
                            .map_or_else(|| phi.column(slot, band), |s| s.column(slot, band));
                        let r_col = res_v.column_mut(slot, band);
                        for r in 0..rows {
                            r_col[r] = c_sub(h_col[r], c_scale(s_col[r], eps_t));
                        }
                    }
                }
                res_v.zero_unused_columns();
            }
            metric.norms_sq(&self.res_v, &mut self.norms_tensor)?;

            // Match identities and compute convergence status per band.
            let any_initialized = self
                .active_orig
                .iter()
                .any(|&orig| self.slot_states[orig].initialized);
            if any_initialized {
                let old_ref = self.old_sphi.as_ref().unwrap_or(&self.old_phi);
                metric.gram(&self.phi, old_ref, &mut self.gram_tmp)?;
            }
            for slot in 0..n_active {
                let orig = self.active_orig[slot];
                let state = &mut self.slot_states[orig];
                let q = self.z_block.n_cols[slot];
                let vals = self.ritz_values.slot_values(slot);
                for band in 0..q {
                    state.values[band] = vals[band];
                    let norm_sq = self.norms_tensor.data[band + self.n_total * slot].to_f64();
                    if !norm_sq.is_finite() || norm_sq < 0.0 {
                        return Err(EigenError::Backend {
                            operation: "norms_sq",
                            message: "non-finite residual norm".to_string(),
                        });
                    }
                    state.residual_norms[band] = norm_sq.sqrt();
                }
                if !state.initialized {
                    for band in 0..q {
                        state.identities[band] = band;
                    }
                    state.initialized = true;
                } else {
                    state.previous_identities[..q].copy_from_slice(&state.identities[..q]);
                    state.used[..q].fill(false);
                    for new_band in 0..q {
                        let mut best_old = 0usize;
                        let mut best_mag = -1.0f64;
                        for old_band in 0..q {
                            if state.used[old_band] {
                                continue;
                            }
                            let ov = self.gram_tmp.get(slot, new_band, old_band);
                            let mag =
                                ov.re.to_f64() * ov.re.to_f64() + ov.im.to_f64() * ov.im.to_f64();
                            if mag > best_mag {
                                best_mag = mag;
                                best_old = old_band;
                            }
                        }
                        state.used[best_old] = true;
                        state.identities[new_band] = state.previous_identities[best_old];
                    }
                }
                for band in 0..q {
                    let tol = if band < self.n_band {
                        self.options.tol_wanted
                    } else {
                        self.options.tol_added
                    };
                    state.converged[band] = state.residual_norms[band] <= tol;
                }
            }
            // Save the current Ritz vectors for the next identity match.
            {
                let Self {
                    phi,
                    sphi,
                    old_phi,
                    old_sphi,
                    ..
                } = self;
                let n_active = phi.n_slots();
                let rows = phi.rows_alloc();
                for slot in 0..n_active {
                    let q = phi.n_band[slot];
                    old_phi.n_band[slot] = q;
                    for band in 0..q {
                        old_phi.column_mut(slot, band)[..rows]
                            .copy_from_slice(&phi.column(slot, band)[..rows]);
                    }
                    if let (Some(sphi), Some(old_sphi)) = (sphi.as_ref(), old_sphi.as_mut()) {
                        old_sphi.n_band[slot] = q;
                        for band in 0..q {
                            old_sphi.column_mut(slot, band)[..rows]
                                .copy_from_slice(&sphi.column(slot, band)[..rows]);
                        }
                    }
                }
                old_phi.zero_unused_columns();
                if let Some(old_sphi) = old_sphi.as_mut() {
                    old_sphi.zero_unused_columns();
                }
            }

            // Finalize and remove converged slots.
            self.remove_list.clear();
            for slot in 0..n_active {
                let orig = self.active_orig[slot];
                let state = &self.slot_states[orig];
                let q = self.z_block.n_cols[slot];
                let converged_all = q == self.n_total && (0..q).all(|band| state.converged[band]);
                if converged_all {
                    // Copy Ritz vectors into the result block.
                    let rows = self.result.ritz.rows_alloc();
                    let src_base = self.phi.slot_base(slot);
                    let dst_base = self.result.ritz.slot_base(orig);
                    let len = rows * self.n_total;
                    let src = &self.phi.data[src_base..src_base + len];
                    let dst = &mut self.result.ritz.data[dst_base..dst_base + len];
                    dst.copy_from_slice(src);
                    self.result.ritz.n_band[orig] = self.n_total;
                    for band in 0..self.n_total {
                        self.result.slots[orig].bands[band] = BandResult {
                            identity: state.identities[band],
                            value: state.values[band],
                            residual_norm: state.residual_norms[band],
                            converged: state.converged[band],
                        };
                    }
                    self.result.slots[orig].converged = true;
                    self.remove_list.push(slot);
                }
            }
            if !self.remove_list.is_empty() {
                for idx in (0..self.remove_list.len()).rev() {
                    let slot = self.remove_list[idx];
                    self.remove_active_slot(slot);
                }
            }
            if self.active_orig.is_empty() {
                break;
            }

            self.restart_full_slots(metric)?;

            // Build the expansion block from preconditioned residuals.
            let mut total_new = 0usize;
            {
                let n_active = self.active_orig.len();
                let rows = self.new_v.rows_alloc();
                let g_max = self.new_v.n_g_max();
                let n_spinor = self.new_v.n_spinor;
                self.unconverged_positions.clear();
                for slot in 0..n_active {
                    let orig = self.active_orig[slot];
                    let state = &self.slot_states[orig];
                    let max_sub = self.max_subspace_by_orig[orig];
                    let dim = self.original_dims[orig];
                    let room = max_sub.min(dim).saturating_sub(self.v.n_band[slot]);
                    let mut count = 0usize;
                    for band in 0..self.n_total {
                        if !state.converged[band] && count < room {
                            self.unconverged_positions.push(band);
                            count += 1;
                        }
                    }
                    self.new_v.n_band[slot] = count;
                    self.new_hv.n_band[slot] = count;
                    if let Some(ref mut block) = self.new_sv {
                        block.n_band[slot] = count;
                    }
                    if count == 0 {
                        self.unconverged_positions.clear();
                        continue;
                    }
                    let g_valid = self.original_n_g[orig];
                    for (k, &band) in self.unconverged_positions.iter().enumerate() {
                        let eps = state.values[band];
                        let eps_t = T::from_f64(eps);
                        let dst_col = self.new_v.column_mut(slot, k);
                        dst_col.fill(c_zero());
                        let src_col = self.res_v.column(slot, band);
                        for spinor in 0..n_spinor {
                            for g in 0..g_valid {
                                let r = g + g_max * spinor;
                                let diag_idx = g + g_max * (spinor + n_spinor * orig);
                                let h_diag = self.diag_h.data[diag_idx];
                                let s_diag = match self.diag_s.as_ref() {
                                    Some(d) => d.data[diag_idx],
                                    None => T::one(),
                                };
                                let p = h_diag - eps_t * s_diag;
                                let one = T::one();
                                let diff = p - one;
                                let denom =
                                    (one + p + (one + diff * diff).sqrt()) * T::from_f64(0.5);
                                dst_col[r] = c_div_real(src_col[r], denom);
                            }
                        }
                    }
                    self.unconverged_positions.clear();
                }
                self.new_v.zero_unused_columns();
                for slot in 0..n_active {
                    total_new += self.new_v.n_band[slot];
                }
                let _ = rows;
            }
            if total_new == 0 {
                break;
            }
            // Normalize each correction (book, step 4). The orthonormalization
            // drops directions relative to the largest one, so without this a
            // correction much smaller than another would be lost.
            metric.norms_sq(&self.new_v, &mut self.norms_tensor)?;
            for slot in 0..self.active_orig.len() {
                for band in 0..self.new_v.n_band[slot] {
                    let norm_sq = self.norms_tensor.data[band + self.n_total * slot];
                    if !norm_sq.is_finite() {
                        return Err(EigenError::Backend {
                            operation: "norms_sq",
                            message: "non-finite norm of a correction".to_string(),
                        });
                    }
                    // A zero correction stays zero and is dropped and counted.
                    if norm_sq > T::zero() {
                        let inv = T::one() / norm_sq.sqrt();
                        for value in self.new_v.column_mut(slot, band) {
                            *value = c_scale(*value, inv);
                        }
                    }
                }
            }
            // Project out the current basis in the S metric.
            {
                let Self {
                    v,
                    sv,
                    new_v,
                    scratch_v,
                    gram_tmp,
                    ..
                } = self;
                let s_ref = sv.as_ref().map_or(&*v, |s| s);
                metric.gram(s_ref, new_v, gram_tmp)?;
                metric.rotate(v, gram_tmp, scratch_v)?;
                let n_active = new_v.n_slots();
                for slot in 0..n_active {
                    let width = new_v.n_band[slot];
                    for band in 0..width {
                        let rows = new_v.rows_alloc();
                        let dst = new_v.column_mut(slot, band);
                        let proj = scratch_v.column(slot, band);
                        for r in 0..rows {
                            dst[r] = c_sub(dst[r], proj[r]);
                        }
                    }
                }
            }
            // Apply H and S to the new vectors.
            {
                let Self {
                    new_v,
                    new_hv,
                    new_sv,
                    ..
                } = self;
                operator.apply(new_v, new_hv, new_sv.as_mut())?;
            }
            // Orthonormalize the expansion block.
            {
                let Self {
                    new_v,
                    new_hv,
                    new_sv,
                    scratch_v,
                    scratch_hv,
                    scratch_sv,
                    gram_tmp,
                    c_block,
                    engine,
                    linalg,
                    dropped_total,
                    active_orig,
                    original_slots,
                    ..
                } = self;
                let n_active = active_orig.len();
                let s_ref = new_sv.as_ref().map_or(&*new_v, |s| s);
                metric.gram(new_v, s_ref, gram_tmp)?;
                for slot in 0..n_active {
                    let p = new_v.n_band[slot];
                    let mut dropped_here = 0usize;
                    linalg.orthonormalize_slot(
                        &mut engine.borrow_mut(),
                        gram_tmp,
                        slot,
                        p,
                        original_slots[active_orig[slot]],
                        c_block,
                        &mut dropped_here,
                    )?;
                    *dropped_total += dropped_here;
                }
                metric.rotate(new_v, c_block, scratch_v)?;
                metric.rotate(new_hv, c_block, scratch_hv)?;
                if let (Some(sv_new), Some(sv_out)) = (new_sv.as_ref(), scratch_sv.as_mut()) {
                    metric.rotate(sv_new, c_block, sv_out)?;
                }
                std::mem::swap(new_v, scratch_v);
                std::mem::swap(new_hv, scratch_hv);
                if let (Some(sv_new), Some(scratch)) = (new_sv.as_mut(), scratch_sv.as_mut()) {
                    std::mem::swap(sv_new, scratch);
                }
                new_v.zero_unused_columns();
                new_hv.zero_unused_columns();
                if let Some(sv_new) = new_sv.as_mut() {
                    sv_new.zero_unused_columns();
                }
            }
            // Extend the projected matrices only by the new rows and columns.
            {
                let n_active = self.active_orig.len();
                // H cross block.
                metric.gram(&self.v, &self.new_hv, &mut self.gram_tmp)?;
                for slot in 0..n_active {
                    let old_m = self.v.n_band[slot];
                    let kept = self.new_v.n_band[slot];
                    for col in 0..kept {
                        for row in 0..old_m {
                            let value = self.gram_tmp.get(slot, row, col);
                            self.h_proj.set(slot, row, old_m + col, value);
                            self.h_proj.set(slot, old_m + col, row, c_conj(value));
                        }
                    }
                }
                // S cross block.
                {
                    let s_ref = self.new_sv.as_ref().map_or(&self.new_v, |s| s);
                    metric.gram(&self.v, s_ref, &mut self.gram_tmp)?;
                }
                for slot in 0..n_active {
                    let old_m = self.v.n_band[slot];
                    let kept = self.new_v.n_band[slot];
                    for col in 0..kept {
                        for row in 0..old_m {
                            let value = self.gram_tmp.get(slot, row, col);
                            self.s_proj.set(slot, row, old_m + col, value);
                            self.s_proj.set(slot, old_m + col, row, c_conj(value));
                        }
                    }
                }
                // H new-new block.
                metric.gram(&self.new_v, &self.new_hv, &mut self.gram_tmp)?;
                for slot in 0..n_active {
                    let old_m = self.v.n_band[slot];
                    let kept = self.new_v.n_band[slot];
                    for col in 0..kept {
                        for row in 0..kept {
                            let value = self.gram_tmp.get(slot, row, col);
                            self.h_proj.set(slot, old_m + row, old_m + col, value);
                        }
                    }
                }
                // S new-new block.
                {
                    let s_ref = self.new_sv.as_ref().map_or(&self.new_v, |s| s);
                    metric.gram(&self.new_v, s_ref, &mut self.gram_tmp)?;
                }
                for slot in 0..n_active {
                    let old_m = self.v.n_band[slot];
                    let kept = self.new_v.n_band[slot];
                    for col in 0..kept {
                        for row in 0..kept {
                            let value = self.gram_tmp.get(slot, row, col);
                            self.s_proj.set(slot, old_m + row, old_m + col, value);
                        }
                    }
                    self.h_proj.n_rows[slot] = old_m + kept;
                    self.h_proj.n_cols[slot] = old_m + kept;
                    self.s_proj.n_rows[slot] = old_m + kept;
                    self.s_proj.n_cols[slot] = old_m + kept;
                }
                // Append the new columns to V, HV and SV.
                for slot in 0..n_active {
                    let kept = self.new_v.n_band[slot];
                    if kept == 0 {
                        continue;
                    }
                    let old_m = self.v.n_band[slot];
                    copy_columns(&mut self.v, slot, old_m, &self.new_v, slot, 0, kept);
                    copy_columns(&mut self.hv, slot, old_m, &self.new_hv, slot, 0, kept);
                    if let (Some(sv), Some(new_sv)) = (self.sv.as_mut(), self.new_sv.as_ref()) {
                        copy_columns(sv, slot, old_m, new_sv, slot, 0, kept);
                    }
                    self.v.n_band[slot] = old_m + kept;
                    self.hv.n_band[slot] = old_m + kept;
                    if let Some(sv) = self.sv.as_mut() {
                        sv.n_band[slot] = old_m + kept;
                    }
                }
                self.v.zero_unused_columns();
                self.hv.zero_unused_columns();
                if let Some(sv) = self.sv.as_mut() {
                    sv.zero_unused_columns();
                }
            }
        }

        // Finalize any slot left active when the iteration limit was reached.
        let n_active = self.active_orig.len();
        for slot in 0..n_active {
            let orig = self.active_orig[slot];
            let state = &self.slot_states[orig];
            let q = self.phi.n_band[slot];
            if q == 0 {
                continue;
            }
            let rows = self.result.ritz.rows_alloc();
            let src_base = self.phi.slot_base(slot);
            let dst_base = self.result.ritz.slot_base(orig);
            let len = rows * q;
            let src = &self.phi.data[src_base..src_base + len];
            let dst = &mut self.result.ritz.data[dst_base..dst_base + len];
            dst.copy_from_slice(src);
            self.result.ritz.n_band[orig] = q;
            for band in 0..q {
                self.result.slots[orig].bands[band] = BandResult {
                    identity: state.identities[band],
                    value: state.values[band],
                    residual_norm: state.residual_norms[band],
                    converged: state.converged[band],
                };
            }
            self.result.slots[orig].converged =
                q == self.n_total && (0..q).all(|band| state.converged[band]);
        }
        self.result.iterations = self.iterations;
        self.result.dropped_directions = self.dropped_total;
        self.result.all_converged = self.result.slots.iter().all(|slot| slot.converged);
        Ok(())
    }

    /// Restart with the current Ritz vectors in every slot whose subspace has no
    /// room for its corrections. `H` and `S` are not applied again.
    fn restart_full_slots<M: BlockMetric<T>>(&mut self, metric: &M) -> Result<()> {
        let n_active = self.active_orig.len();
        self.restart_list.clear();
        for slot in 0..n_active {
            let orig = self.active_orig[slot];
            let converged = &self.slot_states[orig].converged;
            let unconverged = converged.iter().filter(|&&done| !done).count();
            // The maximum subspace never exceeds the dimension.
            if self.v.n_band[slot] + unconverged > self.max_subspace_by_orig[orig] {
                self.restart_list.push(slot);
            }
        }
        if self.restart_list.is_empty() {
            return Ok(());
        }
        // The products below are needed only for the slots that restart; a slot
        // without active columns is skipped by the metric.
        for slot in 0..n_active {
            if !self.restart_list.contains(&slot) {
                self.phi.n_band[slot] = 0;
            }
        }
        // The Ritz vectors are orthonormal only as far as the projected solve
        // made them so. Measure their overlap from the stored Phi and S Phi, and
        // replace it by the identity only within the tolerance.
        let s_ref = self.sphi.as_ref().unwrap_or(&self.phi);
        metric.gram(&self.phi, s_ref, &mut self.gram_tmp)?;
        let mut any_generalized = false;
        for &slot in &self.restart_list {
            let q = self.phi.n_band[slot];
            let state = &self.slot_states[self.active_orig[slot]];
            let identity = is_identity_like(&self.gram_tmp, slot, q);
            any_generalized |= !identity;
            for block in [&mut self.h_proj, &mut self.s_proj] {
                zero_subspace_slot(block, slot);
                block.n_rows[slot] = q;
                block.n_cols[slot] = q;
            }
            if identity {
                for band in 0..q {
                    let value = c_new(T::from_f64(state.values[band]), T::zero());
                    self.h_proj.set(slot, band, band, value);
                    let one = c_new(T::one(), T::zero());
                    self.s_proj.set(slot, band, band, one);
                }
            } else {
                copy_projected(&mut self.s_proj, &self.gram_tmp, slot, q);
            }
        }
        if any_generalized {
            // Without orthonormality the projected H is not diagonal either.
            metric.gram(&self.phi, &self.hphi, &mut self.gram_tmp)?;
            for &slot in &self.restart_list {
                let q = self.phi.n_band[slot];
                if !is_identity_like(&self.s_proj, slot, q) {
                    copy_projected(&mut self.h_proj, &self.gram_tmp, slot, q);
                }
            }
        }
        for slot in 0..n_active {
            self.phi.n_band[slot] = self.z_block.n_cols[slot];
        }
        // Replace the basis by Phi, H Phi and S Phi.
        for &slot in &self.restart_list {
            let q = self.phi.n_band[slot];
            copy_columns(&mut self.v, slot, 0, &self.phi, slot, 0, q);
            copy_columns(&mut self.hv, slot, 0, &self.hphi, slot, 0, q);
            self.v.n_band[slot] = q;
            self.hv.n_band[slot] = q;
            if let (Some(sv), Some(sphi)) = (self.sv.as_mut(), self.sphi.as_ref()) {
                copy_columns(sv, slot, 0, sphi, slot, 0, q);
                sv.n_band[slot] = q;
            }
        }
        Ok(())
    }

    fn remove_active_slot(&mut self, index: usize) {
        self.v.remove_slot(index);
        self.hv.remove_slot(index);
        if let Some(ref mut b) = self.sv {
            b.remove_slot(index);
        }
        self.phi.remove_slot(index);
        self.hphi.remove_slot(index);
        if let Some(ref mut b) = self.sphi {
            b.remove_slot(index);
        }
        self.old_phi.remove_slot(index);
        if let Some(ref mut b) = self.old_sphi {
            b.remove_slot(index);
        }
        self.res_v.remove_slot(index);
        self.new_v.remove_slot(index);
        self.new_hv.remove_slot(index);
        if let Some(ref mut b) = self.new_sv {
            b.remove_slot(index);
        }
        self.scratch_v.remove_slot(index);
        self.scratch_hv.remove_slot(index);
        if let Some(ref mut b) = self.scratch_sv {
            b.remove_slot(index);
        }
        self.h_proj.remove_slot(index);
        self.s_proj.remove_slot(index);
        self.z_block.remove_slot(index);
        self.c_block.remove_slot(index);
        self.gram_tmp.remove_slot(index);
        self.ritz_values.remove_slot(index);
        compact_norms_column(&mut self.norms_tensor, index);
        self.active_orig.remove(index);
    }
}

/// Convenience entry point: allocate a solver, solve, and return a copy of the
/// result. For a steady-state allocation-free loop, reuse [`DavidsonSolver`].
pub fn davidson<T: RealScalar, M: BlockMetric<T>, O: BlockOperator<T>>(
    options: DavidsonOptions,
    engine: SharedEngine,
    metric: &M,
    operator: &mut O,
    start: &WaveBlock<T>,
) -> Result<DavidsonResult<T>> {
    let mut solver = DavidsonSolver::new(options, engine, start)?;
    solver.solve(metric, operator, start)?;
    Ok(solver.result().clone())
}
