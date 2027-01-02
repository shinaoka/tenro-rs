//! Block application of the norm-conserving Hamiltonian `H` (step 2a.4).
//!
//! The local part is the kinetic diagonal plus the wavefunction FFT round trip
//! through the potential `V_eff` on the wavefunction box.  The nonlocal part
//! uses the stored projector chunks and the caller's atom-block `D` matrices:
//! `P = B^H psi` (summed over the G-sharing ranks of the process column),
//! `X = D P`, and `H psi += B X`.  In part 2a the overlap is `S = 1`; the
//! optional S buffer is written as the identity image of `psi`, and the
//! projector amplitudes are formed once so that 2b.2 can reuse them for S.
//! With one spinor component `B X` is one GEMM per projector chunk (all atoms of
//! the chunk); with two it is one GEMM per atom and component (issue #111).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex, Complex64, TypedTensor};
use tenro_crystal::Cell;

use crate::atoms::{ProjectorChunkSource, ProjectorTable};
use crate::comm::ProcessGrid;
use crate::eigen::SharedEngine;
use crate::error::PlanewaveError;
use crate::fft::WavefunctionFft;
use crate::scalar::{WaveScalar, cadd, cscale};
use crate::sphere::{BandMap, FftBox, GMap, GSphere, KsId, SphereBoxMap, WaveBlock};
use crate::timing::{
    NONLOCAL_STAGES, STAGE_NONLOCAL_BACK_PROJECTION, STAGE_NONLOCAL_D, STAGE_NONLOCAL_PROJECTION,
    StageTimer, StageTimings,
};

/// Application of `H` and `S` to a block of wavefunctions.
///
/// The signatures follow `docs/architecture.md` (`BlockOperator`).  This trait
/// is the layout-side operator trait; the dense test operator of step 2a.5
/// still carries its own local copy of the trait until it is wired to the
/// layout types.
pub trait BlockOperator<T: WaveScalar> {
    /// Write `H psi` and `S psi` for `psi`.  `s` may be `None`; in part 2a
    /// `S = 1` for every norm-conserving species, so a supplied `s` receives
    /// the identity image of `psi`.
    fn apply(
        &mut self,
        psi: &WaveBlock<T>,
        h: &mut WaveBlock<T>,
        s: Option<&mut WaveBlock<T>>,
    ) -> Result<(), PlanewaveError>;

    /// Diagonals of `H` and `S` for `slots`, in caller buffers shaped
    /// `[G_local_max, spinor, slot]`.
    fn diagonals(
        &self,
        slots: &[KsId],
        h: &mut TypedTensor<T>,
        s: Option<&mut TypedTensor<T>>,
    ) -> Result<(), PlanewaveError>;
}

struct SlotOwners {
    global_by_owner: Vec<Vec<usize>>,
    counts: Vec<usize>,
    send_counts: Vec<usize>,
    send_displs: Vec<usize>,
    recv_counts: Vec<usize>,
    recv_displs: Vec<usize>,
}

struct GatherLocal<T: WaveScalar> {
    grid: Arc<ProcessGrid>,
    pg: usize,
    rank_g: usize,
    spinor: usize,
    serial_grid: Arc<ProcessGrid>,
    serial_g_map: Arc<GMap>,
    serial_fft: WavefunctionFft<T>,
    serial_in: Option<WaveBlock<T>>,
    serial_out: Option<WaveBlock<T>>,
    serial_slots: Vec<KsId>,
    serial_counts: Vec<usize>,
    slot_index: BTreeMap<KsId, usize>,
    slot_owners: Vec<SlotOwners>,
    send_buf: Vec<Complex64>,
    recv_buf: Vec<Complex64>,
}

enum LocalKernel<T: WaveScalar> {
    Direct(Box<WavefunctionFft<T>>),
    Gather(Box<GatherLocal<T>>),
}

struct ChunkData<T: WaveScalar> {
    atom_basis: Vec<usize>,
    n_g: Vec<usize>,
    g_max: usize,
    n_projectors: usize,
    data: Vec<Complex<T>>,
}

impl<T: WaveScalar> ChunkData<T> {
    fn valid_rows(&self, slot: usize) -> Result<usize, PlanewaveError> {
        self.n_g
            .get(slot)
            .copied()
            .ok_or(PlanewaveError::InvalidSlot {
                slot,
                slots: self.n_g.len(),
            })
    }

    fn slot_slice(&self, slot: usize) -> Result<&[Complex<T>], PlanewaveError> {
        let n_slots = self.n_g.len();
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
}

/// Maximum number of band-parallel tasks dispatched inside `apply_nonlocal`.
/// Kept as a stack-allocated slot bound so task dispatch never heap-allocates.
const MAX_NONLOCAL_TASKS: usize = 256;

/// Minimum projector-table footprint (bytes) for the G-row split fallback.
///
/// Below this the table is small enough to stay cache-resident and the
/// band-parallel path avoids the split's extra partial reductions and staging
/// add.  Measured on evo against the band-parallel path, the split was as fast
/// or faster from about 4 MiB upward (a `45^3` box, `n_g = 5,497`, 4 atoms x 18
/// projectors table is 6.3 MB (6.0 MiB); the `132^3` box, `n_g = 103,379`, 8
/// atoms x 18 projectors table is 238 MB (227 MiB) and spills L3).
const NONLOCAL_G_SPLIT_MIN_TABLE_BYTES: usize = 4 << 20;

/// Upper limit on the per-worker staging buffers (bytes) of the G-row split.
///
/// The staging buffers hold a second copy of the H block (`n_g * spinor *
/// n_bands` elements), so this caps them at about 1 GiB, reached at 640 bands
/// for the `132^3` box with one spinor component.
const NONLOCAL_G_SPLIT_MAX_STAGING_BYTES: usize = 1 << 30;

/// Measured band limit for the G-row split against the band-parallel path.
///
/// On evo, `132^3` box, `n_g = 103,379`, 8 atoms x 18 projectors, the split was
/// faster than band-parallel from 8 through 256 bands at 8 threads, while at
/// 12 threads it stayed faster through the staging-memory cap at 640 bands.
/// Fewer threads get a proportionally smaller limit.
fn nonlocal_g_split_max_bands(threads: usize) -> usize {
    if threads <= 1 {
        0
    } else if threads <= 8 {
        threads.saturating_mul(32).min(256)
    } else {
        640
    }
}

/// Whether the nonlocal stage should split the local G rows across workers
/// instead of splitting the bands.
fn nonlocal_split_g_rows(
    threads: usize,
    n_bands: usize,
    n_g: usize,
    total_projectors: usize,
    spinor: usize,
    elem_bytes: usize,
) -> bool {
    if threads <= 1 || n_g == 0 || total_projectors == 0 || spinor == 0 {
        return false;
    }
    let table_bytes = n_g
        .saturating_mul(total_projectors)
        .saturating_mul(elem_bytes);
    let staging_bytes = n_g
        .saturating_mul(spinor)
        .saturating_mul(n_bands)
        .saturating_mul(elem_bytes);
    table_bytes >= NONLOCAL_G_SPLIT_MIN_TABLE_BYTES
        && staging_bytes <= NONLOCAL_G_SPLIT_MAX_STAGING_BYTES
        && n_bands <= nonlocal_g_split_max_bands(threads)
}

type NonlocalTaskSlot<'a, T> = Option<(&'a mut NonlocalWorker<T>, &'a mut [Complex<T>])>;

struct NonlocalWorker<T: WaveScalar> {
    engine: CpuEngine,
    p_buf: Vec<Complex<T>>,
    x_buf: Vec<Complex<T>>,
    h_part: Vec<Complex<T>>,
    err: Option<PlanewaveError>,
}

impl<T: WaveScalar> NonlocalWorker<T> {
    fn new() -> Self {
        Self {
            engine: CpuEngine::serial(),
            p_buf: Vec::new(),
            x_buf: Vec::new(),
            h_part: Vec::new(),
            err: None,
        }
    }
}

/// Norm-conserving block Hamiltonian on the plane-wave layout.
pub struct PlaneWaveOperator<T: WaveScalar> {
    coarse: FftBox,
    grid: Arc<ProcessGrid>,
    g_map: Arc<GMap>,
    slots: Vec<KsId>,
    spinor: usize,
    potential: TypedTensor<T>,
    potential_ncomp: usize,
    potential_avg: Vec<T>,
    chunks: Vec<ChunkData<T>>,
    table_slots: BTreeMap<KsId, usize>,
    total_projectors: usize,
    d_blocks: Vec<Vec<Complex<T>>>,
    kinetic: BTreeMap<KsId, Vec<T>>,
    engine: SharedEngine,
    kernel: LocalKernel<T>,
    nonlocal_workers: Vec<NonlocalWorker<T>>,
    nonlocal_shares: Vec<usize>,
    p_full_buf: Vec<Complex<T>>,
    x_full_buf: Vec<Complex<T>>,
    reduce_buf: Vec<f64>,
    stage_timer: Option<StageTimer>,
    #[cfg(debug_assertions)]
    nonlocal_g_row_split: bool,
}

fn validate_potential<T: WaveScalar>(
    coarse: FftBox,
    spinor: usize,
    potential: &TypedTensor<T>,
) -> Result<(usize, [T; 4]), PlanewaveError> {
    let shape = potential.shape();
    if shape.len() != 3 && shape.len() != 4 {
        return Err(PlanewaveError::ShapeMismatch {
            what: "potential rank",
            expected: 3,
            actual: shape.len(),
        });
    }
    let dims = coarse.dims();
    for axis in 0..3 {
        if shape[axis] != dims[axis] {
            return Err(PlanewaveError::ShapeMismatch {
                what: "potential box",
                expected: dims[axis],
                actual: shape[axis],
            });
        }
    }
    let ncomp = if shape.len() == 3 { 1 } else { shape[3] };
    if !matches!(ncomp, 1 | 2 | 4) {
        return Err(PlanewaveError::InvalidComponentCount { ncomp });
    }
    if spinor == 2 && !matches!(ncomp, 1 | 4) {
        return Err(PlanewaveError::InvalidComponentCount { ncomp });
    }
    if spinor == 1 && !matches!(ncomp, 1 | 2) {
        return Err(PlanewaveError::InvalidComponentCount { ncomp });
    }
    let box_len = coarse.len();
    let data = potential.as_slice().map_err(PlanewaveError::Tensor)?;
    for &value in data {
        if !value.is_finite() {
            return Err(PlanewaveError::NonFinite { what: "potential" });
        }
    }
    let mut averages = [T::zero(); 4];
    for comp in 0..ncomp {
        let mut sum = 0.0f64;
        for flat in 0..box_len {
            sum += data[flat + box_len * comp].to_f64();
        }
        averages[comp] = T::from_f64(sum / box_len as f64);
    }
    Ok((ncomp, averages))
}

fn cmul<T: WaveScalar>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(
        a.re.mul(b.re).sub(a.im.mul(b.im)),
        a.re.mul(b.im).add(a.im.mul(b.re)),
    )
}

fn cconj<T: WaveScalar>(a: Complex<T>) -> Complex<T> {
    Complex::new(a.re, a.im.neg())
}

impl<T: WaveScalar> PlaneWaveOperator<T> {
    /// Build a block operator for `projectors`, `potential`, and per-atom
    /// matrices `d_blocks`.
    ///
    /// `d_blocks[atom]` is a column-major matrix of dimension
    /// `(n_basis(atom) * spinor) x (n_basis(atom) * spinor)` in the projector
    /// order of the chunk (atom, then channel, then harmonic) with the spinor
    /// axis outside the projector index.  The matrix is block diagonal in
    /// atoms; augmentation contributions to `D` belong to step 2b.2.
    ///
    /// `potential` is `V_eff` on the wavefunction (coarse) box, shaped
    /// `[n0, n1, n2]` or `[n0, n1, n2, ncomp]` with the component convention
    /// of [`WavefunctionFft::apply_local`].  The operator owns `engine` so the
    /// same thread team serves the FFT and the projector contractions; the
    /// shared handle is available through [`Self::engine`] for the subspace
    /// algebra of the eigensolver.
    ///
    /// # Errors
    ///
    /// Returns typed errors for mismatched grids, maps, slots, spinor sizes,
    /// projector tables, `D` blocks, potential shapes and non-finite inputs,
    /// and propagates FFT-plan errors.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mut engine: CpuEngine,
        coarse: FftBox,
        cell: &Cell,
        spinor: usize,
        potential: TypedTensor<T>,
        projectors: ProjectorTable,
        maps: Vec<(KsId, Arc<SphereBoxMap>)>,
        d_blocks: Vec<Vec<Complex<T>>>,
        batch_size: usize,
    ) -> Result<Self, PlanewaveError> {
        if spinor != 1 && spinor != 2 {
            return Err(PlanewaveError::InvalidData {
                what: "spinor must be 1 or 2",
            });
        }
        let grid = Arc::clone(projectors.grid());
        let g_map = Arc::clone(projectors.g_owner());
        let slots = projectors.slots().to_vec();
        if slots.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(PlanewaveError::InvalidSlots);
        }
        if !g_map.slots().iter().all(|id| slots.contains(id)) {
            return Err(PlanewaveError::IncompatibleBlocks {
                what: "projector slots and GMap",
            });
        }

        let mut map_table = BTreeMap::new();
        for (id, map) in maps {
            if map_table.insert(id, map).is_some() {
                return Err(PlanewaveError::InvalidData {
                    what: "duplicate SphereBoxMap for a slot",
                });
            }
        }

        let mut kinetic = BTreeMap::new();
        let reciprocal = *cell.reciprocal();
        for id in &slots {
            let map = map_table
                .get(id)
                .ok_or(PlanewaveError::MissingKsId { id: *id })?;
            if map.box_().dims() != coarse.dims() {
                return Err(PlanewaveError::ShapeMismatch {
                    what: "SphereBoxMap box",
                    expected: coarse.len(),
                    actual: map.box_().len(),
                });
            }
            let owner_len = g_map.owner_slot(*id)?.len();
            if map.sphere().len() != owner_len {
                return Err(PlanewaveError::ShapeMismatch {
                    what: "SphereBoxMap sphere",
                    expected: owner_len,
                    actual: map.sphere().len(),
                });
            }
            let sphere = map.sphere();
            let k_frac = sphere.k_frac();
            let local = g_map.local_slot(*id)?;
            let mut values = Vec::with_capacity(local.len());
            for &global_g in local {
                let g =
                    sphere
                        .g_vecs()
                        .get(global_g)
                        .copied()
                        .ok_or(PlanewaveError::InvalidData {
                            what: "kinetic global G index",
                        })?;
                let q_frac = [
                    k_frac[0] + f64::from(g[0]),
                    k_frac[1] + f64::from(g[1]),
                    k_frac[2] + f64::from(g[2]),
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
                let kinetic_ha =
                    0.5 * (q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2]);
                values.push(T::from_f64(kinetic_ha));
            }
            kinetic.insert(*id, values);
        }

        let mut table_slots = BTreeMap::new();
        for (index, id) in projectors.slots().iter().enumerate() {
            if table_slots.insert(*id, index).is_some() {
                return Err(PlanewaveError::InvalidData {
                    what: "duplicate KsId in projector table",
                });
            }
        }

        let mut total_projectors = 0usize;
        let mut atom_total = 0usize;
        let mut chunks = Vec::new();
        {
            let mut source = projectors.chunks();
            while let Some(chunk) = source.next_chunk()? {
                if chunk.atom_start() != atom_total {
                    return Err(PlanewaveError::InvalidData {
                        what: "projector chunks must cover contiguous atom ranges",
                    });
                }
                total_projectors += chunk.n_projectors();
                let mut data = Vec::with_capacity(chunk.data_slice().len());
                for value in chunk.data_slice() {
                    data.push(Complex::new(T::from_f64(value.re), T::from_f64(value.im)));
                }
                chunks.push(ChunkData {
                    atom_basis: chunk.atom_basis().to_vec(),
                    n_g: chunk.n_g().to_vec(),
                    g_max: chunk.g_max(),
                    n_projectors: chunk.n_projectors(),
                    data,
                });
                for &basis in chunk.atom_basis() {
                    let rows = basis
                        .checked_mul(spinor)
                        .ok_or(PlanewaveError::BoxOverflow)?;
                    let expected = rows.checked_mul(rows).ok_or(PlanewaveError::BoxOverflow)?;
                    let block = d_blocks
                        .get(atom_total)
                        .ok_or(PlanewaveError::ShapeMismatch {
                            what: "D block count",
                            expected: atom_total + 1,
                            actual: d_blocks.len(),
                        })?;
                    if block.len() != expected {
                        return Err(PlanewaveError::ShapeMismatch {
                            what: "D block length",
                            expected,
                            actual: block.len(),
                        });
                    }
                    if block
                        .iter()
                        .any(|value| !value.re.is_finite() || !value.im.is_finite())
                    {
                        return Err(PlanewaveError::NonFinite { what: "D" });
                    }
                    atom_total += 1;
                }
            }
        }
        if d_blocks.len() != atom_total {
            return Err(PlanewaveError::ShapeMismatch {
                what: "D block count",
                expected: atom_total,
                actual: d_blocks.len(),
            });
        }

        let (potential_ncomp, potential_avg_arr) = validate_potential(coarse, spinor, &potential)?;
        let potential_avg = potential_avg_arr[..potential_ncomp].to_vec();
        if potential_ncomp == 2 {
            for id in &slots {
                if id.spin >= 2 {
                    return Err(PlanewaveError::ShapeMismatch {
                        what: "potential spin component",
                        expected: 2,
                        actual: id.spin + 1,
                    });
                }
            }
        }

        let kernel = if grid.pg() == 1 {
            let fft = WavefunctionFft::new(
                &mut engine,
                coarse,
                Arc::clone(&grid),
                slots.clone(),
                Arc::clone(&g_map),
                maps_from_table(map_table),
                batch_size,
            )?;
            LocalKernel::Direct(Box::new(fft))
        } else {
            let mut serial_entries = Vec::with_capacity(slots.len());
            for id in &slots {
                let map = map_table
                    .get(id)
                    .ok_or(PlanewaveError::MissingKsId { id: *id })?;
                serial_entries.push((*id, Arc::clone(map.sphere())));
            }
            let serial_grid = ProcessGrid::serial();
            let serial_g_map = Arc::new(GMap::partition(&serial_entries, &serial_grid)?);
            let pg = grid.pg();
            let rank_g = grid.rank_g();
            let mut slot_owners = Vec::with_capacity(slots.len());
            let mut max_send = 0usize;
            let mut max_recv = 0usize;
            for id in &slots {
                let owner = g_map.owner_slot(*id)?;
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
                let mut send_counts = vec![0usize; pg];
                let mut send_displs = vec![0usize; pg];
                let mut recv_counts = vec![0usize; pg];
                let mut recv_displs = vec![0usize; pg];
                let local_len = counts[rank_g] * spinor;
                let mut send_pos = 0usize;
                for dst in 0..pg {
                    send_counts[dst] = local_len;
                    send_displs[dst] = send_pos;
                    send_pos += local_len;
                }
                let mut recv_pos = 0usize;
                for src in 0..pg {
                    let len = counts[src] * spinor;
                    recv_counts[src] = len;
                    recv_displs[src] = recv_pos;
                    recv_pos += len;
                }
                max_send = max_send.max(send_pos);
                max_recv = max_recv.max(recv_pos);
                slot_owners.push(SlotOwners {
                    global_by_owner,
                    counts,
                    send_counts,
                    send_displs,
                    recv_counts,
                    recv_displs,
                });
            }
            let serial_fft = WavefunctionFft::new(
                &mut engine,
                coarse,
                Arc::clone(&serial_grid),
                slots.clone(),
                Arc::clone(&serial_g_map),
                maps_from_table(map_table),
                batch_size,
            )?;
            let slot_index = slots
                .iter()
                .enumerate()
                .map(|(index, id)| (*id, index))
                .collect();
            LocalKernel::Gather(Box::new(GatherLocal {
                grid: Arc::clone(&grid),
                pg,
                rank_g,
                spinor,
                serial_grid,
                serial_g_map,
                serial_fft,
                serial_in: None,
                serial_out: None,
                serial_slots: Vec::new(),
                serial_counts: Vec::new(),
                slot_index,
                slot_owners,
                send_buf: vec![Complex64::new(0.0, 0.0); max_send],
                recv_buf: vec![Complex64::new(0.0, 0.0); max_recv],
            }))
        };

        let nonlocal_threads = engine.num_threads().clamp(1, MAX_NONLOCAL_TASKS);
        let nonlocal_workers = (0..nonlocal_threads)
            .map(|_| NonlocalWorker::new())
            .collect();
        let nonlocal_shares = vec![1usize; nonlocal_threads];

        Ok(Self {
            coarse,
            grid,
            g_map,
            slots,
            spinor,
            potential,
            potential_ncomp,
            potential_avg,
            chunks,
            table_slots,
            total_projectors,
            d_blocks,
            kinetic,
            engine: Rc::new(RefCell::new(engine)),
            kernel,
            nonlocal_workers,
            nonlocal_shares,
            p_full_buf: Vec::new(),
            x_full_buf: Vec::new(),
            reduce_buf: Vec::new(),
            stage_timer: None,
            #[cfg(debug_assertions)]
            nonlocal_g_row_split: false,
        })
    }

    /// Shared handle to the thread team of this operator.
    pub fn engine(&self) -> SharedEngine {
        Rc::clone(&self.engine)
    }

    /// Enable per-stage wall-clock timing of [`BlockOperator::apply`].
    ///
    /// The timer is off by default and does not change the result of `apply`
    /// or allocate inside it. Each `apply` accumulates nanoseconds per stage;
    /// [`Self::take_stage_timings`] reads and resets them.
    pub fn enable_stage_timing(&mut self) {
        let workers = self.engine.borrow().num_threads().max(1);
        self.stage_timer = Some(StageTimer::new(workers));
    }

    /// Disable the per-stage timer and discard its accumulators.
    pub fn disable_stage_timing(&mut self) {
        self.stage_timer = None;
    }

    /// Read and reset the stage timings of the `apply` calls since the last
    /// call, or `None` when timing is disabled.
    pub fn take_stage_timings(&mut self) -> Option<StageTimings> {
        self.stage_timer.as_ref().map(StageTimer::take)
    }

    /// Test-only path marker: whether the last nonlocal stage took the G-row
    /// split path.
    #[cfg(debug_assertions)]
    #[doc(hidden)]
    pub fn nonlocal_g_row_split_taken(&self) -> bool {
        self.nonlocal_g_row_split
    }

    /// Enable or disable line-selective FFT in the local operator.
    ///
    /// Enabled by default. Disabling falls back to the full-box FFT path.
    pub fn set_line_selective_fft(&mut self, enabled: bool) {
        match &mut self.kernel {
            LocalKernel::Direct(fft) => fft.set_line_selective(enabled),
            LocalKernel::Gather(gather) => gather.serial_fft.set_line_selective(enabled),
        }
    }

    /// Coarse wavefunction box.
    pub fn coarse(&self) -> FftBox {
        self.coarse
    }

    /// Process grid of the k group.
    pub fn grid(&self) -> &Arc<ProcessGrid> {
        &self.grid
    }

    /// Explicit G ownership map.
    pub fn g_owner(&self) -> &Arc<GMap> {
        &self.g_map
    }

    /// Slot identities served by the operator.
    pub fn slots(&self) -> &[KsId] {
        &self.slots
    }

    /// Spinor components (1 or 2).
    pub fn spinor(&self) -> usize {
        self.spinor
    }

    /// Copy `V_eff` on the wavefunction box into the operator's existing
    /// potential buffer, keeping its allocation.
    ///
    /// The tensor must have the same shape and component convention as the
    /// one supplied to [`Self::new`]. This is the allocation-free update path
    /// for an SCF loop that changes the potential every step.
    ///
    /// # Errors
    ///
    /// Returns typed shape, component, finiteness and tensor errors.
    pub fn update_potential(&mut self, potential: &TypedTensor<T>) -> Result<(), PlanewaveError> {
        if potential.shape() != self.potential.shape() {
            return Err(PlanewaveError::ShapeMismatch {
                what: "updated potential shape",
                expected: self.potential.n_elements(),
                actual: potential.n_elements(),
            });
        }
        let (ncomp, avg) = validate_potential(self.coarse, self.spinor, potential)?;
        if ncomp == 2 {
            for id in &self.slots {
                if id.spin >= 2 {
                    return Err(PlanewaveError::ShapeMismatch {
                        what: "potential spin component",
                        expected: 2,
                        actual: id.spin + 1,
                    });
                }
            }
        }
        let source = potential.as_slice().map_err(PlanewaveError::Tensor)?;
        let target = self
            .potential
            .host_data_mut()
            .map_err(PlanewaveError::Tensor)?;
        target.copy_from_slice(source);
        self.potential_ncomp = ncomp;
        self.potential_avg.clear();
        self.potential_avg.extend_from_slice(&avg[..ncomp]);
        Ok(())
    }

    /// Replace `V_eff` on the wavefunction box.
    pub fn set_potential(&mut self, potential: TypedTensor<T>) -> Result<(), PlanewaveError> {
        let (ncomp, avg_arr) = validate_potential(self.coarse, self.spinor, &potential)?;
        let avg = avg_arr[..ncomp].to_vec();
        if ncomp == 2 {
            for id in &self.slots {
                if id.spin >= 2 {
                    return Err(PlanewaveError::ShapeMismatch {
                        what: "potential spin component",
                        expected: 2,
                        actual: id.spin + 1,
                    });
                }
            }
        }
        self.potential = potential;
        self.potential_ncomp = ncomp;
        self.potential_avg = avg;
        Ok(())
    }

    fn validate_block_pair(&self, psi: &WaveBlock<T>) -> Result<(), PlanewaveError> {
        if psi.sphere() == GSphere::RealGamma {
            return Err(PlanewaveError::Unsupported {
                what: "RealGamma H application (step 2b.2)",
            });
        }
        if psi.spinor() != self.spinor {
            return Err(PlanewaveError::ShapeMismatch {
                what: "block spinor",
                expected: self.spinor,
                actual: psi.spinor(),
            });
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
        for id in psi.slots() {
            if !self.slots.contains(id) {
                return Err(PlanewaveError::MissingKsId { id: *id });
            }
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

    fn apply_local_part(
        &mut self,
        psi: &WaveBlock<T>,
        h: &mut WaveBlock<T>,
    ) -> Result<(), PlanewaveError> {
        let Self {
            engine,
            potential,
            kernel,
            stage_timer,
            ..
        } = self;
        let mut engine = engine.borrow_mut();
        match kernel {
            LocalKernel::Direct(fft) => {
                fft.apply_local_inner(&mut engine, potential, psi, h, stage_timer.as_ref())
            }
            LocalKernel::Gather(gather) => {
                gather.apply(&mut engine, potential, psi, h, stage_timer.as_ref())
            }
        }
    }

    fn add_kinetic(&self, psi: &WaveBlock<T>, h: &mut WaveBlock<T>) -> Result<(), PlanewaveError> {
        let stage_start = self.stage_timer.as_ref().map(|_| Instant::now());
        let shape = h.data().shape();
        let g_max = shape[0];
        let spinor = self.spinor;
        let band_cap = shape[2];
        let psi_data = psi.data_slice();
        let h_data = h.data_mut();
        for (slot, id) in psi.slots().iter().enumerate() {
            let kinetic = self
                .kinetic
                .get(id)
                .ok_or(PlanewaveError::MissingKsId { id: *id })?;
            let n_g = psi.n_g()[slot];
            let n_bands = psi.band_local(slot);
            for band in 0..n_bands {
                for spin_axis in 0..spinor {
                    for (row, &kinetic_value) in kinetic.iter().take(n_g).enumerate() {
                        let index = row + g_max * (spin_axis + spinor * (band + band_cap * slot));
                        h_data[index] = cadd(h_data[index], cscale(psi_data[index], kinetic_value));
                    }
                }
            }
        }
        if let (Some(timer), Some(start)) = (self.stage_timer.as_ref(), stage_start) {
            timer.add_kinetic(start.elapsed().as_nanos() as u64);
        }
        Ok(())
    }

    fn apply_nonlocal(
        &mut self,
        psi: &WaveBlock<T>,
        h: &mut WaveBlock<T>,
    ) -> Result<(), PlanewaveError> {
        let stage_start = self.stage_timer.as_ref().map(|_| Instant::now());
        let shape = h.data().shape();
        let g_max = shape[0];
        let band_cap = shape[2];
        let spinor = self.spinor;
        let pg = self.grid.pg();
        let h_data = h.data_mut();
        let psi_data = psi.data_slice();
        let Self {
            grid,
            g_map: _,
            chunks,
            table_slots,
            total_projectors,
            d_blocks,
            kinetic: _,
            nonlocal_workers,
            nonlocal_shares,
            p_full_buf,
            x_full_buf,
            reduce_buf,
            engine,
            stage_timer,
            #[cfg(debug_assertions)]
            nonlocal_g_row_split,
            ..
        } = self;
        let mut engine = engine.borrow_mut();
        let timer_ref = stage_timer.as_ref();
        #[cfg(debug_assertions)]
        {
            *nonlocal_g_row_split = false;
        }
        let band_stride = g_max * spinor;
        let psi_band_stride = band_stride as isize;
        let max_tasks = nonlocal_workers.len().min(MAX_NONLOCAL_TASKS);

        for (slot, id) in psi.slots().iter().enumerate() {
            let table_slot = *table_slots
                .get(id)
                .ok_or(PlanewaveError::MissingKsId { id: *id })?;
            let n_g = psi.n_g()[slot];
            let n_bands = psi.band_local(slot);
            if n_bands == 0 {
                continue;
            }
            for chunk in chunks.iter() {
                let valid = chunk.valid_rows(table_slot)?;
                if valid != n_g {
                    return Err(PlanewaveError::ShapeMismatch {
                        what: "projector valid G rows",
                        expected: n_g,
                        actual: valid,
                    });
                }
            }

            let tasks = n_bands.min(max_tasks);
            let slot_offset_base = band_stride * band_cap * slot;
            let slot_len = band_stride * n_bands;
            let psi_slot = &psi_data[slot_offset_base..slot_offset_base + slot_len];
            let h_slot = &mut h_data[slot_offset_base..slot_offset_base + slot_len];

            let split_g = tasks > 1
                && nonlocal_split_g_rows(
                    max_tasks,
                    n_bands,
                    n_g,
                    *total_projectors,
                    spinor,
                    std::mem::size_of::<Complex<T>>(),
                );
            if split_g {
                #[cfg(debug_assertions)]
                {
                    *nonlocal_g_row_split = true;
                }
                let g_tasks = max_tasks.min(n_g);
                let p_len = total_projectors
                    .checked_mul(spinor)
                    .and_then(|value| value.checked_mul(n_bands))
                    .ok_or(PlanewaveError::BoxOverflow)?;
                if p_full_buf.len() < p_len {
                    p_full_buf.resize(p_len, Complex::new(T::zero(), T::zero()));
                }
                if x_full_buf.len() < p_len {
                    x_full_buf.resize(p_len, Complex::new(T::zero(), T::zero()));
                }

                // Phase 1: partial P = B^H psi over each worker's G-row range.
                for worker in nonlocal_workers[..g_tasks].iter_mut() {
                    worker.err = None;
                }
                let shares_ref = &nonlocal_shares[..g_tasks];
                let worker_slots = &mut nonlocal_workers[..g_tasks];
                let chunks_ref: &[ChunkData<T>] = chunks;
                let total_proj = *total_projectors;
                let result = engine.with_exec(|exec| -> Result<(), PlanewaveError> {
                    exec.token()
                        .fork_sized_slots(shares_ref, worker_slots, |task, worker, _child| {
                            let g_start = task * n_g / g_tasks;
                            let g_end = (task + 1) * n_g / g_tasks;
                            if let Err(error) = nonlocal_g_split_project(
                                worker,
                                chunks_ref,
                                total_proj,
                                table_slot,
                                n_g,
                                g_max,
                                spinor,
                                psi_band_stride,
                                psi_slot,
                                n_bands,
                                g_start,
                                g_end,
                                task,
                                timer_ref,
                            ) {
                                worker.err = Some(error);
                            }
                        })
                        .map_err(PlanewaveError::ThreadPool)?;
                    Ok(())
                });
                result.map_err(PlanewaveError::Tensor)??;
                for worker in nonlocal_workers[..g_tasks].iter_mut() {
                    if let Some(error) = worker.err.take() {
                        return Err(error);
                    }
                }
                // Sum the worker partials in fixed worker order into the
                // canonical [atom][band][spinor][basis] layout.
                let reduce_start = timer_ref.map(|_| Instant::now());
                p_full_buf[..p_len].copy_from_slice(&nonlocal_workers[0].p_buf[..p_len]);
                for worker in nonlocal_workers[1..g_tasks].iter() {
                    for (dst, src) in p_full_buf[..p_len].iter_mut().zip(&worker.p_buf[..p_len]) {
                        *dst = cadd(*dst, *src);
                    }
                }
                if let (Some(timer), Some(start)) = (timer_ref, reduce_start) {
                    timer.add_nonlocal_stage_all(
                        STAGE_NONLOCAL_PROJECTION,
                        start.elapsed().as_nanos() as u64,
                    );
                }

                // Phase 2: sum P over the G-sharing ranks of the process column.
                if pg > 1 {
                    let reduce_len = p_len.checked_mul(2).ok_or(PlanewaveError::BoxOverflow)?;
                    if reduce_buf.len() < reduce_len {
                        reduce_buf.resize(reduce_len, 0.0);
                    }
                    for (index, value) in p_full_buf[..p_len].iter().enumerate() {
                        reduce_buf[2 * index] = value.re.to_f64();
                        reduce_buf[2 * index + 1] = value.im.to_f64();
                    }
                    grid.column()
                        .all_reduce_sum_f64(&mut reduce_buf[..reduce_len])?;
                    for (index, value) in p_full_buf[..p_len].iter_mut().enumerate() {
                        *value = Complex::new(
                            T::from_f64(reduce_buf[2 * index]),
                            T::from_f64(reduce_buf[2 * index + 1]),
                        );
                    }
                }

                // Phase 3: X = D P, then H psi += B X over each G-row range.
                let d_start = timer_ref.map(|_| Instant::now());
                nonlocal_apply_d(
                    &mut nonlocal_workers[0].engine,
                    chunks,
                    d_blocks,
                    spinor,
                    n_bands,
                    &p_full_buf[..p_len],
                    &mut x_full_buf[..p_len],
                )?;
                if let (Some(timer), Some(start)) = (timer_ref, d_start) {
                    timer.add_nonlocal_stage_all(
                        STAGE_NONLOCAL_D,
                        start.elapsed().as_nanos() as u64,
                    );
                }
                for worker in nonlocal_workers[..g_tasks].iter_mut() {
                    worker.err = None;
                }
                let shares_ref = &nonlocal_shares[..g_tasks];
                let worker_slots = &mut nonlocal_workers[..g_tasks];
                let chunks_ref: &[ChunkData<T>] = chunks;
                let x_ref: &[Complex<T>] = &x_full_buf[..p_len];
                let result = engine.with_exec(|exec| -> Result<(), PlanewaveError> {
                    exec.token()
                        .fork_sized_slots(shares_ref, worker_slots, |task, worker, _child| {
                            let g_start = task * n_g / g_tasks;
                            let g_end = (task + 1) * n_g / g_tasks;
                            if let Err(error) = nonlocal_g_split_back(
                                worker, chunks_ref, table_slot, spinor, x_ref, n_bands, g_start,
                                g_end, task, timer_ref,
                            ) {
                                worker.err = Some(error);
                            }
                        })
                        .map_err(PlanewaveError::ThreadPool)?;
                    Ok(())
                });
                result.map_err(PlanewaveError::Tensor)??;
                for worker in nonlocal_workers[..g_tasks].iter_mut() {
                    if let Some(error) = worker.err.take() {
                        return Err(error);
                    }
                }
                let accum_start = timer_ref.map(|_| Instant::now());
                for (task, worker) in nonlocal_workers[..g_tasks].iter().enumerate() {
                    let g_start = task * n_g / g_tasks;
                    let g_end = (task + 1) * n_g / g_tasks;
                    let g_count = g_end - g_start;
                    let part = &worker.h_part[..g_count * spinor * n_bands];
                    for band in 0..n_bands {
                        for spin_axis in 0..spinor {
                            let src_off = g_count * (spin_axis + spinor * band);
                            let dst_off = g_start + g_max * (spin_axis + spinor * band);
                            for row in 0..g_count {
                                h_slot[dst_off + row] =
                                    cadd(h_slot[dst_off + row], part[src_off + row]);
                            }
                        }
                    }
                }
                if let (Some(timer), Some(start)) = (timer_ref, accum_start) {
                    timer.add_nonlocal_stage_all(
                        STAGE_NONLOCAL_BACK_PROJECTION,
                        start.elapsed().as_nanos() as u64,
                    );
                }
                continue;
            }

            if pg == 1 {
                if n_g == 0 {
                    continue;
                }
                if tasks == 1 {
                    nonlocal_pg1_band_range(
                        &mut nonlocal_workers[0],
                        chunks,
                        d_blocks,
                        table_slot,
                        n_g,
                        g_max,
                        spinor,
                        psi_band_stride,
                        psi_slot,
                        h_slot,
                        n_bands,
                        0,
                        timer_ref,
                    )?;
                } else {
                    for worker in nonlocal_workers[..tasks].iter_mut() {
                        worker.err = None;
                    }
                    let mut task_slots: [NonlocalTaskSlot<'_, T>; MAX_NONLOCAL_TASKS] =
                        std::array::from_fn(|_| None);
                    let mut rest_h = h_slot;
                    for (task, worker) in nonlocal_workers[..tasks].iter_mut().enumerate() {
                        let b_start = task * n_bands / tasks;
                        let b_end = (task + 1) * n_bands / tasks;
                        let count = b_end - b_start;
                        let (h_chunk, tail) = rest_h.split_at_mut(count * band_stride);
                        rest_h = tail;
                        task_slots[task] = Some((worker, h_chunk));
                    }
                    let shares_ref = &nonlocal_shares[..tasks];
                    let active_slots = &mut task_slots[..tasks];
                    let chunks_ref: &[ChunkData<T>] = chunks;
                    let d_blocks_ref: &[Vec<Complex<T>>] = d_blocks;
                    let result = engine.with_exec(|exec| -> Result<(), PlanewaveError> {
                        exec.token()
                            .fork_sized_slots(shares_ref, active_slots, |task, item, _child| {
                                let Some((worker, h_chunk)) = item.as_mut() else {
                                    return;
                                };
                                let b_start = task * n_bands / tasks;
                                let b_end = (task + 1) * n_bands / tasks;
                                let count = b_end - b_start;
                                let psi_chunk =
                                    &psi_slot[b_start * band_stride..b_end * band_stride];
                                if let Err(error) = nonlocal_pg1_band_range(
                                    worker,
                                    chunks_ref,
                                    d_blocks_ref,
                                    table_slot,
                                    n_g,
                                    g_max,
                                    spinor,
                                    psi_band_stride,
                                    psi_chunk,
                                    h_chunk,
                                    count,
                                    task,
                                    timer_ref,
                                ) {
                                    worker.err = Some(error);
                                }
                            })
                            .map_err(PlanewaveError::ThreadPool)?;
                        Ok(())
                    });
                    result.map_err(PlanewaveError::Tensor)??;
                    for worker in nonlocal_workers[..tasks].iter_mut() {
                        if let Some(error) = worker.err.take() {
                            return Err(error);
                        }
                    }
                }
            } else {
                // Phase 1: P = B^H psi, local G rows per atom, split across bands.
                if tasks == 1 {
                    nonlocal_project_band_range(
                        &mut nonlocal_workers[0],
                        chunks,
                        *total_projectors,
                        table_slot,
                        n_g,
                        g_max,
                        spinor,
                        psi_band_stride,
                        psi_slot,
                        n_bands,
                        0,
                        timer_ref,
                    )?;
                } else {
                    for worker in nonlocal_workers[..tasks].iter_mut() {
                        worker.err = None;
                    }
                    let shares_ref = &nonlocal_shares[..tasks];
                    let worker_slots = &mut nonlocal_workers[..tasks];
                    let chunks_ref: &[ChunkData<T>] = chunks;
                    let total_proj = *total_projectors;
                    let result = engine.with_exec(|exec| -> Result<(), PlanewaveError> {
                        exec.token()
                            .fork_sized_slots(shares_ref, worker_slots, |task, worker, _child| {
                                let b_start = task * n_bands / tasks;
                                let b_end = (task + 1) * n_bands / tasks;
                                let count = b_end - b_start;
                                let psi_chunk =
                                    &psi_slot[b_start * band_stride..b_end * band_stride];
                                if let Err(error) = nonlocal_project_band_range(
                                    worker,
                                    chunks_ref,
                                    total_proj,
                                    table_slot,
                                    n_g,
                                    g_max,
                                    spinor,
                                    psi_band_stride,
                                    psi_chunk,
                                    count,
                                    task,
                                    timer_ref,
                                ) {
                                    worker.err = Some(error);
                                }
                            })
                            .map_err(PlanewaveError::ThreadPool)?;
                        Ok(())
                    });
                    result.map_err(PlanewaveError::Tensor)??;
                    for worker in nonlocal_workers[..tasks].iter_mut() {
                        if let Some(error) = worker.err.take() {
                            return Err(error);
                        }
                    }
                }

                // Phase 2: sum P over the G-sharing ranks of the process column
                // in canonical [atom][band][spinor][basis] order.
                let p_len = total_projectors
                    .checked_mul(spinor)
                    .and_then(|v| v.checked_mul(n_bands))
                    .ok_or(PlanewaveError::BoxOverflow)?;
                let reduce_len = p_len.checked_mul(2).ok_or(PlanewaveError::BoxOverflow)?;
                if reduce_buf.len() < reduce_len {
                    reduce_buf.resize(reduce_len, 0.0);
                }
                for (task, worker) in nonlocal_workers[..tasks].iter().enumerate() {
                    let b_start = task * n_bands / tasks;
                    let b_end = (task + 1) * n_bands / tasks;
                    let count = b_end - b_start;
                    let mut worker_off = 0usize;
                    let mut global_atom_off = 0usize;
                    for chunk in chunks.iter() {
                        for &n_basis in &chunk.atom_basis {
                            let rows = n_basis * spinor;
                            let seg_len = rows * count;
                            let global_seg_start = global_atom_off + rows * b_start;
                            for (idx, value) in worker.p_buf[worker_off..worker_off + seg_len]
                                .iter()
                                .enumerate()
                            {
                                let dst = global_seg_start + idx;
                                reduce_buf[2 * dst] = value.re.to_f64();
                                reduce_buf[2 * dst + 1] = value.im.to_f64();
                            }
                            worker_off += seg_len;
                            global_atom_off += rows * n_bands;
                        }
                    }
                }
                grid.column()
                    .all_reduce_sum_f64(&mut reduce_buf[..reduce_len])?;
                for (task, worker) in nonlocal_workers[..tasks].iter_mut().enumerate() {
                    let b_start = task * n_bands / tasks;
                    let b_end = (task + 1) * n_bands / tasks;
                    let count = b_end - b_start;
                    let mut worker_off = 0usize;
                    let mut global_atom_off = 0usize;
                    for chunk in chunks.iter() {
                        for &n_basis in &chunk.atom_basis {
                            let rows = n_basis * spinor;
                            let seg_len = rows * count;
                            let global_seg_start = global_atom_off + rows * b_start;
                            for (idx, value) in worker.p_buf[worker_off..worker_off + seg_len]
                                .iter_mut()
                                .enumerate()
                            {
                                let src = global_seg_start + idx;
                                *value = Complex::new(
                                    T::from_f64(reduce_buf[2 * src]),
                                    T::from_f64(reduce_buf[2 * src + 1]),
                                );
                            }
                            worker_off += seg_len;
                            global_atom_off += rows * n_bands;
                        }
                    }
                }

                // Phase 3: X = D P and H psi += B X, split across bands.
                if n_g == 0 {
                    continue;
                }
                if tasks == 1 {
                    nonlocal_back_band_range(
                        &mut nonlocal_workers[0],
                        chunks,
                        d_blocks,
                        table_slot,
                        n_g,
                        g_max,
                        spinor,
                        psi_band_stride,
                        h_slot,
                        n_bands,
                        0,
                        timer_ref,
                    )?;
                } else {
                    for worker in nonlocal_workers[..tasks].iter_mut() {
                        worker.err = None;
                    }
                    let mut task_slots: [NonlocalTaskSlot<'_, T>; MAX_NONLOCAL_TASKS] =
                        std::array::from_fn(|_| None);
                    let mut rest_h = h_slot;
                    for (task, worker) in nonlocal_workers[..tasks].iter_mut().enumerate() {
                        let b_start = task * n_bands / tasks;
                        let b_end = (task + 1) * n_bands / tasks;
                        let count = b_end - b_start;
                        let (h_chunk, tail) = rest_h.split_at_mut(count * band_stride);
                        rest_h = tail;
                        task_slots[task] = Some((worker, h_chunk));
                    }
                    let shares_ref = &nonlocal_shares[..tasks];
                    let active_slots = &mut task_slots[..tasks];
                    let chunks_ref: &[ChunkData<T>] = chunks;
                    let d_blocks_ref: &[Vec<Complex<T>>] = d_blocks;
                    let result = engine.with_exec(|exec| -> Result<(), PlanewaveError> {
                        exec.token()
                            .fork_sized_slots(shares_ref, active_slots, |task, item, _child| {
                                let Some((worker, h_chunk)) = item.as_mut() else {
                                    return;
                                };
                                let b_start = task * n_bands / tasks;
                                let b_end = (task + 1) * n_bands / tasks;
                                let count = b_end - b_start;
                                if let Err(error) = nonlocal_back_band_range(
                                    worker,
                                    chunks_ref,
                                    d_blocks_ref,
                                    table_slot,
                                    n_g,
                                    g_max,
                                    spinor,
                                    psi_band_stride,
                                    h_chunk,
                                    count,
                                    task,
                                    timer_ref,
                                ) {
                                    worker.err = Some(error);
                                }
                            })
                            .map_err(PlanewaveError::ThreadPool)?;
                        Ok(())
                    });
                    result.map_err(PlanewaveError::Tensor)??;
                    for worker in nonlocal_workers[..tasks].iter_mut() {
                        if let Some(error) = worker.err.take() {
                            return Err(error);
                        }
                    }
                }
            }
        }
        if let (Some(timer), Some(start)) = (stage_timer.as_ref(), stage_start) {
            timer.add_nonlocal(start.elapsed().as_nanos() as u64);
        }
        Ok(())
    }

    fn local_diagonal(&self, id: KsId, spin_axis: usize) -> Result<T, PlanewaveError> {
        let value = if self.potential_ncomp == 1 {
            self.potential_avg[0]
        } else if self.spinor == 1 && self.potential_ncomp == 2 {
            if id.spin >= 2 {
                return Err(PlanewaveError::ShapeMismatch {
                    what: "potential spin component",
                    expected: 2,
                    actual: id.spin + 1,
                });
            }
            self.potential_avg[id.spin]
        } else if self.spinor == 2 && self.potential_ncomp == 4 {
            if spin_axis == 0 {
                self.potential_avg[0].add(self.potential_avg[3])
            } else {
                self.potential_avg[0].sub(self.potential_avg[3])
            }
        } else {
            self.potential_avg[0]
        };
        Ok(value)
    }

    fn fill_slot_diagonal(
        &self,
        id: KsId,
        slot_pos: usize,
        g_max_buf: usize,
        out: &mut [T],
    ) -> Result<(), PlanewaveError> {
        // Hand-written contraction: each G row of B D B^H is a single-row
        // bilinear form over the atom projectors, evaluated directly to avoid
        // a tenferro GEMM dispatch per row.
        let table_slot = *self
            .table_slots
            .get(&id)
            .ok_or(PlanewaveError::MissingKsId { id })?;
        let local_g = self.g_map.local_slot(id)?;
        let n_g = local_g.len();
        let spinor = self.spinor;
        let kinetic = self
            .kinetic
            .get(&id)
            .ok_or(PlanewaveError::MissingKsId { id })?;
        for row in 0..n_g {
            for spin_axis in 0..spinor {
                let base = kinetic[row].add(self.local_diagonal(id, spin_axis)?);
                let mut nonlocal = Complex::new(T::zero(), T::zero());
                let mut atom_index = 0usize;
                for chunk in &self.chunks {
                    let valid = chunk.valid_rows(table_slot)?;
                    if valid != n_g {
                        return Err(PlanewaveError::ShapeMismatch {
                            what: "projector valid G rows",
                            expected: n_g,
                            actual: valid,
                        });
                    }
                    let chunk_slice = chunk.slot_slice(table_slot)?;
                    let chunk_g_max = chunk.g_max;
                    let mut col_offset = 0usize;
                    for &n_basis in &chunk.atom_basis {
                        if n_basis > 0 {
                            let rows = n_basis * spinor;
                            let d_block = &self.d_blocks[atom_index];
                            for p in 0..n_basis {
                                let bp = chunk_slice[row + chunk_g_max * (col_offset + p)];
                                for q in 0..n_basis {
                                    let bq =
                                        cconj(chunk_slice[row + chunk_g_max * (col_offset + q)]);
                                    let bq_b = cmul(bp, bq);
                                    let d_index = (p + n_basis * spin_axis)
                                        + rows * (q + n_basis * spin_axis);
                                    nonlocal = cadd(nonlocal, cmul(d_block[d_index], bq_b));
                                }
                            }
                        }
                        col_offset += n_basis;
                        atom_index += 1;
                    }
                }
                let dst = row + g_max_buf * (spin_axis + spinor * slot_pos);
                out[dst] = base.add(nonlocal.re);
            }
        }
        Ok(())
    }
}

impl<T: WaveScalar> BlockOperator<T> for PlaneWaveOperator<T> {
    fn apply(
        &mut self,
        psi: &WaveBlock<T>,
        h: &mut WaveBlock<T>,
        s: Option<&mut WaveBlock<T>>,
    ) -> Result<(), PlanewaveError> {
        self.validate_block_pair(psi)?;
        psi.ensure_compatible(h)?;
        if let Some(s_block) = s.as_deref() {
            psi.ensure_compatible(s_block)?;
        }
        self.apply_local_part(psi, h)?;
        self.add_kinetic(psi, h)?;
        self.apply_nonlocal(psi, h)?;
        if let Some(s_block) = s {
            let shape = s_block.data().shape();
            let g_max = shape[0];
            let spinor = self.spinor;
            let band_cap = shape[2];
            let psi_data = psi.data_slice();
            let s_data = s_block.data_mut();
            for (slot, _) in psi.slots().iter().enumerate() {
                let n_g = psi.n_g()[slot];
                let n_bands = psi.band_local(slot);
                for band in 0..n_bands {
                    for spin_axis in 0..spinor {
                        for row in 0..n_g {
                            let index =
                                row + g_max * (spin_axis + spinor * (band + band_cap * slot));
                            s_data[index] = psi_data[index];
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn diagonals(
        &self,
        slots: &[KsId],
        h: &mut TypedTensor<T>,
        s: Option<&mut TypedTensor<T>>,
    ) -> Result<(), PlanewaveError> {
        let h_shape_slice = h.shape();
        if h_shape_slice.len() != 3 {
            return Err(PlanewaveError::ShapeMismatch {
                what: "diagonal buffer rank",
                expected: 3,
                actual: h_shape_slice.len(),
            });
        }
        let h_shape = [h_shape_slice[0], h_shape_slice[1], h_shape_slice[2]];
        if h_shape[1] != self.spinor {
            return Err(PlanewaveError::ShapeMismatch {
                what: "diagonal spinor",
                expected: self.spinor,
                actual: h_shape[1],
            });
        }
        if h_shape[2] != slots.len() {
            return Err(PlanewaveError::ShapeMismatch {
                what: "diagonal slots",
                expected: slots.len(),
                actual: h_shape[2],
            });
        }
        if let Some(s_tensor) = s.as_deref()
            && s_tensor.shape() != h_shape
        {
            return Err(PlanewaveError::ShapeMismatch {
                what: "S diagonal buffer shape",
                expected: h.n_elements(),
                actual: s_tensor.n_elements(),
            });
        }
        let g_max_buf = h_shape[0];
        for id in slots {
            let n_g = self.g_map.local_slot(*id)?.len();
            if g_max_buf < n_g {
                return Err(PlanewaveError::ShapeMismatch {
                    what: "diagonal G_local_max",
                    expected: n_g,
                    actual: g_max_buf,
                });
            }
        }

        {
            let h_data = h.host_data_mut().map_err(PlanewaveError::Tensor)?;
            let mut s_data_holder = match s {
                Some(tensor) => Some(tensor.host_data_mut().map_err(PlanewaveError::Tensor)?),
                None => None,
            };
            for (slot_pos, id) in slots.iter().enumerate() {
                let n_g = self.g_map.local_slot(*id)?.len();
                let spinor = self.spinor;
                self.fill_slot_diagonal(*id, slot_pos, g_max_buf, h_data)?;
                if let Some(data) = s_data_holder.as_deref_mut() {
                    for spin_axis in 0..spinor {
                        for row in 0..n_g {
                            let dst = row + g_max_buf * (spin_axis + spinor * slot_pos);
                            data[dst] = T::one();
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl<T: WaveScalar> GatherLocal<T> {
    fn ensure_serial_blocks(&mut self, psi: &WaveBlock<T>) -> Result<(), PlanewaveError> {
        let counts_match = self.serial_counts.len() == psi.slots().len()
            && self
                .serial_counts
                .iter()
                .enumerate()
                .all(|(slot, &count)| count == psi.band_local(slot));
        let rebuild = self.serial_slots != psi.slots() || !counts_match;
        if rebuild {
            let counts: Vec<usize> = (0..psi.slots().len())
                .map(|slot| psi.band_local(slot))
                .collect();
            let band_map = BandMap::block_cyclic(&counts, &self.serial_grid, 1, false)?;
            let serial_in = WaveBlock::zeros(
                psi.slots().to_vec(),
                GSphere::Full,
                self.spinor,
                Arc::clone(&self.serial_grid),
                Arc::clone(&self.serial_g_map),
                band_map.clone(),
            )?;
            let serial_out = WaveBlock::zeros(
                psi.slots().to_vec(),
                GSphere::Full,
                self.spinor,
                Arc::clone(&self.serial_grid),
                Arc::clone(&self.serial_g_map),
                band_map,
            )?;
            self.serial_in = Some(serial_in);
            self.serial_out = Some(serial_out);
            self.serial_slots = psi.slots().to_vec();
            self.serial_counts = counts;
        }
        Ok(())
    }

    fn apply(
        &mut self,
        engine: &mut CpuEngine,
        potential: &TypedTensor<T>,
        psi: &WaveBlock<T>,
        h: &mut WaveBlock<T>,
        timer: Option<&StageTimer>,
    ) -> Result<(), PlanewaveError> {
        self.ensure_serial_blocks(psi)?;
        let spinor = self.spinor;
        let pg = self.pg;
        let rank_g = self.rank_g;
        let psi_shape = psi.data().shape();
        let g_max = psi_shape[0];
        let band_cap = psi_shape[2];
        let psi_data = psi.data_slice();
        let h_shape = h.data().shape();
        let h_g_max = h_shape[0];
        let h_band_cap = h_shape[2];

        {
            let Self {
                grid,
                serial_in,
                slot_owners,
                slot_index,
                send_buf,
                recv_buf,
                ..
            } = self;
            let serial_in = serial_in.as_mut().ok_or(PlanewaveError::InvalidData {
                what: "gather serial input block",
            })?;
            let serial_shape = serial_in.data().shape();
            let serial_g_max = serial_shape[0];
            let serial_band_cap = serial_shape[2];
            for (slot, id) in psi.slots().iter().enumerate() {
                let op_slot = *slot_index
                    .get(id)
                    .ok_or(PlanewaveError::MissingKsId { id: *id })?;
                let owners = &slot_owners[op_slot];
                let local_g = owners.counts[rank_g];
                if local_g != psi.n_g()[slot] {
                    return Err(PlanewaveError::IncompatibleBlocks {
                        what: "GMap local row count",
                    });
                }
                let n_bands = psi.band_local(slot);
                for band in 0..n_bands {
                    for &base in &owners.send_displs {
                        for spin_axis in 0..spinor {
                            for row in 0..local_g {
                                let src =
                                    row + g_max * (spin_axis + spinor * (band + band_cap * slot));
                                let value = psi_data[src];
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
                    let serial_data = serial_in.data_mut();
                    for src in 0..pg {
                        let list = &owners.global_by_owner[src];
                        let n_src_g = owners.counts[src];
                        let offset = owners.recv_displs[src];
                        for spin_axis in 0..spinor {
                            for k in 0..n_src_g {
                                let global_g = list[k];
                                let dst = global_g
                                    + serial_g_max
                                        * (spin_axis + spinor * (band + serial_band_cap * slot));
                                let value = recv_buf[offset + k + n_src_g * spin_axis];
                                serial_data[dst] =
                                    Complex::new(T::from_f64(value.re), T::from_f64(value.im));
                            }
                        }
                    }
                }
            }
        }

        {
            let Self {
                serial_fft,
                serial_in,
                serial_out,
                ..
            } = self;
            let serial_in = serial_in.as_ref().ok_or(PlanewaveError::InvalidData {
                what: "gather serial input block",
            })?;
            let serial_out = serial_out.as_mut().ok_or(PlanewaveError::InvalidData {
                what: "gather serial output block",
            })?;
            serial_fft.apply_local_inner(engine, potential, serial_in, serial_out, timer)?;
        }

        {
            let Self {
                serial_out,
                slot_owners,
                slot_index,
                ..
            } = self;
            let serial_out = serial_out.as_ref().ok_or(PlanewaveError::InvalidData {
                what: "gather serial output block",
            })?;
            let serial_shape = serial_out.data().shape();
            let serial_g_max = serial_shape[0];
            let serial_band_cap = serial_shape[2];
            let serial_data = serial_out.data_slice();
            let h_data = h.data_mut();
            for (slot, id) in psi.slots().iter().enumerate() {
                let op_slot = *slot_index
                    .get(id)
                    .ok_or(PlanewaveError::MissingKsId { id: *id })?;
                let owners = &slot_owners[op_slot];
                let local_list = &owners.global_by_owner[rank_g];
                let n_bands = psi.band_local(slot);
                for band in 0..n_bands {
                    for spin_axis in 0..spinor {
                        for (row, &global_g) in local_list.iter().enumerate() {
                            let src = global_g
                                + serial_g_max
                                    * (spin_axis + spinor * (band + serial_band_cap * slot));
                            let dst =
                                row + h_g_max * (spin_axis + spinor * (band + h_band_cap * slot));
                            h_data[dst] = serial_data[src];
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Whether the back projection runs one GEMM per projector chunk.
///
/// With one spinor component the `X` blocks of a chunk's atoms are stored as
/// one matrix of `n_projectors` rows, so `H += B X` reads and writes the H block
/// once per chunk instead of once per atom.  With two components the rows of an
/// atom's block are `[basis, spinor]`, which do not form one strided matrix per
/// component over the chunk, so that case stays per atom (issue #111).
fn nonlocal_back_per_chunk(spinor: usize) -> bool {
    spinor == 1
}

/// Leading dimension and first row of one atom's block in a `P` or `X` buffer
/// of the current chunk: the chunk matrix (leading dimension = projector count
/// of the chunk) for the per-chunk back projection, else the atom's own block.
fn nonlocal_atom_layout<T: WaveScalar>(
    chunk: &ChunkData<T>,
    spinor: usize,
    col_offset: usize,
    rows: usize,
) -> (usize, usize) {
    if nonlocal_back_per_chunk(spinor) {
        (chunk.n_projectors, col_offset)
    } else {
        (rows, 0)
    }
}

/// `H += B_chunk X_chunk` (one spinor component) over `g_count` rows of the
/// projector table starting at `g_start`.
#[allow(clippy::too_many_arguments)]
fn nonlocal_back_chunk<T: WaveScalar>(
    engine: &mut CpuEngine,
    chunk: &ChunkData<T>,
    chunk_slice: &[Complex<T>],
    g_start: usize,
    g_count: usize,
    x_chunk: &[Complex<T>],
    count: usize,
    h: &mut [Complex<T>],
    h_band_stride: isize,
) -> Result<(), PlanewaveError> {
    let n_projectors = chunk.n_projectors;
    T::gemm_into(
        engine,
        [g_count, n_projectors],
        [1, chunk.g_max as isize],
        g_start as isize,
        chunk_slice,
        [n_projectors, count],
        [1, n_projectors as isize],
        0,
        x_chunk,
        [g_count, count],
        [1, h_band_stride],
        0,
        h,
        1,
        0,
        false,
        true,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn nonlocal_pg1_band_range<T: WaveScalar>(
    worker: &mut NonlocalWorker<T>,
    chunks: &[ChunkData<T>],
    d_blocks: &[Vec<Complex<T>>],
    table_slot: usize,
    n_g: usize,
    g_max: usize,
    spinor: usize,
    psi_band_stride: isize,
    psi_chunk: &[Complex<T>],
    h_chunk: &mut [Complex<T>],
    count: usize,
    task: usize,
    timer: Option<&StageTimer>,
) -> Result<(), PlanewaveError> {
    let mut stage_ns = [0u64; NONLOCAL_STAGES];
    let timed = timer.is_some();
    let per_chunk = nonlocal_back_per_chunk(spinor);
    let mut atom_index = 0usize;
    for chunk in chunks.iter() {
        let chunk_slice = chunk.slot_slice(table_slot)?;
        let chunk_g_max = chunk.g_max;
        let mut col_offset = 0usize;
        for &n_basis in &chunk.atom_basis {
            if n_basis > 0 {
                let rows = n_basis * spinor;
                let (ld, row0) = nonlocal_atom_layout(chunk, spinor, col_offset, rows);
                let seg_len = ld.checked_mul(count).ok_or(PlanewaveError::BoxOverflow)?;
                if worker.p_buf.len() < seg_len {
                    worker
                        .p_buf
                        .resize(seg_len, Complex::new(T::zero(), T::zero()));
                }
                if worker.x_buf.len() < seg_len {
                    worker
                        .x_buf
                        .resize(seg_len, Complex::new(T::zero(), T::zero()));
                }
                let p_seg = &mut worker.p_buf[..seg_len];
                let x_seg = &mut worker.x_buf[..seg_len];
                let stage_start = timed.then(Instant::now);
                for spin_axis in 0..spinor {
                    T::gemm_into(
                        &mut worker.engine,
                        [n_g, n_basis],
                        [1, chunk_g_max as isize],
                        (col_offset * chunk_g_max) as isize,
                        chunk_slice,
                        [n_g, count],
                        [1, psi_band_stride],
                        (g_max * spin_axis) as isize,
                        psi_chunk,
                        [n_basis, count],
                        [1, ld as isize],
                        (row0 + n_basis * spin_axis) as isize,
                        p_seg,
                        0,
                        0,
                        true,
                        false,
                    )?;
                }
                if let Some(start) = stage_start {
                    stage_ns[STAGE_NONLOCAL_PROJECTION] += start.elapsed().as_nanos() as u64;
                }
                let d_block = d_blocks
                    .get(atom_index)
                    .ok_or(PlanewaveError::ShapeMismatch {
                        what: "D block count",
                        expected: atom_index + 1,
                        actual: d_blocks.len(),
                    })?;
                let stage_start = timed.then(Instant::now);
                T::gemm_into(
                    &mut worker.engine,
                    [rows, rows],
                    [1, rows as isize],
                    0,
                    d_block,
                    [rows, count],
                    [1, ld as isize],
                    row0 as isize,
                    p_seg,
                    [rows, count],
                    [1, ld as isize],
                    row0 as isize,
                    x_seg,
                    1,
                    0,
                    false,
                    false,
                )?;
                if let Some(start) = stage_start {
                    stage_ns[STAGE_NONLOCAL_D] += start.elapsed().as_nanos() as u64;
                }
                if !per_chunk {
                    let stage_start = timed.then(Instant::now);
                    for spin_axis in 0..spinor {
                        T::gemm_into(
                            &mut worker.engine,
                            [n_g, n_basis],
                            [1, chunk_g_max as isize],
                            (col_offset * chunk_g_max) as isize,
                            chunk_slice,
                            [n_basis, count],
                            [1, rows as isize],
                            (n_basis * spin_axis) as isize,
                            x_seg,
                            [n_g, count],
                            [1, psi_band_stride],
                            (g_max * spin_axis) as isize,
                            h_chunk,
                            1,
                            0,
                            false,
                            true,
                        )?;
                    }
                    if let Some(start) = stage_start {
                        stage_ns[STAGE_NONLOCAL_BACK_PROJECTION] +=
                            start.elapsed().as_nanos() as u64;
                    }
                }
            }
            col_offset += n_basis;
            atom_index += 1;
        }
        if per_chunk && chunk.n_projectors > 0 {
            let stage_start = timed.then(Instant::now);
            nonlocal_back_chunk(
                &mut worker.engine,
                chunk,
                chunk_slice,
                0,
                n_g,
                &worker.x_buf[..chunk.n_projectors * count],
                count,
                h_chunk,
                psi_band_stride,
            )?;
            if let Some(start) = stage_start {
                stage_ns[STAGE_NONLOCAL_BACK_PROJECTION] += start.elapsed().as_nanos() as u64;
            }
        }
    }
    if let Some(timer) = timer {
        timer.add_nonlocal_stages(task, &stage_ns);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn nonlocal_project_band_range<T: WaveScalar>(
    worker: &mut NonlocalWorker<T>,
    chunks: &[ChunkData<T>],
    total_projectors: usize,
    table_slot: usize,
    n_g: usize,
    g_max: usize,
    spinor: usize,
    psi_band_stride: isize,
    psi_chunk: &[Complex<T>],
    count: usize,
    task: usize,
    timer: Option<&StageTimer>,
) -> Result<(), PlanewaveError> {
    let p_len = total_projectors
        .checked_mul(spinor)
        .and_then(|v| v.checked_mul(count))
        .ok_or(PlanewaveError::BoxOverflow)?;
    if worker.p_buf.len() < p_len {
        worker
            .p_buf
            .resize(p_len, Complex::new(T::zero(), T::zero()));
    }
    worker.p_buf[..p_len].fill(Complex::new(T::zero(), T::zero()));
    if n_g == 0 {
        return Ok(());
    }
    let mut stage_ns = [0u64; NONLOCAL_STAGES];
    let timed = timer.is_some();
    let mut atom_off = 0usize;
    for chunk in chunks.iter() {
        let chunk_slice = chunk.slot_slice(table_slot)?;
        let chunk_g_max = chunk.g_max;
        let mut col_offset = 0usize;
        for &n_basis in &chunk.atom_basis {
            let rows = n_basis * spinor;
            let seg_len = rows * count;
            if n_basis > 0 {
                let stage_start = timed.then(Instant::now);
                for spin_axis in 0..spinor {
                    T::gemm_into(
                        &mut worker.engine,
                        [n_g, n_basis],
                        [1, chunk_g_max as isize],
                        (col_offset * chunk_g_max) as isize,
                        chunk_slice,
                        [n_g, count],
                        [1, psi_band_stride],
                        (g_max * spin_axis) as isize,
                        psi_chunk,
                        [n_basis, count],
                        [1, rows as isize],
                        (atom_off + n_basis * spin_axis) as isize,
                        &mut worker.p_buf[..p_len],
                        0,
                        0,
                        true,
                        false,
                    )?;
                }
                if let Some(start) = stage_start {
                    stage_ns[STAGE_NONLOCAL_PROJECTION] += start.elapsed().as_nanos() as u64;
                }
            }
            atom_off += seg_len;
            col_offset += n_basis;
        }
    }
    debug_assert_eq!(atom_off, p_len);
    if let Some(timer) = timer {
        timer.add_nonlocal_stages(task, &stage_ns);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn nonlocal_back_band_range<T: WaveScalar>(
    worker: &mut NonlocalWorker<T>,
    chunks: &[ChunkData<T>],
    d_blocks: &[Vec<Complex<T>>],
    table_slot: usize,
    n_g: usize,
    g_max: usize,
    spinor: usize,
    psi_band_stride: isize,
    h_chunk: &mut [Complex<T>],
    count: usize,
    task: usize,
    timer: Option<&StageTimer>,
) -> Result<(), PlanewaveError> {
    let mut stage_ns = [0u64; NONLOCAL_STAGES];
    let timed = timer.is_some();
    let per_chunk = nonlocal_back_per_chunk(spinor);
    let mut atom_off = 0usize;
    let mut atom_index = 0usize;
    for chunk in chunks.iter() {
        let chunk_slice = chunk.slot_slice(table_slot)?;
        let chunk_g_max = chunk.g_max;
        let mut col_offset = 0usize;
        for &n_basis in &chunk.atom_basis {
            let rows = n_basis * spinor;
            let seg_len = rows * count;
            if n_basis > 0 {
                let (ld, row0) = nonlocal_atom_layout(chunk, spinor, col_offset, rows);
                let x_len = ld.checked_mul(count).ok_or(PlanewaveError::BoxOverflow)?;
                if worker.x_buf.len() < x_len {
                    worker
                        .x_buf
                        .resize(x_len, Complex::new(T::zero(), T::zero()));
                }
                let p_seg = &worker.p_buf[atom_off..atom_off + seg_len];
                let x_seg = &mut worker.x_buf[..x_len];
                let d_block = d_blocks
                    .get(atom_index)
                    .ok_or(PlanewaveError::ShapeMismatch {
                        what: "D block count",
                        expected: atom_index + 1,
                        actual: d_blocks.len(),
                    })?;
                let stage_start = timed.then(Instant::now);
                T::gemm_into(
                    &mut worker.engine,
                    [rows, rows],
                    [1, rows as isize],
                    0,
                    d_block,
                    [rows, count],
                    [1, rows as isize],
                    0,
                    p_seg,
                    [rows, count],
                    [1, ld as isize],
                    row0 as isize,
                    x_seg,
                    1,
                    0,
                    false,
                    false,
                )?;
                if let Some(start) = stage_start {
                    stage_ns[STAGE_NONLOCAL_D] += start.elapsed().as_nanos() as u64;
                }
                if !per_chunk {
                    let stage_start = timed.then(Instant::now);
                    for spin_axis in 0..spinor {
                        T::gemm_into(
                            &mut worker.engine,
                            [n_g, n_basis],
                            [1, chunk_g_max as isize],
                            (col_offset * chunk_g_max) as isize,
                            chunk_slice,
                            [n_basis, count],
                            [1, rows as isize],
                            (n_basis * spin_axis) as isize,
                            x_seg,
                            [n_g, count],
                            [1, psi_band_stride],
                            (g_max * spin_axis) as isize,
                            h_chunk,
                            1,
                            0,
                            false,
                            true,
                        )?;
                    }
                    if let Some(start) = stage_start {
                        stage_ns[STAGE_NONLOCAL_BACK_PROJECTION] +=
                            start.elapsed().as_nanos() as u64;
                    }
                }
            }
            atom_off += seg_len;
            col_offset += n_basis;
            atom_index += 1;
        }
        if per_chunk && chunk.n_projectors > 0 {
            let stage_start = timed.then(Instant::now);
            nonlocal_back_chunk(
                &mut worker.engine,
                chunk,
                chunk_slice,
                0,
                n_g,
                &worker.x_buf[..chunk.n_projectors * count],
                count,
                h_chunk,
                psi_band_stride,
            )?;
            if let Some(start) = stage_start {
                stage_ns[STAGE_NONLOCAL_BACK_PROJECTION] += start.elapsed().as_nanos() as u64;
            }
        }
    }
    if let Some(timer) = timer {
        timer.add_nonlocal_stages(task, &stage_ns);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn nonlocal_g_split_project<T: WaveScalar>(
    worker: &mut NonlocalWorker<T>,
    chunks: &[ChunkData<T>],
    total_projectors: usize,
    table_slot: usize,
    n_g: usize,
    g_max: usize,
    spinor: usize,
    psi_band_stride: isize,
    psi_slot: &[Complex<T>],
    count: usize,
    g_start: usize,
    g_end: usize,
    task: usize,
    timer: Option<&StageTimer>,
) -> Result<(), PlanewaveError> {
    let p_len = total_projectors
        .checked_mul(spinor)
        .and_then(|value| value.checked_mul(count))
        .ok_or(PlanewaveError::BoxOverflow)?;
    if worker.p_buf.len() < p_len {
        worker
            .p_buf
            .resize(p_len, Complex::new(T::zero(), T::zero()));
    }
    worker.p_buf[..p_len].fill(Complex::new(T::zero(), T::zero()));
    let g_count = g_end - g_start;
    if n_g == 0 || g_count == 0 {
        return Ok(());
    }
    let mut stage_ns = [0u64; NONLOCAL_STAGES];
    let timed = timer.is_some();
    let mut atom_off = 0usize;
    for chunk in chunks.iter() {
        let chunk_slice = chunk.slot_slice(table_slot)?;
        let chunk_g_max = chunk.g_max;
        let mut col_offset = 0usize;
        for &n_basis in &chunk.atom_basis {
            let rows = n_basis * spinor;
            let seg_len = rows * count;
            if n_basis > 0 {
                let stage_start = timed.then(Instant::now);
                for spin_axis in 0..spinor {
                    T::gemm_into(
                        &mut worker.engine,
                        [g_count, n_basis],
                        [1, chunk_g_max as isize],
                        (col_offset * chunk_g_max + g_start) as isize,
                        chunk_slice,
                        [g_count, count],
                        [1, psi_band_stride],
                        (g_max * spin_axis + g_start) as isize,
                        psi_slot,
                        [n_basis, count],
                        [1, rows as isize],
                        (atom_off + n_basis * spin_axis) as isize,
                        &mut worker.p_buf[..p_len],
                        0,
                        0,
                        true,
                        false,
                    )?;
                }
                if let Some(start) = stage_start {
                    stage_ns[STAGE_NONLOCAL_PROJECTION] += start.elapsed().as_nanos() as u64;
                }
            }
            atom_off += seg_len;
            col_offset += n_basis;
        }
    }
    debug_assert_eq!(atom_off, p_len);
    if let Some(timer) = timer {
        timer.add_nonlocal_stages(task, &stage_ns);
    }
    Ok(())
}

fn nonlocal_apply_d<T: WaveScalar>(
    engine: &mut CpuEngine,
    chunks: &[ChunkData<T>],
    d_blocks: &[Vec<Complex<T>>],
    spinor: usize,
    count: usize,
    p_buf: &[Complex<T>],
    x_buf: &mut [Complex<T>],
) -> Result<(), PlanewaveError> {
    let mut atom_off = 0usize;
    let mut atom_index = 0usize;
    for chunk in chunks.iter() {
        let chunk_off = atom_off;
        let mut col_offset = 0usize;
        for &n_basis in &chunk.atom_basis {
            let rows = n_basis * spinor;
            let seg_len = rows * count;
            if rows > 0 && count > 0 {
                let d_block = d_blocks
                    .get(atom_index)
                    .ok_or(PlanewaveError::ShapeMismatch {
                        what: "D block count",
                        expected: atom_index + 1,
                        actual: d_blocks.len(),
                    })?;
                let p_seg = &p_buf[atom_off..atom_off + seg_len];
                // `X` takes the chunk layout that the back projection reads.
                let (ld, x_seg) = if nonlocal_back_per_chunk(spinor) {
                    let chunk_len = chunk.n_projectors * count;
                    let x_chunk = &mut x_buf[chunk_off..chunk_off + chunk_len];
                    (chunk.n_projectors, &mut x_chunk[col_offset..])
                } else {
                    (rows, &mut x_buf[atom_off..atom_off + seg_len])
                };
                T::gemm_into(
                    engine,
                    [rows, rows],
                    [1, rows as isize],
                    0,
                    d_block,
                    [rows, count],
                    [1, rows as isize],
                    0,
                    p_seg,
                    [rows, count],
                    [1, ld as isize],
                    0,
                    x_seg,
                    1,
                    0,
                    false,
                    false,
                )?;
            }
            atom_off += seg_len;
            col_offset += n_basis;
            atom_index += 1;
        }
    }
    debug_assert_eq!(atom_off, p_buf.len());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn nonlocal_g_split_back<T: WaveScalar>(
    worker: &mut NonlocalWorker<T>,
    chunks: &[ChunkData<T>],
    table_slot: usize,
    spinor: usize,
    x_buf: &[Complex<T>],
    count: usize,
    g_start: usize,
    g_end: usize,
    task: usize,
    timer: Option<&StageTimer>,
) -> Result<(), PlanewaveError> {
    let g_count = g_end - g_start;
    let part_len = g_count * spinor * count;
    if worker.h_part.len() < part_len {
        worker
            .h_part
            .resize(part_len, Complex::new(T::zero(), T::zero()));
    }
    worker.h_part[..part_len].fill(Complex::new(T::zero(), T::zero()));
    if g_count == 0 {
        return Ok(());
    }
    let mut stage_ns = [0u64; NONLOCAL_STAGES];
    let timed = timer.is_some();
    let mut atom_off = 0usize;
    for chunk in chunks.iter() {
        let chunk_slice = chunk.slot_slice(table_slot)?;
        if nonlocal_back_per_chunk(spinor) {
            let x_len = chunk.n_projectors * count;
            if x_len > 0 {
                let stage_start = timed.then(Instant::now);
                nonlocal_back_chunk(
                    &mut worker.engine,
                    chunk,
                    chunk_slice,
                    g_start,
                    g_count,
                    &x_buf[atom_off..atom_off + x_len],
                    count,
                    &mut worker.h_part[..part_len],
                    g_count as isize,
                )?;
                if let Some(start) = stage_start {
                    stage_ns[STAGE_NONLOCAL_BACK_PROJECTION] += start.elapsed().as_nanos() as u64;
                }
            }
            atom_off += x_len;
            continue;
        }
        let chunk_g_max = chunk.g_max;
        let mut col_offset = 0usize;
        for &n_basis in &chunk.atom_basis {
            let rows = n_basis * spinor;
            let seg_len = rows * count;
            if n_basis > 0 {
                let stage_start = timed.then(Instant::now);
                for spin_axis in 0..spinor {
                    T::gemm_into(
                        &mut worker.engine,
                        [g_count, n_basis],
                        [1, chunk_g_max as isize],
                        (col_offset * chunk_g_max + g_start) as isize,
                        chunk_slice,
                        [n_basis, count],
                        [1, rows as isize],
                        (atom_off + n_basis * spin_axis) as isize,
                        x_buf,
                        [g_count, count],
                        [1, (g_count * spinor) as isize],
                        (g_count * spin_axis) as isize,
                        &mut worker.h_part[..part_len],
                        1,
                        0,
                        false,
                        true,
                    )?;
                }
                if let Some(start) = stage_start {
                    stage_ns[STAGE_NONLOCAL_BACK_PROJECTION] += start.elapsed().as_nanos() as u64;
                }
            }
            atom_off += seg_len;
            col_offset += n_basis;
        }
    }
    if let Some(timer) = timer {
        timer.add_nonlocal_stages(task, &stage_ns);
    }
    Ok(())
}

fn maps_from_table(map_table: BTreeMap<KsId, Arc<SphereBoxMap>>) -> Vec<(KsId, Arc<SphereBoxMap>)> {
    map_table.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::nonlocal_split_g_rows;

    #[test]
    fn g_row_split_choice_matches_measured_crossover() {
        let elem = 16usize;
        let n_g = 103_379usize;
        let projectors = 8 * 18usize;

        // One thread never uses the fallback.
        assert!(!nonlocal_split_g_rows(1, 8, n_g, projectors, 1, elem));
        // A table below the 4 MiB floor stays on the band-parallel path.
        assert!(!nonlocal_split_g_rows(8, 8, 2_000, 4 * 18, 1, elem));
        assert!(!nonlocal_split_g_rows(12, 8, 2_000, 4 * 18, 1, elem));
        // A 6.3 MB (6.0 MiB) table is above the floor and uses the split.
        assert!(nonlocal_split_g_rows(8, 8, 5_497, 4 * 18, 1, elem));
        assert!(nonlocal_split_g_rows(12, 8, 5_497, 4 * 18, 1, elem));

        // 132^3, n_g = 103,379, 8 atoms x 18 projectors: 238 MB (227 MiB).
        // 8 threads: split through 256 bands, band-parallel from 257.
        assert!(nonlocal_split_g_rows(8, 8, n_g, projectors, 1, elem));
        assert!(nonlocal_split_g_rows(8, 256, n_g, projectors, 1, elem));
        assert!(!nonlocal_split_g_rows(8, 257, n_g, projectors, 1, elem));
        assert!(!nonlocal_split_g_rows(8, 640, n_g, projectors, 1, elem));
        // 12 threads: split through the 640-band staging cap.
        assert!(nonlocal_split_g_rows(12, 8, n_g, projectors, 1, elem));
        assert!(nonlocal_split_g_rows(12, 256, n_g, projectors, 1, elem));
        assert!(nonlocal_split_g_rows(12, 640, n_g, projectors, 1, elem));
        assert!(!nonlocal_split_g_rows(12, 641, n_g, projectors, 1, elem));

        // 64 atoms x 18 projectors at 32 and 48 bands use the split at 8 and 12
        // threads.
        let projectors64 = 64 * 18usize;
        assert!(nonlocal_split_g_rows(8, 32, n_g, projectors64, 1, elem));
        assert!(nonlocal_split_g_rows(8, 48, n_g, projectors64, 1, elem));
        assert!(nonlocal_split_g_rows(12, 32, n_g, projectors64, 1, elem));
        assert!(nonlocal_split_g_rows(12, 48, n_g, projectors64, 1, elem));

        // The staging-memory cap is about 1 GiB: spinor 2 at 400 bands exceeds
        // it even below the 640-band limit.
        assert!(!nonlocal_split_g_rows(12, 400, n_g, projectors, 2, elem));
        assert!(nonlocal_split_g_rows(12, 300, n_g, projectors, 2, elem));

        // 2 threads: the limit is 64 bands; the pg > 1 test's 2 bands use it.
        assert!(nonlocal_split_g_rows(2, 2, n_g, projectors, 1, elem));
        assert!(!nonlocal_split_g_rows(2, 65, n_g, projectors, 1, elem));
    }
}
