//! Block application of `H` and `S` (steps 2a.4 and 2b.2).
//!
//! The local part is the kinetic diagonal plus the wavefunction FFT round trip
//! through the potential `V_eff` on the wavefunction box.  The nonlocal part
//! uses the stored projector chunks and the caller's atom-block matrices:
//! `P = B^H psi` (summed over the G-sharing ranks of the process column),
//! `H psi += B D P` and, for ultrasoft and PAW species,
//! `S psi = psi + B q P` with the same `P`.
//!
//! Wavefunctions are complex on the full sphere or real on the half sphere at
//! Gamma ([`GSphere::RealGamma`]); the mode is that of the operator's spheres.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex, Complex64, TypedTensor};
use tenro_crystal::Cell;

use crate::atoms::ProjectorTable;
use crate::comm::ProcessGrid;
use crate::eigen::SharedEngine;
use crate::error::PlanewaveError;
use crate::fft::WavefunctionFft;
use crate::nonlocal::Nonlocal;
use crate::scalar::{WaveScalar, cadd, cscale};
use crate::sphere::{BandMap, FftBox, GMap, GSphere, KsId, SphereBoxMap, WaveBlock};
use crate::timing::{StageTimer, StageTimings};

/// Application of `H` and `S` to a block of wavefunctions.
///
/// The signatures follow `docs/architecture.md` (`BlockOperator`).  This trait
/// is the layout-side operator trait; the dense test operator of step 2a.5
/// still carries its own local copy of the trait until it is wired to the
/// layout types.
pub trait BlockOperator<T: WaveScalar> {
    /// Write `H psi` and `S psi` for `psi`.  `s` may be `None`; with `S = 1`
    /// (norm-conserving species) a supplied `s` receives a copy of `psi`.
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
    mode: GSphere,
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

/// Nonlocal part in the element type of the sphere mode.
enum NonlocalPart<T: WaveScalar> {
    Full(Nonlocal<Complex<T>>),
    Gamma(Nonlocal<T>),
}

/// Call the same method of [`Nonlocal`] in either element type.
macro_rules! with_nonlocal {
    ($part:expr, $inner:ident => $body:expr) => {
        match $part {
            NonlocalPart::Full($inner) => $body,
            NonlocalPart::Gamma($inner) => $body,
        }
    };
}

impl<T: WaveScalar> NonlocalPart<T> {
    fn check_rows(&self, id: KsId, n_g: usize) -> Result<(), PlanewaveError> {
        with_nonlocal!(self, part => part.check_rows(id, n_g))
    }

    fn diagonal(&self, id: KsId, row: usize, spin_axis: usize) -> Result<(T, T), PlanewaveError> {
        with_nonlocal!(self, part => part.diagonal(id, row, spin_axis))
    }
}

/// Block Hamiltonian and overlap on the plane-wave layout.
pub struct PlaneWaveOperator<T: WaveScalar> {
    coarse: FftBox,
    grid: Arc<ProcessGrid>,
    g_map: Arc<GMap>,
    slots: Vec<KsId>,
    spinor: usize,
    potential: TypedTensor<T>,
    potential_ncomp: usize,
    potential_avg: Vec<T>,
    mode: GSphere,
    nonlocal: NonlocalPart<T>,
    kinetic: BTreeMap<KsId, Vec<T>>,
    engine: SharedEngine,
    kernel: LocalKernel<T>,
    stage_timer: Option<StageTimer>,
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

impl<T: WaveScalar> PlaneWaveOperator<T> {
    /// Build a block operator for `projectors`, `potential`, and per-atom
    /// matrices `d_blocks`.
    ///
    /// `d_blocks[atom]` is a column-major matrix of dimension
    /// `(n_basis(atom) * spinor) x (n_basis(atom) * spinor)` in the projector
    /// order of the chunk (atom, then channel, then harmonic) with the spinor
    /// axis outside the projector index.  The matrix is block diagonal in
    /// atoms.  For ultrasoft and PAW species it is the sum of the ionic part,
    /// the augmentation part `int V Q_ij` ([`crate::AugmentationIntegrals`]) and,
    /// for PAW, the on-site part.  With `spinor = 1` and a two-component
    /// potential, `2 n_atoms` blocks (all atoms of spin up, then of spin down)
    /// may be given instead of `n_atoms`.
    ///
    /// The sphere mode of `maps` selects complex wavefunctions on the full
    /// sphere or real ones on the half sphere at Gamma; all slots share it.
    /// At Gamma the `D` blocks must be real.
    ///
    /// The overlap is `S = 1` until [`Self::set_overlap`] is called.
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

        let mut mode = GSphere::Full;
        let mut g0_rows = Vec::with_capacity(slots.len());
        for (index, id) in slots.iter().enumerate() {
            let sphere = map_table
                .get(id)
                .ok_or(PlanewaveError::MissingKsId { id: *id })?
                .sphere();
            if index == 0 {
                mode = sphere.mode();
            } else if sphere.mode() != mode {
                return Err(PlanewaveError::ModeMismatch {
                    expected: mode,
                    found: sphere.mode(),
                });
            }
            g0_rows.push(match sphere.mode() {
                GSphere::Full => None,
                GSphere::RealGamma => sphere
                    .g0_index()
                    .and_then(|g0| g_map.local_slot(*id).ok()?.iter().position(|&g| g == g0)),
            });
        }
        if mode == GSphere::RealGamma && spinor != 1 {
            return Err(PlanewaveError::SpinorRealGamma);
        }
        let spins = if spinor == 1 && potential_ncomp == 2 {
            2
        } else {
            1
        };
        let threads = engine.num_threads();
        let nonlocal = match mode {
            GSphere::Full => NonlocalPart::Full(Nonlocal::new(
                &projectors,
                g0_rows,
                spinor,
                spins,
                &d_blocks,
                threads,
            )?),
            GSphere::RealGamma => NonlocalPart::Gamma(Nonlocal::new(
                &projectors,
                g0_rows,
                spinor,
                spins,
                &d_blocks,
                threads,
            )?),
        };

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
                mode,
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

        Ok(Self {
            coarse,
            grid,
            g_map,
            slots,
            spinor,
            potential,
            potential_ncomp,
            potential_avg,
            mode,
            nonlocal,
            kinetic,
            engine: Rc::new(RefCell::new(engine)),
            kernel,
            stage_timer: None,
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
        with_nonlocal!(&self.nonlocal, part => part.g_row_split_taken())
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

    /// Sphere mode of the wavefunctions this operator acts on.
    pub fn sphere(&self) -> GSphere {
        self.mode
    }

    /// Set the overlap metric `S = 1 + sum_a B_a q_a B_a^H` of ultrasoft and
    /// PAW species, or remove it with `None` (`S = 1`).
    ///
    /// `q_blocks[atom]` has the layout of the `D` blocks of [`Self::new`] (see
    /// [`crate::AugmentationIntegrals::overlap_blocks`]); `q` does not depend on the spin. The
    /// projections `B^H psi` are formed once per [`BlockOperator::apply`] and
    /// used for both `H` and `S`.
    ///
    /// # Errors
    ///
    /// Returns typed errors for a wrong block count or size, non-finite values,
    /// and complex blocks with real wavefunctions at Gamma.
    pub fn set_overlap(
        &mut self,
        q_blocks: Option<&[Vec<Complex<T>>]>,
    ) -> Result<(), PlanewaveError> {
        with_nonlocal!(&mut self.nonlocal, part => part.set_overlap(q_blocks))
    }

    /// Copy new `D` blocks (ionic, augmentation and on-site parts summed) into
    /// the operator's existing buffers.
    ///
    /// The blocks must have the count and sizes given to [`Self::new`]. This is
    /// the allocation-free update path of an SCF loop, next to
    /// [`Self::update_potential`].
    ///
    /// # Errors
    ///
    /// Returns typed errors for a wrong block count or size, non-finite values,
    /// and complex blocks with real wavefunctions at Gamma. The stored blocks
    /// are unchanged on error.
    pub fn update_d_blocks(&mut self, d_blocks: &[Vec<Complex<T>>]) -> Result<(), PlanewaveError> {
        with_nonlocal!(&mut self.nonlocal, part => part.update_d_blocks(d_blocks))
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
        if psi.sphere() != self.mode {
            return Err(PlanewaveError::ModeMismatch {
                expected: self.mode,
                found: psi.sphere(),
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
        s: Option<&mut WaveBlock<T>>,
    ) -> Result<(), PlanewaveError> {
        let stage_start = self.stage_timer.as_ref().map(|_| Instant::now());
        let Self {
            grid,
            nonlocal,
            engine,
            stage_timer,
            ..
        } = self;
        let mut engine = engine.borrow_mut();
        let engine: &mut CpuEngine = &mut engine;
        let timer = stage_timer.as_ref();
        let psi_data = psi.data_slice();
        let h_data = h.data_mut();
        let s_data = s.map(WaveBlock::data_mut);
        match nonlocal {
            NonlocalPart::Full(part) => {
                part.apply(engine, grid, psi, psi_data, h_data, s_data, timer)?;
            }
            NonlocalPart::Gamma(part) => {
                let psi_real = T::as_real(psi_data)?;
                T::with_real_mut(h_data, |h_real| match s_data {
                    Some(s_data) => T::with_real_mut(s_data, |s_real| {
                        part.apply(engine, grid, psi, psi_real, h_real, Some(s_real), timer)
                    })
                    .map_err(PlanewaveError::Tensor)
                    .and_then(|result| result),
                    None => part.apply(engine, grid, psi, psi_real, h_real, None, timer),
                })??;
            }
        }
        if let (Some(timer), Some(start)) = (timer, stage_start) {
            timer.add_nonlocal(start.elapsed().as_nanos() as u64);
        }
        Ok(())
    }

    /// Copy the valid coefficients of `psi`.
    fn copy_valid(&self, psi: &WaveBlock<T>, out: &mut WaveBlock<T>) {
        let shape = psi.data().shape();
        let (g_max, band_cap) = (shape[0], shape[2]);
        let source = psi.data_slice();
        let target = out.data_mut();
        for slot in 0..psi.slots().len() {
            let n_g = psi.n_g()[slot];
            for column in 0..self.spinor * psi.band_local(slot) {
                let start = g_max * (column + self.spinor * band_cap * slot);
                target[start..start + n_g].copy_from_slice(&source[start..start + n_g]);
            }
        }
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
        h: &mut [T],
        mut s: Option<&mut [T]>,
    ) -> Result<(), PlanewaveError> {
        let n_g = self.g_map.local_slot(id)?.len();
        let spinor = self.spinor;
        let kinetic = self
            .kinetic
            .get(&id)
            .ok_or(PlanewaveError::MissingKsId { id })?;
        self.nonlocal.check_rows(id, n_g)?;
        for (row, &kinetic_value) in kinetic.iter().enumerate().take(n_g) {
            for spin_axis in 0..spinor {
                let base = kinetic_value.add(self.local_diagonal(id, spin_axis)?);
                let (d_part, q_part) = self.nonlocal.diagonal(id, row, spin_axis)?;
                let dst = row + g_max_buf * (spin_axis + spinor * slot_pos);
                h[dst] = base.add(d_part);
                if let Some(s) = s.as_deref_mut() {
                    s[dst] = T::one().add(q_part);
                }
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
        let mut s = s;
        if let Some(s_block) = s.as_deref_mut() {
            self.copy_valid(psi, s_block);
        }
        // Without an overlap metric `S = 1` and only `H` has a nonlocal part.
        let overlap = with_nonlocal!(&self.nonlocal, part => part.has_overlap());
        self.apply_nonlocal(psi, h, s.filter(|_| overlap))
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
                self.fill_slot_diagonal(
                    *id,
                    slot_pos,
                    g_max_buf,
                    h_data,
                    s_data_holder.as_deref_mut(),
                )?;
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
            let (block_size, gamma_pairs) = match self.mode {
                GSphere::Full => (1, false),
                GSphere::RealGamma => (2, true),
            };
            let band_map =
                BandMap::block_cyclic(&counts, &self.serial_grid, block_size, gamma_pairs)?;
            let serial_in = WaveBlock::zeros(
                psi.slots().to_vec(),
                self.mode,
                self.spinor,
                Arc::clone(&self.serial_grid),
                Arc::clone(&self.serial_g_map),
                band_map.clone(),
            )?;
            let serial_out = WaveBlock::zeros(
                psi.slots().to_vec(),
                self.mode,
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

fn maps_from_table(map_table: BTreeMap<KsId, Arc<SphereBoxMap>>) -> Vec<(KsId, Arc<SphereBoxMap>)> {
    map_table.into_iter().collect()
}
