//! Nonlocal part of `H` and `S`: `P = B^H psi`, `X = D P`, `H psi += B X` and,
//! with an overlap metric, `S psi += B q P` from the same `P`.
//!
//! The kernels are generic over the element of the projector, `P` and `X`
//! matrices ([`NonlocalElem`]): complex numbers on the full sphere, real
//! numbers on the half sphere at Gamma. There a column of `n_g` coefficients is
//! a real column of `2 n_g` rows `(re, im)`, and
//! `<beta|psi> = 2 sum_{G stored} (re re + im im) - beta(0) psi(0)`
//! (`docs/performance.md`, "Real wavefunctions at Gamma").
//!
//! With one spinor component `B X` is one GEMM per projector chunk (all atoms of
//! the chunk); with two it is one GEMM per atom and component (issue #111).

use std::collections::BTreeMap;
use std::time::Instant;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex, Complex64};

use crate::atoms::{ProjectorChunkSource, ProjectorTable};
use crate::comm::ProcessGrid;
use crate::error::PlanewaveError;
use crate::scalar::{WaveScalar, cadd};
use crate::sphere::{KsId, WaveBlock};
use crate::timing::{
    NONLOCAL_STAGES, STAGE_NONLOCAL_BACK_PROJECTION, STAGE_NONLOCAL_D, STAGE_NONLOCAL_PROJECTION,
    StageTimer,
};

/// Element of the projector, `P`, `X` and atom-block matrices.
pub(crate) trait NonlocalElem: Copy + PartialEq + Send + Sync + 'static {
    /// Real scalar of the wavefunctions.
    type Real: WaveScalar;
    /// Matrix rows of one G vector.
    const ROWS: usize;
    /// Real numbers per element in the reduction buffer.
    const REALS: usize;

    fn zero() -> Self;
    fn plus(self, other: Self) -> Self;
    fn to_complex(self) -> Complex<Self::Real>;
    /// An atom-block matrix element; `None` if this element type cannot hold it.
    fn from_matrix(value: Complex<Self::Real>) -> Option<Self>;
    /// Append the matrix rows of one projector value.
    fn push_projector(value: Complex64, is_g0: bool, data: &mut Vec<Self>);
    /// Projector value of G row `row` in a column of `data`.
    fn projector(column: &[Self], row: usize) -> Complex<Self::Real>;
    fn store(self, out: &mut [f64]);
    fn load(values: &[f64]) -> Self;

    /// `out = lhs rhs` or `out += lhs rhs`.
    fn gemm(
        engine: &mut CpuEngine,
        lhs: Mat<'_, Self>,
        rhs: Mat<'_, Self>,
        out: MatMut<'_, Self>,
        accumulate: bool,
    ) -> Result<(), PlanewaveError>;

    /// `out = <lhs|rhs>` over the given rows. `g0` is the G row (of the given
    /// rows) that holds `G = 0`; it counts once on the half sphere.
    fn project(
        engine: &mut CpuEngine,
        lhs: Mat<'_, Self>,
        rhs: Mat<'_, Self>,
        out: MatMut<'_, Self>,
        g0: Option<usize>,
    ) -> Result<(), PlanewaveError>;
}

/// Column-major matrix inside a slice.
#[derive(Clone, Copy)]
pub(crate) struct Mat<'a, E> {
    pub data: &'a [E],
    pub offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub ld: usize,
}

/// Mutable column-major matrix inside a slice.
pub(crate) struct MatMut<'a, E> {
    pub data: &'a mut [E],
    pub offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub ld: usize,
}

impl<T: WaveScalar> NonlocalElem for Complex<T> {
    type Real = T;
    const ROWS: usize = 1;
    const REALS: usize = 2;

    #[inline]
    fn zero() -> Self {
        Complex::new(T::zero(), T::zero())
    }
    #[inline]
    fn plus(self, other: Self) -> Self {
        cadd(self, other)
    }
    #[inline]
    fn to_complex(self) -> Complex<T> {
        self
    }
    fn from_matrix(value: Complex<T>) -> Option<Self> {
        Some(value)
    }
    fn push_projector(value: Complex64, _is_g0: bool, data: &mut Vec<Self>) {
        data.push(Complex::new(T::from_f64(value.re), T::from_f64(value.im)));
    }
    #[inline]
    fn projector(column: &[Self], row: usize) -> Complex<T> {
        column[row]
    }
    #[inline]
    fn store(self, out: &mut [f64]) {
        out[0] = self.re.to_f64();
        out[1] = self.im.to_f64();
    }
    #[inline]
    fn load(values: &[f64]) -> Self {
        Complex::new(T::from_f64(values[0]), T::from_f64(values[1]))
    }

    fn gemm(
        engine: &mut CpuEngine,
        lhs: Mat<'_, Self>,
        rhs: Mat<'_, Self>,
        out: MatMut<'_, Self>,
        accumulate: bool,
    ) -> Result<(), PlanewaveError> {
        complex_gemm(engine, lhs, rhs, out, false, accumulate)
    }

    fn project(
        engine: &mut CpuEngine,
        lhs: Mat<'_, Self>,
        rhs: Mat<'_, Self>,
        out: MatMut<'_, Self>,
        _g0: Option<usize>,
    ) -> Result<(), PlanewaveError> {
        complex_gemm(engine, lhs, rhs, out, true, false)
    }
}

/// `out = lhs rhs`, or `out = lhs^H rhs` with `adjoint`.
fn complex_gemm<T: WaveScalar>(
    engine: &mut CpuEngine,
    lhs: Mat<'_, Complex<T>>,
    rhs: Mat<'_, Complex<T>>,
    out: MatMut<'_, Complex<T>>,
    adjoint: bool,
    accumulate: bool,
) -> Result<(), PlanewaveError> {
    T::gemm_into(
        engine,
        [lhs.rows, lhs.cols],
        [1, lhs.ld as isize],
        lhs.offset as isize,
        lhs.data,
        [rhs.rows, rhs.cols],
        [1, rhs.ld as isize],
        rhs.offset as isize,
        rhs.data,
        [out.rows, out.cols],
        [1, out.ld as isize],
        out.offset as isize,
        out.data,
        usize::from(!adjoint),
        0,
        adjoint,
        accumulate,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn real_gemm<T: WaveScalar>(
    engine: &mut CpuEngine,
    alpha: T,
    lhs: Mat<'_, T>,
    rhs: Mat<'_, T>,
    out: &mut MatMut<'_, T>,
    transpose: bool,
    accumulate: bool,
) -> Result<(), PlanewaveError> {
    T::real_gemm_into(
        engine,
        alpha,
        [lhs.rows, lhs.cols],
        [1, lhs.ld as isize],
        lhs.offset as isize,
        lhs.data,
        [rhs.rows, rhs.cols],
        [1, rhs.ld as isize],
        rhs.offset as isize,
        rhs.data,
        [out.rows, out.cols],
        [1, out.ld as isize],
        out.offset as isize,
        out.data,
        usize::from(!transpose),
        0,
        accumulate,
    )?;
    Ok(())
}

impl<T: WaveScalar> NonlocalElem for T {
    type Real = T;
    const ROWS: usize = 2;
    const REALS: usize = 1;

    #[inline]
    fn zero() -> Self {
        <T as WaveScalar>::zero()
    }
    #[inline]
    fn plus(self, other: Self) -> Self {
        self.add(other)
    }
    #[inline]
    fn to_complex(self) -> Complex<T> {
        Complex::new(self, <T as WaveScalar>::zero())
    }
    fn from_matrix(value: Complex<T>) -> Option<Self> {
        (value.im == <T as WaveScalar>::zero()).then_some(value.re)
    }
    fn push_projector(value: Complex64, is_g0: bool, data: &mut Vec<Self>) {
        data.push(T::from_f64(value.re));
        // A real orbital has a real coefficient at G = 0. A zero here also
        // keeps an imaginary part of psi(0) out of every projection.
        data.push(T::from_f64(if is_g0 { 0.0 } else { value.im }));
    }
    #[inline]
    fn projector(column: &[Self], row: usize) -> Complex<T> {
        Complex::new(column[2 * row], column[2 * row + 1])
    }
    #[inline]
    fn store(self, out: &mut [f64]) {
        out[0] = self.to_f64();
    }
    #[inline]
    fn load(values: &[f64]) -> Self {
        T::from_f64(values[0])
    }

    fn gemm(
        engine: &mut CpuEngine,
        lhs: Mat<'_, Self>,
        rhs: Mat<'_, Self>,
        mut out: MatMut<'_, Self>,
        accumulate: bool,
    ) -> Result<(), PlanewaveError> {
        real_gemm(engine, T::one(), lhs, rhs, &mut out, false, accumulate)
    }

    fn project(
        engine: &mut CpuEngine,
        lhs: Mat<'_, Self>,
        rhs: Mat<'_, Self>,
        mut out: MatMut<'_, Self>,
        g0: Option<usize>,
    ) -> Result<(), PlanewaveError> {
        real_gemm(engine, T::from_f64(2.0), lhs, rhs, &mut out, true, false)?;
        // Hand-written rank-1 correction (one row of each factor): G = 0 has no
        // partner and was counted twice.
        if let Some(row) = g0 {
            for band in 0..out.cols {
                let right = rhs.data[rhs.offset + 2 * row + rhs.ld * band];
                for col in 0..out.rows {
                    let left = lhs.data[lhs.offset + 2 * row + lhs.ld * col];
                    let index = out.offset + col + out.ld * band;
                    out.data[index] = out.data[index].sub(left.mul(right));
                }
            }
        }
        Ok(())
    }
}

/// Projector values of one atom range, for all slots.
struct Chunk<E> {
    atom_basis: Vec<usize>,
    n_g: Vec<usize>,
    /// Matrix rows of a column (`g_max * E::ROWS`).
    ld: usize,
    n_projectors: usize,
    data: Vec<E>,
}

impl<E: NonlocalElem> Chunk<E> {
    fn valid_rows(&self, slot: usize) -> Result<usize, PlanewaveError> {
        self.n_g
            .get(slot)
            .copied()
            .ok_or(PlanewaveError::InvalidSlot {
                slot,
                slots: self.n_g.len(),
            })
    }

    fn slot_slice(&self, slot: usize) -> Result<&[E], PlanewaveError> {
        let n_slots = self.n_g.len();
        if slot >= n_slots {
            return Err(PlanewaveError::InvalidSlot {
                slot,
                slots: n_slots,
            });
        }
        let stride = self
            .ld
            .checked_mul(self.n_projectors)
            .ok_or(PlanewaveError::BoxOverflow)?;
        let start = slot
            .checked_mul(stride)
            .ok_or(PlanewaveError::BoxOverflow)?;
        Ok(&self.data[start..start + stride])
    }
}

/// Maximum number of band-parallel tasks dispatched inside [`Nonlocal::apply`].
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
/// instead of splitting the bands. `elem_bytes` is the size of one G
/// coefficient.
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
fn atom_layout<E: NonlocalElem>(
    chunk: &Chunk<E>,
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

struct Worker<E> {
    engine: CpuEngine,
    p_buf: Vec<E>,
    x_buf: Vec<E>,
    part: Vec<E>,
    err: Option<PlanewaveError>,
}

impl<E> Worker<E> {
    fn new() -> Self {
        Self {
            engine: CpuEngine::serial(),
            p_buf: Vec::new(),
            x_buf: Vec::new(),
            part: Vec::new(),
            err: None,
        }
    }
}

fn grow<E: NonlocalElem>(buffer: &mut Vec<E>, len: usize) {
    if buffer.len() < len {
        buffer.resize(len, E::zero());
    }
}

/// Shape of one slot's blocks, in matrix rows.
#[derive(Clone, Copy)]
struct SlotShape {
    table_slot: usize,
    n_g: usize,
    /// Rows between two spinor components of a wavefunction column.
    spin_stride: usize,
    /// Rows between two bands.
    band_stride: usize,
    spinor: usize,
    /// Local G row of `G = 0` (half sphere, on the rank that owns it).
    g0: Option<usize>,
}

/// A contiguous range of local G rows.
#[derive(Clone, Copy)]
struct GRange {
    start: usize,
    count: usize,
}

/// One output of the back projection: `out += B (blocks P)`.
struct Target<'a, E> {
    blocks: &'a [Vec<E>],
    out: &'a mut [E],
}

/// Output chunks of one band-parallel task.
struct BandTask<'a, E> {
    worker: &'a mut Worker<E>,
    h: &'a mut [E],
    s: Option<&'a mut [E]>,
}

/// Run `body` over `slots`, one task per slot, on the team of `engine`.
fn fork<S: Send>(
    engine: &mut CpuEngine,
    shares: &[usize],
    slots: &mut [S],
    body: impl Fn(usize, &mut S) + Sync,
) -> Result<(), PlanewaveError> {
    if let [slot] = slots {
        body(0, slot);
        return Ok(());
    }
    let shares = &shares[..slots.len()];
    engine
        .with_exec(|exec| {
            exec.token()
                .fork_sized_slots(shares, slots, |task, slot, _child| body(task, slot))
                .map_err(PlanewaveError::ThreadPool)
        })
        .map_err(PlanewaveError::Tensor)??;
    Ok(())
}

fn first_error<E>(workers: &mut [Worker<E>]) -> Result<(), PlanewaveError> {
    for worker in workers {
        if let Some(error) = worker.err.take() {
            return Err(error);
        }
    }
    Ok(())
}

fn split_range(task: usize, tasks: usize, total: usize) -> GRange {
    let start = task * total / tasks;
    GRange {
        start,
        count: (task + 1) * total / tasks - start,
    }
}

struct StageClock<'a> {
    timer: Option<&'a StageTimer>,
    ns: [u64; NONLOCAL_STAGES],
}

impl<'a> StageClock<'a> {
    fn new(timer: Option<&'a StageTimer>) -> Self {
        Self {
            timer,
            ns: [0; NONLOCAL_STAGES],
        }
    }

    fn run<R>(
        &mut self,
        stage: usize,
        body: impl FnOnce() -> Result<R, PlanewaveError>,
    ) -> Result<R, PlanewaveError> {
        let start = self.timer.map(|_| Instant::now());
        let result = body()?;
        if let Some(start) = start {
            self.ns[stage] += start.elapsed().as_nanos() as u64;
        }
        Ok(result)
    }

    fn finish(self, task: usize) {
        if let Some(timer) = self.timer {
            timer.add_nonlocal_stages(task, &self.ns);
        }
    }

    /// Charge serial sections to every worker.
    fn finish_all(self) {
        if let Some(timer) = self.timer {
            for (stage, &ns) in self.ns.iter().enumerate() {
                timer.add_nonlocal_stage_all(stage, ns);
            }
        }
    }
}

fn atom_block<E>(blocks: &[Vec<E>], atom: usize) -> Result<&[E], PlanewaveError> {
    blocks
        .get(atom)
        .map(Vec::as_slice)
        .ok_or(PlanewaveError::ShapeMismatch {
            what: "D block count",
            expected: atom + 1,
            actual: blocks.len(),
        })
}

/// `P_a = B_a^H psi` over `range`, one GEMM per spinor component.
#[allow(clippy::too_many_arguments)]
fn project_atom<E: NonlocalElem>(
    engine: &mut CpuEngine,
    chunk: &Chunk<E>,
    chunk_slice: &[E],
    col_offset: usize,
    n_basis: usize,
    shape: SlotShape,
    range: GRange,
    psi: &[E],
    count: usize,
    p: &mut [E],
    p_offset: usize,
    p_ld: usize,
) -> Result<(), PlanewaveError> {
    let g0 = shape
        .g0
        .filter(|row| (range.start..range.start + range.count).contains(row))
        .map(|row| row - range.start);
    for spin in 0..shape.spinor {
        E::project(
            engine,
            Mat {
                data: chunk_slice,
                offset: col_offset * chunk.ld + range.start * E::ROWS,
                rows: range.count * E::ROWS,
                cols: n_basis,
                ld: chunk.ld,
            },
            Mat {
                data: psi,
                offset: shape.spin_stride * spin + range.start * E::ROWS,
                rows: range.count * E::ROWS,
                cols: count,
                ld: shape.band_stride,
            },
            MatMut {
                data: &mut *p,
                offset: p_offset + n_basis * spin,
                rows: n_basis,
                cols: count,
                ld: p_ld,
            },
            g0,
        )?;
    }
    Ok(())
}

/// `X_a = M_a P_a` for one atom block `M_a` (`D` or `q`).
#[allow(clippy::too_many_arguments)]
fn apply_block<E: NonlocalElem>(
    engine: &mut CpuEngine,
    block: &[E],
    rows: usize,
    count: usize,
    p: &[E],
    (p_offset, p_ld): (usize, usize),
    x: &mut [E],
    (x_offset, x_ld): (usize, usize),
) -> Result<(), PlanewaveError> {
    E::gemm(
        engine,
        Mat {
            data: block,
            offset: 0,
            rows,
            cols: rows,
            ld: rows,
        },
        Mat {
            data: p,
            offset: p_offset,
            rows,
            cols: count,
            ld: p_ld,
        },
        MatMut {
            data: x,
            offset: x_offset,
            rows,
            cols: count,
            ld: x_ld,
        },
        false,
    )
}

/// `out += B[:, columns] X` (one spinor component) over `range`.
#[allow(clippy::too_many_arguments)]
fn back_project<E: NonlocalElem>(
    engine: &mut CpuEngine,
    chunk: &Chunk<E>,
    chunk_slice: &[E],
    (col_offset, n_cols): (usize, usize),
    range: GRange,
    count: usize,
    x: &[E],
    (x_offset, x_ld): (usize, usize),
    out: &mut [E],
    (out_offset, out_ld): (usize, usize),
) -> Result<(), PlanewaveError> {
    E::gemm(
        engine,
        Mat {
            data: chunk_slice,
            offset: col_offset * chunk.ld + range.start * E::ROWS,
            rows: range.count * E::ROWS,
            cols: n_cols,
            ld: chunk.ld,
        },
        Mat {
            data: x,
            offset: x_offset,
            rows: n_cols,
            cols: count,
            ld: x_ld,
        },
        MatMut {
            data: out,
            offset: out_offset,
            rows: range.count * E::ROWS,
            cols: count,
            ld: out_ld,
        },
        true,
    )
}

/// `out += B (M P)` for the atoms of one chunk, with `P` at `p_at(atom column,
/// rows, atom buffer offset)`. `x_buf` is the worker's scratch.
#[allow(clippy::too_many_arguments)]
fn back_chunk<E: NonlocalElem>(
    engine: &mut CpuEngine,
    clock: &mut StageClock<'_>,
    chunk: &Chunk<E>,
    chunk_slice: &[E],
    shape: SlotShape,
    count: usize,
    blocks: &[Vec<E>],
    first_atom: usize,
    p_buf: &[E],
    p_at: impl Fn(usize, usize, usize) -> (usize, usize),
    x_buf: &mut Vec<E>,
    out: &mut [E],
) -> Result<(), PlanewaveError> {
    let spinor = shape.spinor;
    let per_chunk = nonlocal_back_per_chunk(spinor);
    let range = GRange {
        start: 0,
        count: shape.n_g,
    };
    let mut col_offset = 0usize;
    for (index, &n_basis) in chunk.atom_basis.iter().enumerate() {
        if n_basis > 0 {
            let rows = n_basis * spinor;
            let (ld, row0) = atom_layout(chunk, spinor, col_offset, rows);
            grow(
                x_buf,
                ld.checked_mul(count).ok_or(PlanewaveError::BoxOverflow)?,
            );
            let block = atom_block(blocks, first_atom + index)?;
            clock.run(STAGE_NONLOCAL_D, || {
                let p_place = p_at(col_offset, rows, col_offset * spinor * count);
                apply_block(
                    engine,
                    block,
                    rows,
                    count,
                    p_buf,
                    p_place,
                    x_buf,
                    (row0, ld),
                )
            })?;
            if !per_chunk {
                clock.run(STAGE_NONLOCAL_BACK_PROJECTION, || {
                    for spin in 0..spinor {
                        back_project(
                            engine,
                            chunk,
                            chunk_slice,
                            (col_offset, n_basis),
                            range,
                            count,
                            x_buf,
                            (n_basis * spin, rows),
                            out,
                            (shape.spin_stride * spin, shape.band_stride),
                        )?;
                    }
                    Ok(())
                })?;
            }
        }
        col_offset += n_basis;
    }
    if per_chunk && chunk.n_projectors > 0 {
        clock.run(STAGE_NONLOCAL_BACK_PROJECTION, || {
            back_project(
                engine,
                chunk,
                chunk_slice,
                (0, chunk.n_projectors),
                range,
                count,
                x_buf,
                (0, chunk.n_projectors),
                out,
                (0, shape.band_stride),
            )
        })?;
    }
    Ok(())
}

/// All three phases for a range of bands when one rank owns all G rows.
#[allow(clippy::too_many_arguments)]
fn band_range_all<E: NonlocalElem>(
    worker: &mut Worker<E>,
    chunks: &[Chunk<E>],
    shape: SlotShape,
    psi: &[E],
    count: usize,
    targets: [Option<Target<'_, E>>; 2],
    task: usize,
    timer: Option<&StageTimer>,
) -> Result<(), PlanewaveError> {
    let Worker {
        engine,
        p_buf,
        x_buf,
        ..
    } = worker;
    let mut targets = targets;
    let mut clock = StageClock::new(timer);
    let spinor = shape.spinor;
    let range = GRange {
        start: 0,
        count: shape.n_g,
    };
    let mut first_atom = 0usize;
    for chunk in chunks {
        let chunk_slice = chunk.slot_slice(shape.table_slot)?;
        grow(
            p_buf,
            chunk
                .n_projectors
                .checked_mul(spinor)
                .and_then(|rows| rows.checked_mul(count))
                .ok_or(PlanewaveError::BoxOverflow)?,
        );
        // `P` of the chunk is kept for both targets: the chunk matrix for one
        // spinor component, else one block per atom.
        let p_at = |col: usize, rows: usize, atom_offset: usize| {
            if nonlocal_back_per_chunk(spinor) {
                (col, chunk.n_projectors)
            } else {
                (atom_offset, rows)
            }
        };
        let mut col_offset = 0usize;
        for &n_basis in &chunk.atom_basis {
            if n_basis > 0 {
                let (p_offset, p_ld) =
                    p_at(col_offset, n_basis * spinor, col_offset * spinor * count);
                clock.run(STAGE_NONLOCAL_PROJECTION, || {
                    project_atom(
                        engine,
                        chunk,
                        chunk_slice,
                        col_offset,
                        n_basis,
                        shape,
                        range,
                        psi,
                        count,
                        p_buf,
                        p_offset,
                        p_ld,
                    )
                })?;
            }
            col_offset += n_basis;
        }
        for target in targets.iter_mut().flatten() {
            back_chunk(
                engine,
                &mut clock,
                chunk,
                chunk_slice,
                shape,
                count,
                target.blocks,
                first_atom,
                p_buf,
                p_at,
                x_buf,
                target.out,
            )?;
        }
        first_atom += chunk.atom_basis.len();
    }
    clock.finish(task);
    Ok(())
}

/// `P` over `range` for `count` bands in `[atom][band][spinor][basis]` order.
#[allow(clippy::too_many_arguments)]
fn project_range<E: NonlocalElem>(
    worker: &mut Worker<E>,
    chunks: &[Chunk<E>],
    total_projectors: usize,
    shape: SlotShape,
    range: GRange,
    psi: &[E],
    count: usize,
    task: usize,
    timer: Option<&StageTimer>,
) -> Result<(), PlanewaveError> {
    let p_len = total_projectors
        .checked_mul(shape.spinor)
        .and_then(|value| value.checked_mul(count))
        .ok_or(PlanewaveError::BoxOverflow)?;
    grow(&mut worker.p_buf, p_len);
    let p_buf = &mut worker.p_buf[..p_len];
    p_buf.fill(E::zero());
    if range.count == 0 {
        return Ok(());
    }
    let mut clock = StageClock::new(timer);
    let mut atom_off = 0usize;
    for chunk in chunks {
        let chunk_slice = chunk.slot_slice(shape.table_slot)?;
        let mut col_offset = 0usize;
        for &n_basis in &chunk.atom_basis {
            let rows = n_basis * shape.spinor;
            if n_basis > 0 {
                clock.run(STAGE_NONLOCAL_PROJECTION, || {
                    project_atom(
                        &mut worker.engine,
                        chunk,
                        chunk_slice,
                        col_offset,
                        n_basis,
                        shape,
                        range,
                        psi,
                        count,
                        p_buf,
                        atom_off,
                        rows,
                    )
                })?;
            }
            atom_off += rows * count;
            col_offset += n_basis;
        }
    }
    debug_assert_eq!(atom_off, p_len);
    clock.finish(task);
    Ok(())
}

/// `out += B (M P)` for a range of bands from the reduced `P` in the worker.
fn back_band_range<E: NonlocalElem>(
    worker: &mut Worker<E>,
    chunks: &[Chunk<E>],
    shape: SlotShape,
    count: usize,
    targets: [Option<Target<'_, E>>; 2],
    task: usize,
    timer: Option<&StageTimer>,
) -> Result<(), PlanewaveError> {
    let Worker {
        engine,
        p_buf,
        x_buf,
        ..
    } = worker;
    let mut clock = StageClock::new(timer);
    for target in targets.into_iter().flatten() {
        let mut first_atom = 0usize;
        let mut chunk_off = 0usize;
        for chunk in chunks {
            back_chunk(
                engine,
                &mut clock,
                chunk,
                chunk.slot_slice(shape.table_slot)?,
                shape,
                count,
                target.blocks,
                first_atom,
                &p_buf[chunk_off..],
                |_, rows, atom_offset| (atom_offset, rows),
                x_buf,
                target.out,
            )?;
            first_atom += chunk.atom_basis.len();
            chunk_off += chunk.n_projectors * shape.spinor * count;
        }
    }
    clock.finish(task);
    Ok(())
}

/// `X = M P` for all atoms; `X` takes the layout that the back projection reads.
fn apply_blocks<E: NonlocalElem>(
    engine: &mut CpuEngine,
    chunks: &[Chunk<E>],
    blocks: &[Vec<E>],
    spinor: usize,
    count: usize,
    p_buf: &[E],
    x_buf: &mut [E],
) -> Result<(), PlanewaveError> {
    let mut chunk_off = 0usize;
    let mut atom = 0usize;
    for chunk in chunks {
        let mut col_offset = 0usize;
        for &n_basis in &chunk.atom_basis {
            let rows = n_basis * spinor;
            if rows > 0 && count > 0 {
                let p_place = (chunk_off + col_offset * spinor * count, rows);
                let x_place = if nonlocal_back_per_chunk(spinor) {
                    (chunk_off + col_offset, chunk.n_projectors)
                } else {
                    p_place
                };
                let block = atom_block(blocks, atom)?;
                apply_block(engine, block, rows, count, p_buf, p_place, x_buf, x_place)?;
            }
            col_offset += n_basis;
            atom += 1;
        }
        chunk_off += chunk.n_projectors * spinor * count;
    }
    debug_assert_eq!(chunk_off, p_buf.len());
    Ok(())
}

/// `part = B X` over one worker's G rows, in the worker's staging buffer.
#[allow(clippy::too_many_arguments)]
fn back_g_range<E: NonlocalElem>(
    worker: &mut Worker<E>,
    chunks: &[Chunk<E>],
    shape: SlotShape,
    range: GRange,
    x_buf: &[E],
    count: usize,
    task: usize,
    timer: Option<&StageTimer>,
) -> Result<(), PlanewaveError> {
    let spinor = shape.spinor;
    let rows = range.count * E::ROWS;
    let part_len = rows * spinor * count;
    grow(&mut worker.part, part_len);
    let part = &mut worker.part[..part_len];
    part.fill(E::zero());
    if rows == 0 {
        return Ok(());
    }
    let engine = &mut worker.engine;
    let mut clock = StageClock::new(timer);
    let mut chunk_off = 0usize;
    for chunk in chunks {
        let chunk_slice = chunk.slot_slice(shape.table_slot)?;
        if chunk.n_projectors > 0 {
            clock.run(STAGE_NONLOCAL_BACK_PROJECTION, || {
                if nonlocal_back_per_chunk(spinor) {
                    return back_project(
                        engine,
                        chunk,
                        chunk_slice,
                        (0, chunk.n_projectors),
                        range,
                        count,
                        x_buf,
                        (chunk_off, chunk.n_projectors),
                        part,
                        (0, rows),
                    );
                }
                let mut col_offset = 0usize;
                for &n_basis in &chunk.atom_basis {
                    if n_basis > 0 {
                        let atom_off = chunk_off + col_offset * spinor * count;
                        for spin in 0..spinor {
                            back_project(
                                engine,
                                chunk,
                                chunk_slice,
                                (col_offset, n_basis),
                                range,
                                count,
                                x_buf,
                                (atom_off + n_basis * spin, n_basis * spinor),
                                part,
                                (rows * spin, rows * spinor),
                            )?;
                        }
                    }
                    col_offset += n_basis;
                }
                Ok(())
            })?;
        }
        chunk_off += chunk.n_projectors * spinor * count;
    }
    clock.finish(task);
    Ok(())
}

/// Nonlocal operator data in one element type.
pub(crate) struct Nonlocal<E: NonlocalElem> {
    spinor: usize,
    chunks: Vec<Chunk<E>>,
    atom_basis: Vec<usize>,
    table_slots: BTreeMap<KsId, usize>,
    g0_rows: Vec<Option<usize>>,
    total_projectors: usize,
    /// One block per atom, or per spin and atom (`spin * n_atoms + atom`).
    d_blocks: Vec<Vec<E>>,
    q_blocks: Option<Vec<Vec<E>>>,
    workers: Vec<Worker<E>>,
    shares: Vec<usize>,
    p_full_buf: Vec<E>,
    x_full_buf: Vec<E>,
    reduce_buf: Vec<f64>,
    g_row_split: bool,
}

/// Convert atom blocks, checking count, size, finiteness and element type.
/// `spins` is the number of spin components the blocks may be given for.
fn check_blocks<E: NonlocalElem>(
    blocks: &[Vec<Complex<E::Real>>],
    atom_basis: &[usize],
    spinor: usize,
    spins: usize,
    what: &'static str,
) -> Result<(), PlanewaveError> {
    let n_atoms = atom_basis.len();
    if blocks.len() != n_atoms && blocks.len() != n_atoms * spins {
        return Err(PlanewaveError::ShapeMismatch {
            what: "D block count",
            expected: n_atoms,
            actual: blocks.len(),
        });
    }
    for (index, block) in blocks.iter().enumerate() {
        let rows = atom_basis[index % n_atoms.max(1)]
            .checked_mul(spinor)
            .ok_or(PlanewaveError::BoxOverflow)?;
        let expected = rows.checked_mul(rows).ok_or(PlanewaveError::BoxOverflow)?;
        if block.len() != expected {
            return Err(PlanewaveError::ShapeMismatch {
                what: "D block length",
                expected,
                actual: block.len(),
            });
        }
        for value in block {
            if !value.re.is_finite() || !value.im.is_finite() {
                return Err(PlanewaveError::NonFinite { what });
            }
            if E::from_matrix(*value).is_none() {
                return Err(PlanewaveError::InvalidData {
                    what: "atom blocks of real wavefunctions at Gamma must be real",
                });
            }
        }
    }
    Ok(())
}

fn convert_blocks<E: NonlocalElem>(blocks: &[Vec<Complex<E::Real>>]) -> Vec<Vec<E>> {
    blocks
        .iter()
        .map(|block| {
            block
                .iter()
                .map(|&value| E::from_matrix(value).unwrap_or_else(E::zero))
                .collect()
        })
        .collect()
}

impl<E: NonlocalElem> Nonlocal<E> {
    /// Copy the projector table. `g0_rows[slot]` is the local row of `G = 0` of
    /// each table slot on the half sphere, `None` otherwise. `spins` is 2 when
    /// the slots select one of two potential components.
    pub(crate) fn new(
        projectors: &ProjectorTable,
        g0_rows: Vec<Option<usize>>,
        spinor: usize,
        spins: usize,
        d_blocks: &[Vec<Complex<E::Real>>],
        threads: usize,
    ) -> Result<Self, PlanewaveError> {
        let mut table_slots = BTreeMap::new();
        for (index, id) in projectors.slots().iter().enumerate() {
            if table_slots.insert(*id, index).is_some() {
                return Err(PlanewaveError::InvalidData {
                    what: "duplicate KsId in projector table",
                });
            }
        }
        let mut atom_basis = Vec::new();
        let mut chunks = Vec::new();
        let mut source = projectors.chunks();
        while let Some(chunk) = source.next_chunk()? {
            if chunk.atom_start() != atom_basis.len() {
                return Err(PlanewaveError::InvalidData {
                    what: "projector chunks must cover contiguous atom ranges",
                });
            }
            let g_max = chunk.g_max();
            let values = chunk.data_slice();
            let mut data = Vec::with_capacity(values.len() * E::ROWS);
            let slot_len = g_max * chunk.n_projectors();
            for (index, &value) in values.iter().enumerate() {
                let is_g0 = g0_rows[index / slot_len] == Some(index % slot_len % g_max);
                E::push_projector(value, is_g0, &mut data);
            }
            chunks.push(Chunk {
                atom_basis: chunk.atom_basis().to_vec(),
                n_g: chunk.n_g().to_vec(),
                ld: g_max * E::ROWS,
                n_projectors: chunk.n_projectors(),
                data,
            });
            atom_basis.extend_from_slice(chunk.atom_basis());
        }
        check_blocks::<E>(d_blocks, &atom_basis, spinor, spins, "D")?;
        let threads = threads.clamp(1, MAX_NONLOCAL_TASKS);
        Ok(Self {
            spinor,
            chunks,
            total_projectors: atom_basis.iter().sum(),
            atom_basis,
            table_slots,
            g0_rows,
            d_blocks: convert_blocks(d_blocks),
            q_blocks: None,
            workers: (0..threads).map(|_| Worker::new()).collect(),
            shares: vec![1; threads],
            p_full_buf: Vec::new(),
            x_full_buf: Vec::new(),
            reduce_buf: Vec::new(),
            g_row_split: false,
        })
    }

    pub(crate) fn has_overlap(&self) -> bool {
        self.q_blocks.is_some()
    }

    #[cfg(debug_assertions)]
    pub(crate) fn g_row_split_taken(&self) -> bool {
        self.g_row_split
    }

    /// Copy new `D` blocks into the existing buffers.
    pub(crate) fn update_d_blocks(
        &mut self,
        blocks: &[Vec<Complex<E::Real>>],
    ) -> Result<(), PlanewaveError> {
        if blocks.len() != self.d_blocks.len() {
            return Err(PlanewaveError::ShapeMismatch {
                what: "D block count",
                expected: self.d_blocks.len(),
                actual: blocks.len(),
            });
        }
        let spins = blocks.len() / self.atom_basis.len().max(1);
        check_blocks::<E>(blocks, &self.atom_basis, self.spinor, spins, "D")?;
        for (target, source) in self.d_blocks.iter_mut().zip(blocks) {
            for (dst, &value) in target.iter_mut().zip(source) {
                *dst = E::from_matrix(value).unwrap_or_else(E::zero);
            }
        }
        Ok(())
    }

    pub(crate) fn set_overlap(
        &mut self,
        blocks: Option<&[Vec<Complex<E::Real>>]>,
    ) -> Result<(), PlanewaveError> {
        if let Some(blocks) = blocks {
            check_blocks::<E>(blocks, &self.atom_basis, self.spinor, 1, "q")?;
        }
        self.q_blocks = blocks.map(convert_blocks);
        Ok(())
    }

    /// The `D` blocks that a slot of this spin uses.
    fn d_of_spin(blocks: &[Vec<E>], n_atoms: usize, spin: usize) -> &[Vec<E>] {
        if blocks.len() == n_atoms {
            blocks
        } else {
            &blocks[n_atoms * spin..n_atoms * (spin + 1)]
        }
    }

    /// Add the nonlocal part to `h` and, if given, `sum B q B^H psi` to `s`.
    ///
    /// The slices hold the data of blocks shaped like `psi`; `g_max` and
    /// `band_cap` are the G and band extents of that shape.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply(
        &mut self,
        engine: &mut CpuEngine,
        grid: &ProcessGrid,
        block: &WaveBlock<E::Real>,
        psi: &[E],
        h: &mut [E],
        mut s: Option<&mut [E]>,
        timer: Option<&StageTimer>,
    ) -> Result<(), PlanewaveError> {
        self.g_row_split = false;
        let g_max = block.data().shape()[0];
        let band_cap = block.data().shape()[2];
        let spinor = self.spinor;
        for (slot, id) in block.slots().iter().enumerate() {
            let table_slot = *self
                .table_slots
                .get(id)
                .ok_or(PlanewaveError::MissingKsId { id: *id })?;
            let n_g = block.n_g()[slot];
            let n_bands = block.band_local(slot);
            if n_bands == 0 {
                continue;
            }
            for chunk in &self.chunks {
                let valid = chunk.valid_rows(table_slot)?;
                if valid != n_g {
                    return Err(PlanewaveError::ShapeMismatch {
                        what: "projector valid G rows",
                        expected: n_g,
                        actual: valid,
                    });
                }
            }
            let shape = SlotShape {
                table_slot,
                n_g,
                spin_stride: g_max * E::ROWS,
                band_stride: g_max * E::ROWS * spinor,
                spinor,
                g0: self.g0_rows[table_slot],
            };
            let start = shape.band_stride * band_cap * slot;
            let slot_range = start..start + shape.band_stride * n_bands;
            let psi_slot = &psi[slot_range.clone()];
            let h_slot = &mut h[slot_range.clone()];
            let s_slot = s.as_deref_mut().map(|data| &mut data[slot_range]);

            let max_tasks = self.workers.len();
            let tasks = n_bands.min(max_tasks);
            let split_g = tasks > 1
                && nonlocal_split_g_rows(
                    max_tasks,
                    n_bands,
                    n_g,
                    self.total_projectors,
                    spinor,
                    E::ROWS * std::mem::size_of::<E>(),
                );
            if split_g {
                self.g_row_split = true;
                self.slot_g_split(
                    engine, grid, shape, id.spin, psi_slot, h_slot, s_slot, n_bands, timer,
                )?;
            } else {
                self.slot_band_split(
                    engine, grid, shape, id.spin, psi_slot, h_slot, s_slot, n_bands, tasks, timer,
                )?;
            }
        }
        Ok(())
    }

    /// Workers split the local G rows; all bands in each GEMM.
    #[allow(clippy::too_many_arguments)]
    fn slot_g_split(
        &mut self,
        engine: &mut CpuEngine,
        grid: &ProcessGrid,
        shape: SlotShape,
        spin: usize,
        psi: &[E],
        h: &mut [E],
        s: Option<&mut [E]>,
        n_bands: usize,
        timer: Option<&StageTimer>,
    ) -> Result<(), PlanewaveError> {
        let Self {
            chunks,
            atom_basis,
            total_projectors,
            d_blocks,
            q_blocks,
            workers,
            shares,
            p_full_buf,
            x_full_buf,
            reduce_buf,
            ..
        } = self;
        let chunks: &[Chunk<E>] = chunks;
        let total_projectors = *total_projectors;
        let spinor = shape.spinor;
        let tasks = workers.len().min(shape.n_g);
        let workers = &mut workers[..tasks];
        let p_len = total_projectors
            .checked_mul(spinor)
            .and_then(|value| value.checked_mul(n_bands))
            .ok_or(PlanewaveError::BoxOverflow)?;
        grow(p_full_buf, p_len);
        grow(x_full_buf, p_len);
        let p_full = &mut p_full_buf[..p_len];
        let x_full = &mut x_full_buf[..p_len];

        // Phase 1: partial P = B^H psi over each worker's G-row range.
        fork(engine, shares, workers, |task, worker| {
            let range = split_range(task, tasks, shape.n_g);
            worker.err = project_range(
                worker,
                chunks,
                total_projectors,
                shape,
                range,
                psi,
                n_bands,
                task,
                timer,
            )
            .err();
        })?;
        first_error(workers)?;
        // Sum the worker partials in fixed worker order into the canonical
        // [atom][band][spinor][basis] layout.
        let mut clock = StageClock::new(timer);
        clock.run(STAGE_NONLOCAL_PROJECTION, || {
            p_full.copy_from_slice(&workers[0].p_buf[..p_len]);
            for worker in workers[1..].iter() {
                for (dst, src) in p_full.iter_mut().zip(&worker.p_buf[..p_len]) {
                    *dst = dst.plus(*src);
                }
            }
            Ok(())
        })?;
        clock.finish_all();

        // Phase 2: sum P over the G-sharing ranks of the process column.
        if grid.pg() > 1 {
            let reduce_len = p_len
                .checked_mul(E::REALS)
                .ok_or(PlanewaveError::BoxOverflow)?;
            if reduce_buf.len() < reduce_len {
                reduce_buf.resize(reduce_len, 0.0);
            }
            let reduce = &mut reduce_buf[..reduce_len];
            for (value, out) in p_full.iter().zip(reduce.chunks_exact_mut(E::REALS)) {
                value.store(out);
            }
            grid.column().all_reduce_sum_f64(reduce)?;
            for (value, values) in p_full.iter_mut().zip(reduce.chunks_exact(E::REALS)) {
                *value = E::load(values);
            }
        }

        // Phase 3, for H (D) and then S (q): X = M P, then B X over each G-row
        // range.
        let d_blocks = Self::d_of_spin(d_blocks, atom_basis.len(), spin);
        for target in targets(d_blocks, h, q_blocks, s).into_iter().flatten() {
            let mut clock = StageClock::new(timer);
            clock.run(STAGE_NONLOCAL_D, || {
                apply_blocks(
                    &mut workers[0].engine,
                    chunks,
                    target.blocks,
                    spinor,
                    n_bands,
                    p_full,
                    x_full,
                )
            })?;
            let x_ref: &[E] = x_full;
            fork(engine, shares, workers, |task, worker| {
                let range = split_range(task, tasks, shape.n_g);
                worker.err =
                    back_g_range(worker, chunks, shape, range, x_ref, n_bands, task, timer).err();
            })?;
            first_error(workers)?;
            clock.run(STAGE_NONLOCAL_BACK_PROJECTION, || {
                for (task, worker) in workers.iter().enumerate() {
                    let range = split_range(task, tasks, shape.n_g);
                    let rows = range.count * E::ROWS;
                    if rows == 0 {
                        continue;
                    }
                    let part = &worker.part[..rows * spinor * n_bands];
                    for (column, values) in part.chunks_exact(rows).enumerate() {
                        let (band, spin_axis) = (column / spinor, column % spinor);
                        let first = range.start * E::ROWS
                            + shape.spin_stride * spin_axis
                            + shape.band_stride * band;
                        for (dst, src) in target.out[first..first + rows].iter_mut().zip(values) {
                            *dst = dst.plus(*src);
                        }
                    }
                }
                Ok(())
            })?;
            clock.finish_all();
        }
        Ok(())
    }

    /// Workers split the bands.
    #[allow(clippy::too_many_arguments)]
    fn slot_band_split(
        &mut self,
        engine: &mut CpuEngine,
        grid: &ProcessGrid,
        shape: SlotShape,
        spin: usize,
        psi: &[E],
        h: &mut [E],
        s: Option<&mut [E]>,
        n_bands: usize,
        tasks: usize,
        timer: Option<&StageTimer>,
    ) -> Result<(), PlanewaveError> {
        let Self {
            chunks,
            atom_basis,
            total_projectors,
            d_blocks,
            q_blocks,
            workers,
            shares,
            reduce_buf,
            ..
        } = self;
        let chunks: &[Chunk<E>] = chunks;
        let total_projectors = *total_projectors;
        let spinor = shape.spinor;
        let band_stride = shape.band_stride;
        let workers = &mut workers[..tasks];
        let d_blocks = Self::d_of_spin(d_blocks, atom_basis.len(), spin);
        let q_blocks: &Option<Vec<Vec<E>>> = q_blocks;
        let all_g = GRange {
            start: 0,
            count: shape.n_g,
        };
        let distributed = grid.pg() > 1;
        if distributed {
            // Phase 1: P = B^H psi, local G rows per atom.
            fork(engine, shares, workers, |task, worker| {
                let bands = split_range(task, tasks, n_bands);
                let psi = &psi[bands.start * band_stride..][..bands.count * band_stride];
                worker.err = project_range(
                    worker,
                    chunks,
                    total_projectors,
                    shape,
                    all_g,
                    psi,
                    bands.count,
                    task,
                    timer,
                )
                .err();
            })?;
            first_error(workers)?;

            // Phase 2: sum P over the G-sharing ranks of the process column in
            // canonical [atom][band][spinor][basis] order.
            let reduce_len = total_projectors
                .checked_mul(spinor)
                .and_then(|v| v.checked_mul(n_bands))
                .and_then(|v| v.checked_mul(E::REALS))
                .ok_or(PlanewaveError::BoxOverflow)?;
            if reduce_buf.len() < reduce_len {
                reduce_buf.resize(reduce_len, 0.0);
            }
            let reduce = &mut reduce_buf[..reduce_len];
            for (task, worker) in workers.iter_mut().enumerate() {
                let bands = split_range(task, tasks, n_bands);
                for_each_p(atom_basis, spinor, n_bands, bands, |local, global| {
                    worker.p_buf[local].store(&mut reduce[global * E::REALS..][..E::REALS]);
                });
            }
            grid.column().all_reduce_sum_f64(reduce)?;
            for (task, worker) in workers.iter_mut().enumerate() {
                let bands = split_range(task, tasks, n_bands);
                for_each_p(atom_basis, spinor, n_bands, bands, |local, global| {
                    worker.p_buf[local] = E::load(&reduce[global * E::REALS..][..E::REALS]);
                });
            }
        }
        if shape.n_g == 0 {
            return Ok(());
        }

        // X = M P and B X for H (D) and S (q), with P formed here if all G rows
        // are local.
        let mut task_slots: [Option<BandTask<'_, E>>; MAX_NONLOCAL_TASKS] =
            std::array::from_fn(|_| None);
        let mut rest_h = h;
        let mut rest_s = s;
        for (task, worker) in workers.iter_mut().enumerate() {
            let len = split_range(task, tasks, n_bands).count * band_stride;
            let (h, tail) = rest_h.split_at_mut(len);
            rest_h = tail;
            let s = match rest_s.take() {
                Some(data) => {
                    let (s, tail) = data.split_at_mut(len);
                    rest_s = Some(tail);
                    Some(s)
                }
                None => None,
            };
            task_slots[task] = Some(BandTask { worker, h, s });
        }
        fork(engine, shares, &mut task_slots[..tasks], |task, slot| {
            let Some(BandTask { worker, h, s }) = slot.as_mut() else {
                return;
            };
            let bands = split_range(task, tasks, n_bands);
            let targets = targets(d_blocks, h, q_blocks, s.as_deref_mut());
            let result = if distributed {
                back_band_range(worker, chunks, shape, bands.count, targets, task, timer)
            } else {
                let psi = &psi[bands.start * band_stride..][..bands.count * band_stride];
                band_range_all(
                    worker,
                    chunks,
                    shape,
                    psi,
                    bands.count,
                    targets,
                    task,
                    timer,
                )
            };
            worker.err = result.err();
        })?;
        drop(task_slots);
        first_error(workers)
    }

    /// Diagonals `sum_ij B_Gi D_ij B*_Gj` and the same with `q` of one local G
    /// row and spinor component (0 for `q` without an overlap metric).
    pub(crate) fn diagonal(
        &self,
        id: KsId,
        row: usize,
        spin_axis: usize,
    ) -> Result<(E::Real, E::Real), PlanewaveError> {
        // Hand-written contraction: a single-row bilinear form over the atom
        // projectors, evaluated directly to avoid a GEMM dispatch per row.
        let table_slot = *self
            .table_slots
            .get(&id)
            .ok_or(PlanewaveError::MissingKsId { id })?;
        let d_blocks = Self::d_of_spin(&self.d_blocks, self.atom_basis.len(), id.spin);
        let mut sums = [<E::Real as WaveScalar>::zero(); 2];
        let mut atom = 0usize;
        for chunk in &self.chunks {
            let chunk_slice = chunk.slot_slice(table_slot)?;
            let mut col_offset = 0usize;
            for &n_basis in &chunk.atom_basis {
                let rows = n_basis * self.spinor;
                let value =
                    |col: usize| E::projector(&chunk_slice[(col_offset + col) * chunk.ld..], row);
                for q in 0..n_basis {
                    let bq = value(q);
                    for p in 0..n_basis {
                        let bp = value(p);
                        // b_p b_q^*
                        let re = bp.re.mul(bq.re).add(bp.im.mul(bq.im));
                        let im = bp.im.mul(bq.re).sub(bp.re.mul(bq.im));
                        let index = (p + n_basis * spin_axis) + rows * (q + n_basis * spin_axis);
                        let matrices = [
                            Some(d_blocks[atom][index]),
                            self.q_blocks.as_ref().map(|blocks| blocks[atom][index]),
                        ];
                        for (sum, matrix) in sums.iter_mut().zip(matrices) {
                            if let Some(matrix) = matrix {
                                let m = matrix.to_complex();
                                *sum = sum.add(m.re.mul(re).sub(m.im.mul(im)));
                            }
                        }
                    }
                }
                col_offset += n_basis;
                atom += 1;
            }
        }
        Ok((sums[0], sums[1]))
    }

    /// Check the projector rows of a slot against the operator's layout.
    pub(crate) fn check_rows(&self, id: KsId, n_g: usize) -> Result<(), PlanewaveError> {
        let table_slot = *self
            .table_slots
            .get(&id)
            .ok_or(PlanewaveError::MissingKsId { id })?;
        for chunk in &self.chunks {
            let valid = chunk.valid_rows(table_slot)?;
            if valid != n_g {
                return Err(PlanewaveError::ShapeMismatch {
                    what: "projector valid G rows",
                    expected: n_g,
                    actual: valid,
                });
            }
        }
        Ok(())
    }
}

/// The outputs of one application: `H` with `D`, and `S` with `q`.
fn targets<'a, E: NonlocalElem>(
    d_blocks: &'a [Vec<E>],
    h: &'a mut [E],
    q_blocks: &'a Option<Vec<Vec<E>>>,
    s: Option<&'a mut [E]>,
) -> [Option<Target<'a, E>>; 2] {
    let overlap = match (q_blocks, s) {
        (Some(blocks), Some(out)) => Some(Target { blocks, out }),
        _ => None,
    };
    [
        Some(Target {
            blocks: d_blocks,
            out: h,
        }),
        overlap,
    ]
}

/// Visit the `P` entries of a band range as (index in the range's buffer, index
/// in the buffer of all bands), both in `[atom][band][spinor][basis]` order.
fn for_each_p(
    atom_basis: &[usize],
    spinor: usize,
    n_bands: usize,
    bands: GRange,
    mut visit: impl FnMut(usize, usize),
) {
    let mut local = 0usize;
    let mut atom_off = 0usize;
    for &n_basis in atom_basis {
        let rows = n_basis * spinor;
        let first = atom_off + rows * bands.start;
        for index in 0..rows * bands.count {
            visit(local, first + index);
            local += 1;
        }
        atom_off += rows * n_bands;
    }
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
