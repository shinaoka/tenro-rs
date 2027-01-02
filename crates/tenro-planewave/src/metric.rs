//! Inner products of wavefunction columns in both sphere modes.
//!
//! On the full sphere `<a|b> = sum_G a_G^* b_G`. For real orbitals on the half
//! sphere at Gamma `<a|b> = 2 Re sum_{G stored} a_G^* b_G - a_0 b_0`
//! (`docs/performance.md`), one real matrix product on the `(re, im)` pairs.

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex, Complex64};

use crate::error::PlanewaveError;
use crate::nonlocal::{Mat, MatMut, NonlocalElem};
use crate::scalar::{WaveScalar, cnorm_sq};
use crate::sphere::{GSphere, Sphere, WaveBlock};

fn check_slot<T: WaveScalar>(
    sphere: &Sphere,
    block: &WaveBlock<T>,
    slot: usize,
) -> Result<(), PlanewaveError> {
    let id = *block.slots().get(slot).ok_or(PlanewaveError::InvalidSlot {
        slot,
        slots: block.slots().len(),
    })?;
    if sphere.mode() != block.sphere() {
        return Err(PlanewaveError::ModeMismatch {
            expected: block.sphere(),
            found: sphere.mode(),
        });
    }
    let expected = block.g_owner().owner_slot(id)?.len();
    if sphere.len() != expected {
        return Err(PlanewaveError::ShapeMismatch {
            what: "inner product sphere",
            expected,
            actual: sphere.len(),
        });
    }
    Ok(())
}

/// Matrix `<left_i|right_j>` of one slot, column-major with the local bands of
/// `left` as rows, summed over the G ranks.
///
/// With `right = S psi` this is the overlap matrix `<psi_i|S|psi_j>`. At real
/// Gamma the result is real. `sphere` is the sphere of the slot. The result and
/// its buffers are allocated on every call.
///
/// # Errors
///
/// Returns [`PlanewaveError::Unsupported`] for bands distributed over columns
/// (step 2b.9), and typed errors for incompatible blocks, spheres and slots.
pub fn block_overlap<T: WaveScalar>(
    engine: &mut CpuEngine,
    sphere: &Sphere,
    left: &WaveBlock<T>,
    right: &WaveBlock<T>,
    slot: usize,
) -> Result<Vec<Complex64>, PlanewaveError> {
    check_slot(sphere, left, slot)?;
    left.ensure_compatible(right)?;
    if left.grid().pb() > 1 {
        return Err(PlanewaveError::Unsupported {
            what: "overlap matrix of distributed bands (step 2b.9)",
        });
    }
    match sphere.mode() {
        GSphere::Full => overlap::<Complex<T>>(
            engine,
            left,
            left.data_slice(),
            right.data_slice(),
            slot,
            None,
        ),
        GSphere::RealGamma => {
            let local = left.g_owner().local_slot(left.slots()[slot])?;
            let g0 = sphere
                .g0_index()
                .and_then(|g0| local.iter().position(|&g| g == g0));
            overlap::<T>(
                engine,
                left,
                T::as_real(left.data_slice())?,
                T::as_real(right.data_slice())?,
                slot,
                g0,
            )
        }
    }
}

fn overlap<E: NonlocalElem>(
    engine: &mut CpuEngine,
    block: &WaveBlock<E::Real>,
    left: &[E],
    right: &[E],
    slot: usize,
    g0: Option<usize>,
) -> Result<Vec<Complex64>, PlanewaveError> {
    let shape = block.data().shape();
    let bands = block.band_local(slot);
    let g_rows = shape[0] * E::ROWS;
    let ld = g_rows * shape[1];
    let n_g = block.n_g()[slot];
    let mut sum = vec![E::zero(); bands * bands];
    let mut part = vec![E::zero(); bands * bands];
    if n_g > 0 && bands > 0 {
        for spin in 0..block.spinor() {
            let mat = |data| Mat {
                data,
                offset: ld * shape[2] * slot + g_rows * spin,
                rows: n_g * E::ROWS,
                cols: bands,
                ld,
            };
            let out = MatMut {
                data: &mut part,
                offset: 0,
                rows: bands,
                cols: bands,
                ld: bands,
            };
            E::project(engine, mat(left), mat(right), out, g0)?;
            for (total, &value) in sum.iter_mut().zip(&part) {
                *total = total.plus(value);
            }
        }
    }
    let mut reduce = vec![0.0f64; sum.len() * E::REALS];
    for (value, out) in sum.iter().zip(reduce.chunks_exact_mut(E::REALS)) {
        value.store(out);
    }
    if block.grid().pg() > 1 {
        block.grid().column().all_reduce_sum_f64(&mut reduce)?;
    }
    Ok(reduce
        .chunks_exact(E::REALS)
        .map(|values| Complex64::new(values[0], values.get(1).copied().unwrap_or(0.0)))
        .collect())
}

/// Squared norms `<psi_n|psi_n>` of the local bands of one slot, summed over
/// the G ranks; residual norms of an eigensolver use it on `H psi - e S psi`.
///
/// # Errors
///
/// Returns typed errors for an incompatible sphere or slot.
pub fn block_norms_sq<T: WaveScalar>(
    sphere: &Sphere,
    block: &WaveBlock<T>,
    slot: usize,
) -> Result<Vec<f64>, PlanewaveError> {
    check_slot(sphere, block, slot)?;
    let local = block.g_owner().local_slot(block.slots()[slot])?;
    let shape = block.data().shape();
    let (g_max, spinor) = (shape[0], shape[1]);
    let first = g_max * spinor * shape[2] * slot;
    let data = block.data_slice();
    let weights = sphere.weights();
    let mut norms = vec![0.0f64; block.band_local(slot)];
    for (band, norm) in norms.iter_mut().enumerate() {
        for spin in 0..spinor {
            let column = &data[first + g_max * (spin + spinor * band)..][..local.len()];
            for (&value, &g) in column.iter().zip(local) {
                *norm += weights[g] * cnorm_sq(value).to_f64();
            }
        }
    }
    if block.grid().pg() > 1 {
        block.grid().column().all_reduce_sum_f64(&mut norms)?;
    }
    Ok(norms)
}
