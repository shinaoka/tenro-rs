//! Real scalar operations and in-place FFT hooks for generic wavefunctions.

use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftnOptions};
use tenferro_tensor::{
    Complex, Complex32, Complex64, DType, DotGeneralAccumulation, DotGeneralConfig, TensorDot,
    TensorRead, TensorView, TensorViewMut, TensorWrite, TypedTensorView, TypedTensorViewMut,
};

/// Real scalar of a wavefunction block (`f64` or `f32`).
pub trait WaveScalar: Copy + PartialEq + Send + Sync + 'static {
    /// Zero.
    fn zero() -> Self;
    /// One.
    fn one() -> Self;
    /// Convert from `f64`.
    fn from_f64(value: f64) -> Self;
    /// Convert to `f64`.
    fn to_f64(self) -> f64;
    /// Addition.
    fn add(self, other: Self) -> Self;
    /// Subtraction.
    fn sub(self, other: Self) -> Self;
    /// Multiplication.
    fn mul(self, other: Self) -> Self;
    /// Negation.
    fn neg(self) -> Self;
    /// Whether the value is finite.
    fn is_finite(self) -> bool;
    /// In-place complex-to-complex forward FFT along `opts.axes`.
    fn fftn_in_place(
        executor: &mut FftExecutor,
        engine: &mut CpuEngine,
        shape: &[usize],
        data: &mut [Complex<Self>],
        opts: &FftnOptions,
    ) -> Result<(), tenferro_tensor::Error>;
    /// In-place complex-to-complex inverse FFT along `opts.axes`.
    fn ifftn_in_place(
        executor: &mut FftExecutor,
        engine: &mut CpuEngine,
        shape: &[usize],
        data: &mut [Complex<Self>],
        opts: &FftnOptions,
    ) -> Result<(), tenferro_tensor::Error>;

    /// Matrix product `out = lhs * rhs` (or `out += lhs * rhs`) on arbitrary
    /// rank-2 strided slices, with optional conjugation of `lhs`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_into(
        engine: &mut CpuEngine,
        lhs_shape: [usize; 2],
        lhs_strides: [isize; 2],
        lhs_offset: isize,
        lhs: &[Complex<Self>],
        rhs_shape: [usize; 2],
        rhs_strides: [isize; 2],
        rhs_offset: isize,
        rhs: &[Complex<Self>],
        out_shape: [usize; 2],
        out_strides: [isize; 2],
        out_offset: isize,
        out: &mut [Complex<Self>],
        contract_lhs: usize,
        contract_rhs: usize,
        lhs_conj: bool,
        accumulate: bool,
    ) -> Result<(), tenferro_tensor::Error>;
}

fn col_major_strides(shape: &[usize]) -> [isize; 8] {
    let mut strides = [0isize; 8];
    let mut stride = 1isize;
    for (index, &extent) in shape.iter().enumerate().take(8) {
        strides[index] = stride;
        stride *= extent as isize;
    }
    strides
}

/// Rebase a strided slice view to offset 0 when the offset and both strides are
/// non-negative.
///
/// `tenferro-cpu`'s contraction plan cache hashes only `(dtype, shape, config,
/// conj)` into a slot while comparing `offset` in the cache key. Passing a
/// non-zero per-atom offset on a multi-threaded `CpuEngine` causes slices of
/// the same shape to collide in one cache slot and rebuild their `tcontract`
/// `PackedPlan` on every call above `FaerLimit::c64`. `PlaneWaveOperator` now
/// runs nonlocal GEMMs on per-worker serial engines, while keeping this rebase
/// in `WaveScalar::gemm_into` ensures any multi-threaded caller using strided
/// offsets still reuses a single zero-offset cached plan.
#[inline]
fn rebase_slice<T>(slice: &[T], strides: [isize; 2], offset: isize) -> (&[T], isize) {
    if offset > 0 && strides[0] >= 0 && strides[1] >= 0 {
        let start = offset as usize;
        if let Some(sub) = slice.get(start..) {
            return (sub, 0);
        }
    }
    (slice, offset)
}

#[inline]
fn rebase_slice_mut<T>(slice: &mut [T], strides: [isize; 2], offset: isize) -> (&mut [T], isize) {
    if offset > 0 && strides[0] >= 0 && strides[1] >= 0 {
        let start = offset as usize;
        if start <= slice.len() {
            return (&mut slice[start..], 0);
        }
    }
    (slice, offset)
}

macro_rules! impl_scalar {
    ($real:ty, $complex:ty, $view:ident, $view_mut:ident, $dtype:expr) => {
        impl WaveScalar for $real {
            #[inline]
            fn zero() -> Self {
                0.0
            }
            #[inline]
            fn one() -> Self {
                1.0
            }
            #[inline]
            fn from_f64(value: f64) -> Self {
                value as $real
            }
            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline]
            fn add(self, other: Self) -> Self {
                self + other
            }
            #[inline]
            fn sub(self, other: Self) -> Self {
                self - other
            }
            #[inline]
            fn mul(self, other: Self) -> Self {
                self * other
            }
            #[inline]
            fn neg(self) -> Self {
                -self
            }
            #[inline]
            fn is_finite(self) -> bool {
                <$real>::is_finite(self)
            }

            fn fftn_in_place(
                executor: &mut FftExecutor,
                engine: &mut CpuEngine,
                shape: &[usize],
                data: &mut [Complex<Self>],
                opts: &FftnOptions,
            ) -> Result<(), tenferro_tensor::Error> {
                let strides = col_major_strides(shape);
                let view = TypedTensorViewMut::<$complex>::from_slice(
                    shape,
                    &strides[..shape.len()],
                    0,
                    data,
                )?;
                let write = TensorWrite::from_view(TensorViewMut::$view(view));
                executor.fftn_in_place(write, opts, engine)
            }

            fn ifftn_in_place(
                executor: &mut FftExecutor,
                engine: &mut CpuEngine,
                shape: &[usize],
                data: &mut [Complex<Self>],
                opts: &FftnOptions,
            ) -> Result<(), tenferro_tensor::Error> {
                let strides = col_major_strides(shape);
                let view = TypedTensorViewMut::<$complex>::from_slice(
                    shape,
                    &strides[..shape.len()],
                    0,
                    data,
                )?;
                let write = TensorWrite::from_view(TensorViewMut::$view(view));
                executor.ifftn_in_place(write, opts, engine)
            }

            #[allow(clippy::too_many_arguments)]
            fn gemm_into(
                engine: &mut CpuEngine,
                lhs_shape: [usize; 2],
                lhs_strides: [isize; 2],
                lhs_offset: isize,
                lhs: &[Complex<Self>],
                rhs_shape: [usize; 2],
                rhs_strides: [isize; 2],
                rhs_offset: isize,
                rhs: &[Complex<Self>],
                out_shape: [usize; 2],
                out_strides: [isize; 2],
                out_offset: isize,
                out: &mut [Complex<Self>],
                contract_lhs: usize,
                contract_rhs: usize,
                lhs_conj: bool,
                accumulate: bool,
            ) -> Result<(), tenferro_tensor::Error> {
                let (lhs, lhs_offset) = rebase_slice(lhs, lhs_strides, lhs_offset);
                let (rhs, rhs_offset) = rebase_slice(rhs, rhs_strides, rhs_offset);
                let (out, out_offset) = rebase_slice_mut(out, out_strides, out_offset);
                let lhs_view = TypedTensorView::<$complex>::from_slice(
                    lhs_shape,
                    lhs_strides,
                    lhs_offset,
                    lhs,
                )?;
                let rhs_view = TypedTensorView::<$complex>::from_slice(
                    rhs_shape,
                    rhs_strides,
                    rhs_offset,
                    rhs,
                )?;
                let out_view = TypedTensorViewMut::<$complex>::from_slice(
                    out_shape,
                    out_strides,
                    out_offset,
                    out,
                )?;
                let lhs_read = TensorRead::from_view(TensorView::$view(lhs_view));
                let rhs_read = TensorRead::from_view(TensorView::$view(rhs_view));
                let out_write = TensorWrite::from_view(TensorViewMut::$view_mut(out_view));
                let mut accumulation = if accumulate {
                    DotGeneralAccumulation::add_to($dtype)?
                } else {
                    DotGeneralAccumulation::overwrite($dtype)?
                };
                accumulation.lhs_conj = lhs_conj;
                let config = DotGeneralConfig {
                    lhs_contracting_dims: [contract_lhs].as_slice().into(),
                    rhs_contracting_dims: [contract_rhs].as_slice().into(),
                    lhs_batch_dims: [].as_slice().into(),
                    rhs_batch_dims: [].as_slice().into(),
                };
                engine.dot_general_read_into_accum(
                    lhs_read,
                    rhs_read,
                    &config,
                    accumulation,
                    out_write,
                )
            }
        }
    };
}

impl_scalar!(f64, Complex64, C64, C64, DType::C64);
impl_scalar!(f32, Complex32, C32, C32, DType::C32);

/// Complex addition.
#[inline]
pub(crate) fn cadd<T: WaveScalar>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(a.re.add(b.re), a.im.add(b.im))
}

/// Complex scaling by a real scalar.
#[inline]
pub(crate) fn cscale<T: WaveScalar>(a: Complex<T>, s: T) -> Complex<T> {
    Complex::new(a.re.mul(s), a.im.mul(s))
}

/// Squared modulus of a complex value.
#[inline]
pub(crate) fn cnorm_sq<T: WaveScalar>(a: Complex<T>) -> T {
    a.re.mul(a.re).add(a.im.mul(a.im))
}

#[cfg(test)]
mod tests {
    use super::{WaveScalar, rebase_slice, rebase_slice_mut};
    use tenferro_cpu::CpuEngine;
    use tenferro_tensor::Complex64;

    #[test]
    fn rebase_slice_rebases_nonnegative_strided_views_and_preserves_edge_cases() {
        let data = [10i32, 20, 30, 40, 50];

        let (sub, off) = rebase_slice(&data, [1, 2], 2);
        assert_eq!(off, 0);
        assert_eq!(sub, &[30, 40, 50]);

        let (sub, off) = rebase_slice(&data, [0, 1], 3);
        assert_eq!(off, 0);
        assert_eq!(sub, &[40, 50]);

        let (sub, off) = rebase_slice(&data, [1, 2], 0);
        assert_eq!(off, 0);
        assert_eq!(sub, &data);

        let (sub, off) = rebase_slice(&data, [-1, 2], 2);
        assert_eq!(off, 2);
        assert_eq!(sub, &data);

        let (sub, off) = rebase_slice(&data, [1, -2], 2);
        assert_eq!(off, 2);
        assert_eq!(sub, &data);

        let (sub, off) = rebase_slice(&data, [1, 2], -1);
        assert_eq!(off, -1);
        assert_eq!(sub, &data);

        let (sub, off) = rebase_slice(&data, [1, 2], 6);
        assert_eq!(off, 6);
        assert_eq!(sub, &data);

        let mut mut_data = data;
        let (sub, off) = rebase_slice_mut(&mut mut_data, [1, 2], 2);
        assert_eq!(off, 0);
        assert_eq!(sub, &[30, 40, 50]);

        let (sub, off) = rebase_slice_mut(&mut mut_data, [1, -1], 2);
        assert_eq!(off, 2);
        assert_eq!(sub.len(), 5);

        let (sub, off) = rebase_slice_mut(&mut mut_data, [1, 2], 6);
        assert_eq!(off, 6);
        assert_eq!(sub.len(), 5);
    }

    #[test]
    fn gemm_into_with_nonzero_offsets_matches_reference_and_preserves_guards() {
        let m = 3usize;
        let k = 4usize;
        let n = 5usize;
        let lhs_pad = 3usize; // not a multiple of m or k
        let rhs_pad = 5usize;
        let out_pad = 2usize;
        let guard = Complex64::new(-999.25, 777.5);

        let mut lhs_buf = vec![guard; lhs_pad + k * m + 2];
        for col in 0..m {
            for row in 0..k {
                let idx = row + k * col;
                lhs_buf[lhs_pad + idx] =
                    Complex64::new((row + 1) as f64 * 0.3, -((col + 1) as f64 * 0.2));
            }
        }
        let mut rhs_buf = vec![guard; rhs_pad + k * n + 3];
        for col in 0..n {
            for row in 0..k {
                let idx = row + k * col;
                rhs_buf[rhs_pad + idx] =
                    Complex64::new((col + 2) as f64 * 0.15, (row + 1) as f64 * 0.25);
            }
        }
        let mut expected = vec![Complex64::new(0.0, 0.0); m * n];
        for col in 0..n {
            for row in 0..m {
                let mut sum = Complex64::new(0.0, 0.0);
                for p in 0..k {
                    let a = lhs_buf[lhs_pad + p + k * row].conj();
                    let b = rhs_buf[rhs_pad + p + k * col];
                    sum += a * b;
                }
                expected[row + m * col] = sum;
            }
        }

        for threads in [1usize, 2] {
            let mut engine = if threads == 1 {
                CpuEngine::serial()
            } else {
                let pool = tenferro_cpu::Pool::builder()
                    .threads(threads)
                    .build()
                    .unwrap();
                CpuEngine::try_new(pool).unwrap()
            };
            let mut out_buf = vec![guard; out_pad + m * n + 4];
            f64::gemm_into(
                &mut engine,
                [k, m],
                [1, k as isize],
                lhs_pad as isize,
                &lhs_buf,
                [k, n],
                [1, k as isize],
                rhs_pad as isize,
                &rhs_buf,
                [m, n],
                [1, m as isize],
                out_pad as isize,
                &mut out_buf,
                0,
                0,
                true,
                false,
            )
            .unwrap();
            for &g in &out_buf[..out_pad] {
                assert_eq!(g, guard);
            }
            for &g in &out_buf[out_pad + m * n..] {
                assert_eq!(g, guard);
            }
            for (idx, (&got, &want)) in out_buf[out_pad..out_pad + m * n]
                .iter()
                .zip(&expected)
                .enumerate()
            {
                assert!(
                    (got - want).norm() <= 1.0e-14,
                    "overwrite mismatch at {idx} (threads={threads}): {got:?} vs {want:?}"
                );
            }

            // Accumulate a second time and verify 2 * expected.
            f64::gemm_into(
                &mut engine,
                [k, m],
                [1, k as isize],
                lhs_pad as isize,
                &lhs_buf,
                [k, n],
                [1, k as isize],
                rhs_pad as isize,
                &rhs_buf,
                [m, n],
                [1, m as isize],
                out_pad as isize,
                &mut out_buf,
                0,
                0,
                true,
                true,
            )
            .unwrap();
            for &g in &out_buf[..out_pad] {
                assert_eq!(g, guard);
            }
            for &g in &out_buf[out_pad + m * n..] {
                assert_eq!(g, guard);
            }
            for (idx, (&got, &want)) in out_buf[out_pad..out_pad + m * n]
                .iter()
                .zip(&expected)
                .enumerate()
            {
                let doubled = want * 2.0;
                assert!(
                    (got - doubled).norm() <= 1.0e-14,
                    "accumulate mismatch at {idx} (threads={threads}): {got:?} vs {doubled:?}"
                );
            }
        }
    }
}
