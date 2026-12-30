//! Real scalar operations and in-place FFT hooks for generic wavefunctions.

use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftnOptions};
use tenferro_tensor::{
    Complex, Complex32, Complex64, TensorViewMut, TensorWrite, TypedTensorViewMut,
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

macro_rules! impl_scalar {
    ($real:ty, $complex:ty, $view:ident) => {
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
        }
    };
}

impl_scalar!(f64, Complex64, C64);
impl_scalar!(f32, Complex32, C32);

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
