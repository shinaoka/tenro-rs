//! Single- and double-precision complex scalars and their tenferro views.

use num_complex::Complex;
use num_traits::Float;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftnOptions};
use tenferro_tensor::{
    TensorRead, TensorView, TensorViewMut, TensorWrite, TypedTensorView, TypedTensorViewMut,
};

/// Real scalar precision of the prototype kernels (`f32` or `f64`).
pub trait Precision: Float + Send + Sync + 'static {
    /// Build a dtype-erased read view over a complex slice.
    fn read_view<'a>(
        shape: &[usize],
        strides: &[isize],
        offset: isize,
        data: &'a [Complex<Self>],
    ) -> Result<TensorRead<'a>, tenferro_tensor::Error>;

    /// Build a dtype-erased write view over a complex slice.
    fn write_view<'a>(
        shape: &[usize],
        strides: &[isize],
        offset: isize,
        data: &'a mut [Complex<Self>],
    ) -> Result<TensorWrite<'a>, tenferro_tensor::Error>;

    /// Run a forward 3D (axes 0, 1, 2) FFT in place on a compact buffer.
    fn fftn_in_place(
        executor: &mut FftExecutor,
        engine: &mut CpuEngine,
        shape: &[usize],
        data: &mut [Complex<Self>],
        opts: &FftnOptions,
    ) -> Result<(), tenferro_tensor::Error>;

    /// Run an inverse 3D (axes 0, 1, 2) FFT in place on a compact buffer.
    fn ifftn_in_place(
        executor: &mut FftExecutor,
        engine: &mut CpuEngine,
        shape: &[usize],
        data: &mut [Complex<Self>],
        opts: &FftnOptions,
    ) -> Result<(), tenferro_tensor::Error>;

    /// Convert an `f64` to this precision.
    fn cast_from_f64(value: f64) -> Self;

    /// Convert this precision to `f64`.
    fn cast_to_f64(self) -> f64;
}

macro_rules! impl_precision {
    ($real:ty, $complex:ty, $view:ident, $view_mut:ident) => {
        impl Precision for $real {
            fn read_view<'a>(
                shape: &[usize],
                strides: &[isize],
                offset: isize,
                data: &'a [Complex<Self>],
            ) -> Result<TensorRead<'a>, tenferro_tensor::Error> {
                let view = TypedTensorView::<$complex>::from_slice(shape, strides, offset, data)?;
                Ok(TensorRead::from_view(TensorView::$view(view)))
            }

            fn write_view<'a>(
                shape: &[usize],
                strides: &[isize],
                offset: isize,
                data: &'a mut [Complex<Self>],
            ) -> Result<TensorWrite<'a>, tenferro_tensor::Error> {
                let view =
                    TypedTensorViewMut::<$complex>::from_slice(shape, strides, offset, data)?;
                Ok(TensorWrite::from_view(TensorViewMut::$view_mut(view)))
            }

            fn fftn_in_place(
                executor: &mut FftExecutor,
                engine: &mut CpuEngine,
                shape: &[usize],
                data: &mut [Complex<Self>],
                opts: &FftnOptions,
            ) -> Result<(), tenferro_tensor::Error> {
                let strides = compact_strides(shape);
                let view = TypedTensorViewMut::<$complex>::from_slice(shape, strides, 0, data)?;
                let write = TensorWrite::from_view(TensorViewMut::$view_mut(view));
                executor.fftn_in_place(write, opts, engine)
            }

            fn ifftn_in_place(
                executor: &mut FftExecutor,
                engine: &mut CpuEngine,
                shape: &[usize],
                data: &mut [Complex<Self>],
                opts: &FftnOptions,
            ) -> Result<(), tenferro_tensor::Error> {
                let strides = compact_strides(shape);
                let view = TypedTensorViewMut::<$complex>::from_slice(shape, strides, 0, data)?;
                let write = TensorWrite::from_view(TensorViewMut::$view_mut(view));
                executor.ifftn_in_place(write, opts, engine)
            }

            fn cast_from_f64(value: f64) -> Self {
                value as $real
            }

            fn cast_to_f64(self) -> f64 {
                self as f64
            }
        }
    };
}

impl_precision!(f64, num_complex::Complex64, C64, C64);
impl_precision!(f32, num_complex::Complex32, C32, C32);

fn compact_strides(shape: &[usize]) -> Vec<isize> {
    let mut strides = Vec::with_capacity(shape.len());
    let mut stride = 1isize;
    for &extent in shape {
        strides.push(stride);
        stride *= extent as isize;
    }
    strides
}
