//! Real scalar helpers and the tenferro bridge for the small subspace algebra.

use tenferro_cpu::CpuEngine;
use tenferro_tensor::Complex;

/// Real scalar of the wavefunctions (`f32` or `f64`).
///
/// The dense subspace operations (Gram matrices, rotations, Cholesky and
/// Hermitian eigensolves) are routed through tenferro with destination-taking
/// entry points. The bridge methods below convert the compact column-major
/// slices of this module into typed views without copying.
pub trait RealScalar:
    Copy
    + Clone
    + Send
    + Sync
    + 'static
    + PartialOrd
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Neg<Output = Self>
{
    /// Machine epsilon of the scalar.
    const EPSILON: Self;

    /// Additive identity.
    fn zero() -> Self;
    /// Multiplicative identity.
    fn one() -> Self;
    /// Conversion from `f64`.
    fn from_f64(value: f64) -> Self;
    /// Conversion to `f64`.
    fn to_f64(self) -> f64;
    /// Square root.
    fn sqrt(self) -> Self;
    /// Absolute value.
    fn abs(self) -> Self;
    /// Whether the value is finite.
    fn is_finite(self) -> bool;

    /// `out = A B`, or `out = A^H B` when `lhs_conj` is true.
    ///
    /// `a` has shape `[shape_a[0], shape_a[1]]` column-major and `b` has
    /// shape `[shape_b[0], shape_b[1]]`; one index of each is contracted.
    #[allow(clippy::too_many_arguments)]
    fn linalg_dot(
        shape_a: [usize; 2],
        shape_b: [usize; 2],
        shape_out: [usize; 2],
        contract_lhs: usize,
        contract_rhs: usize,
        lhs_conj: bool,
        a: &[Complex<Self>],
        b: &[Complex<Self>],
        out: &mut [Complex<Self>],
        engine: &mut CpuEngine,
    ) -> Result<(), tenferro_tensor::Error>;

    /// Lower Cholesky factor of a Hermitian positive definite matrix.
    fn linalg_cholesky_lower(
        p: usize,
        a: &[Complex<Self>],
        out: &mut [Complex<Self>],
        engine: &mut CpuEngine,
    ) -> Result<(), tenferro_tensor::Error>;

    /// Hermitian eigendecomposition; eigenvalues ascending, eigenvectors in
    /// columns.
    fn linalg_eigh(
        p: usize,
        a: &[Complex<Self>],
        values: &mut [Self],
        vectors: &mut [Complex<Self>],
        engine: &mut CpuEngine,
    ) -> Result<(), tenferro_tensor::Error>;

    /// Batched Hermitian eigendecomposition of `batch` matrices `p x p`.
    #[allow(clippy::too_many_arguments)]
    fn linalg_eigh_batch(
        p: usize,
        batch: usize,
        a: &[Complex<Self>],
        values: &mut [Self],
        vectors: &mut [Complex<Self>],
        engine: &mut CpuEngine,
    ) -> Result<(), tenferro_tensor::Error>;

    /// Solve `L X = B` for lower-triangular `L` (`p x p`) and `B` (`p x n`).
    fn linalg_triangular_lower_solve(
        p: usize,
        n: usize,
        l: &[Complex<Self>],
        b: &[Complex<Self>],
        x: &mut [Complex<Self>],
        engine: &mut CpuEngine,
    ) -> Result<(), tenferro_tensor::Error>;
}

/// Zero complex value.
pub fn c_zero<T: RealScalar>() -> Complex<T> {
    Complex::new(T::zero(), T::zero())
}

/// Complex value from real and imaginary parts.
pub fn c_new<T: RealScalar>(re: T, im: T) -> Complex<T> {
    Complex::new(re, im)
}

/// Addition.
pub fn c_add<T: RealScalar>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(a.re + b.re, a.im + b.im)
}

/// Subtraction.
pub fn c_sub<T: RealScalar>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(a.re - b.re, a.im - b.im)
}

/// Complex multiplication.
pub fn c_mul<T: RealScalar>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(
        a.re * b.re - a.im * b.im,
        a.re * b.im + a.im * b.re,
    )
}

/// Conjugate.
pub fn c_conj<T: RealScalar>(a: Complex<T>) -> Complex<T> {
    Complex::new(a.re, T::zero() - a.im)
}

/// Scale by a real scalar.
pub fn c_scale<T: RealScalar>(a: Complex<T>, s: T) -> Complex<T> {
    Complex::new(a.re * s, a.im * s)
}

/// Divide by a positive real scalar.
pub fn c_div_real<T: RealScalar>(a: Complex<T>, s: T) -> Complex<T> {
    Complex::new(a.re / s, a.im / s)
}

/// Squared modulus.
pub fn c_norm_sq<T: RealScalar>(a: Complex<T>) -> T {
    a.re * a.re + a.im * a.im
}

/// Complex conjugate transpose of a column-major `rows x cols` matrix.
pub fn c_adjoint<T: RealScalar>(a: &[Complex<T>], rows: usize, cols: usize, out: &mut [Complex<T>]) {
    for col in 0..cols {
        for row in 0..rows {
            out[col + cols * row] = c_conj(a[row + rows * col]);
        }
    }
}

macro_rules! impl_real_scalar {
    ($t:ty, $complex:ty, $view_c:ident, $view_mut_c:ident, $dtype_c:ident, $view_r:ident, $dtype_r:ident, $real_ty:ty) => {
        impl RealScalar for $t {
            const EPSILON: Self = <$t>::EPSILON;

            fn zero() -> Self {
                0.0
            }
            fn one() -> Self {
                1.0
            }
            fn from_f64(value: f64) -> Self {
                value as $t
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }
            fn abs(self) -> Self {
                <$t>::abs(self)
            }
            fn is_finite(self) -> bool {
                <$t>::is_finite(self)
            }

            #[allow(clippy::too_many_arguments)]
            fn linalg_dot(
                shape_a: [usize; 2],
                shape_b: [usize; 2],
                shape_out: [usize; 2],
                contract_lhs: usize,
                contract_rhs: usize,
                lhs_conj: bool,
                a: &[Complex<Self>],
                b: &[Complex<Self>],
                out: &mut [Complex<Self>],
                engine: &mut CpuEngine,
            ) -> Result<(), tenferro_tensor::Error> {
                use tenferro_tensor::{
                    DotGeneralAccumulation, DotGeneralConfig, TensorDot, TensorRead, TensorView,
                    TensorViewMut, TensorWrite, TypedTensorView, TypedTensorViewMut,
                };

                let av = TypedTensorView::<$complex>::from_slice(
                    &shape_a,
                    &[1, shape_a[0] as isize],
                    0,
                    a,
                )?;
                let bv = TypedTensorView::<$complex>::from_slice(
                    &shape_b,
                    &[1, shape_b[0] as isize],
                    0,
                    b,
                )?;
                let ov = TypedTensorViewMut::<$complex>::from_slice(
                    &shape_out,
                    &[1, shape_out[0] as isize],
                    0,
                    out,
                )?;
                let ar = TensorRead::from_view(TensorView::$view_c(av));
                let br = TensorRead::from_view(TensorView::$view_c(bv));
                let ow = TensorWrite::from_view(TensorViewMut::$view_mut_c(ov));
                let config = DotGeneralConfig {
                    lhs_contracting_dims: std::slice::from_ref(&contract_lhs).into(),
                    rhs_contracting_dims: std::slice::from_ref(&contract_rhs).into(),
                    lhs_batch_dims: [].as_slice().into(),
                    rhs_batch_dims: [].as_slice().into(),
                };
                let mut accumulation =
                    DotGeneralAccumulation::overwrite(tenferro_tensor::DType::$dtype_c)?;
                accumulation.lhs_conj = lhs_conj;
                engine.dot_general_read_into_accum(ar, br, &config, accumulation, ow)?;
                Ok(())
            }

            fn linalg_cholesky_lower(
                p: usize,
                a: &[Complex<Self>],
                out: &mut [Complex<Self>],
                engine: &mut CpuEngine,
            ) -> Result<(), tenferro_tensor::Error> {
                use tenferro_linalg::{CholeskyOptions, LinalgOps};
                use tenferro_tensor::{
                    Dest, TensorRead, TensorView, TensorViewMut, TensorWrite, TypedTensorView,
                    TypedTensorViewMut,
                };

                let av = TypedTensorView::<$complex>::from_slice(
                    &[p, p],
                    &[1, p as isize],
                    0,
                    a,
                )?;
                let ov = TypedTensorViewMut::<$complex>::from_slice(
                    &[p, p],
                    &[1, p as isize],
                    0,
                    out,
                )?;
                let ar = TensorRead::from_view(TensorView::$view_c(av));
                let ow = TensorWrite::from_view(TensorViewMut::$view_mut_c(ov));
                ar.cholesky_into(
                    &CholeskyOptions::default(),
                    engine,
                    Dest::overwrite(ow),
                )?;
                Ok(())
            }

            fn linalg_eigh(
                p: usize,
                a: &[Complex<Self>],
                values: &mut [Self],
                vectors: &mut [Complex<Self>],
                engine: &mut CpuEngine,
            ) -> Result<(), tenferro_tensor::Error> {
                use tenferro_linalg::{Eigh, EighOptions, LinalgOps};
                use tenferro_tensor::{
                    Dest, TensorRead, TensorView, TensorViewMut, TensorWrite, TypedTensorView,
                    TypedTensorViewMut,
                };

                let av = TypedTensorView::<$complex>::from_slice(
                    &[p, p],
                    &[1, p as isize],
                    0,
                    a,
                )?;
                let vv = TypedTensorViewMut::<$complex>::from_slice(
                    &[p, p],
                    &[1, p as isize],
                    0,
                    vectors,
                )?;
                let wv = TypedTensorViewMut::<$real_ty>::from_slice(&[p], &[1], 0, values)?;
                let ar = TensorRead::from_view(TensorView::$view_c(av));
                let vw = TensorWrite::from_view(TensorViewMut::$view_mut_c(vv));
                let ww = TensorWrite::from_view(TensorViewMut::$view_r(wv));
                ar.eigh_into(
                    &EighOptions::default(),
                    engine,
                    Eigh {
                        values: Dest::overwrite(ww),
                        vectors: Dest::overwrite(vw),
                    },
                )?;
                Ok(())
            }

            fn linalg_eigh_batch(
                p: usize,
                batch: usize,
                a: &[Complex<Self>],
                values: &mut [Self],
                vectors: &mut [Complex<Self>],
                engine: &mut CpuEngine,
            ) -> Result<(), tenferro_tensor::Error> {
                use tenferro_linalg::{Eigh, EighOptions, LinalgOps};
                use tenferro_tensor::{
                    Dest, TensorRead, TensorView, TensorViewMut, TensorWrite, TypedTensorView,
                    TypedTensorViewMut,
                };

                let av = TypedTensorView::<$complex>::from_slice(
                    &[p, p, batch],
                    &[1, p as isize, (p * p) as isize],
                    0,
                    a,
                )?;
                let vv = TypedTensorViewMut::<$complex>::from_slice(
                    &[p, p, batch],
                    &[1, p as isize, (p * p) as isize],
                    0,
                    vectors,
                )?;
                let wv = TypedTensorViewMut::<$real_ty>::from_slice(
                    &[p, batch],
                    &[1, p as isize],
                    0,
                    values,
                )?;
                let ar = TensorRead::from_view(TensorView::$view_c(av));
                let vw = TensorWrite::from_view(TensorViewMut::$view_mut_c(vv));
                let ww = TensorWrite::from_view(TensorViewMut::$view_r(wv));
                ar.eigh_into(
                    &EighOptions::default(),
                    engine,
                    Eigh {
                        values: Dest::overwrite(ww),
                        vectors: Dest::overwrite(vw),
                    },
                )?;
                Ok(())
            }

            fn linalg_triangular_lower_solve(
                p: usize,
                n: usize,
                l: &[Complex<Self>],
                b: &[Complex<Self>],
                x: &mut [Complex<Self>],
                engine: &mut CpuEngine,
            ) -> Result<(), tenferro_tensor::Error> {
                use tenferro_linalg::{LinalgOps, TriangularSolveOptions};
                use tenferro_tensor::{
                    Dest, TensorRead, TensorView, TensorViewMut, TensorWrite, TypedTensorView,
                    TypedTensorViewMut,
                };

                let lv = TypedTensorView::<$complex>::from_slice(
                    &[p, p],
                    &[1, p as isize],
                    0,
                    l,
                )?;
                let bv = TypedTensorView::<$complex>::from_slice(
                    &[p, n],
                    &[1, p as isize],
                    0,
                    b,
                )?;
                let xv = TypedTensorViewMut::<$complex>::from_slice(
                    &[p, n],
                    &[1, p as isize],
                    0,
                    x,
                )?;
                let lr = TensorRead::from_view(TensorView::$view_c(lv));
                let br = TensorRead::from_view(TensorView::$view_c(bv));
                let xw = TensorWrite::from_view(TensorViewMut::$view_mut_c(xv));
                lr.triangular_solve_into(
                    &br,
                    &TriangularSolveOptions::default(),
                    engine,
                    Dest::overwrite(xw),
                )?;
                Ok(())
            }
        }
    };
}

impl_real_scalar!(
    f64,
    tenferro_tensor::Complex64,
    C64,
    C64,
    C64,
    F64,
    F64,
    f64
);
impl_real_scalar!(
    f32,
    tenferro_tensor::Complex32,
    C32,
    C32,
    C32,
    F32,
    F32,
    f32
);
