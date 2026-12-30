//! Dense-grid and G-space fields, and the map between the coarse and dense boxes.

use std::sync::Arc;

use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftnOptions};
use tenferro_tensor::{Complex64, TypedTensor};

use crate::comm::ProcessGrid;
use crate::error::PlanewaveError;
use crate::fft::{DenseFft, DenseLayout, tensor_write_c64};
use crate::sphere::{FftBox, Sphere};

/// Real-space field on a box, shape `[n0, n1, n2, ncomp]`.
#[derive(Debug)]
pub struct RealField {
    box_: FftBox,
    data: TypedTensor<f64>,
}

impl RealField {
    /// Adopt data of shape `[n0, n1, n2, ncomp]` with `ncomp ∈ {1, 2, 4}`.
    pub fn new(box_: FftBox, data: TypedTensor<f64>) -> Result<Self, PlanewaveError> {
        let shape = data.shape();
        if shape.len() != 4 {
            return Err(PlanewaveError::ShapeMismatch {
                what: "RealField rank",
                expected: 4,
                actual: shape.len(),
            });
        }
        let dims = box_.dims();
        for axis in 0..3 {
            if shape[axis] != dims[axis] {
                return Err(PlanewaveError::ShapeMismatch {
                    what: "RealField box",
                    expected: dims[axis],
                    actual: shape[axis],
                });
            }
        }
        let ncomp = shape[3];
        if !matches!(ncomp, 1 | 2 | 4) {
            return Err(PlanewaveError::InvalidComponentCount { ncomp });
        }
        Ok(Self { box_, data })
    }

    /// Zero-filled field on `box_` with `ncomp` components.
    pub fn zeros(box_: FftBox, ncomp: usize) -> Result<Self, PlanewaveError> {
        if !matches!(ncomp, 1 | 2 | 4) {
            return Err(PlanewaveError::InvalidComponentCount { ncomp });
        }
        let dims = box_.dims();
        let shape = [dims[0], dims[1], dims[2], ncomp];
        let data = TypedTensor::from_vec_col_major(shape, vec![0.0f64; box_.len() * ncomp])
            .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
        Ok(Self { box_, data })
    }

    /// Box of this field.
    pub fn box_(&self) -> FftBox {
        self.box_
    }

    /// Number of components.
    pub fn ncomp(&self) -> usize {
        self.data.shape()[3]
    }

    /// Underlying tensor.
    pub fn data(&self) -> &TypedTensor<f64> {
        &self.data
    }

    /// Host slice of the data.
    pub fn data_slice(&self) -> &[f64] {
        self.data
            .as_slice()
            .expect("RealField data is host-resident")
    }

    /// Mutable host slice of the data (shape cannot be changed).
    pub fn data_mut(&mut self) -> &mut [f64] {
        self.data
            .host_data_mut()
            .expect("RealField data is host-resident")
    }

    pub(crate) fn tensor_mut(&mut self) -> &mut TypedTensor<f64> {
        &mut self.data
    }
}

/// G-space field on a sphere, shape `[n_g, ncomp]`.
#[derive(Debug)]
pub struct GField {
    sphere: Arc<Sphere>,
    data: TypedTensor<Complex64>,
}

impl GField {
    /// Adopt data of shape `[sphere.len(), ncomp]` with `ncomp ∈ {1, 2, 4}`.
    pub fn new(sphere: Arc<Sphere>, data: TypedTensor<Complex64>) -> Result<Self, PlanewaveError> {
        let shape = data.shape();
        if shape.len() != 2 {
            return Err(PlanewaveError::ShapeMismatch {
                what: "GField rank",
                expected: 2,
                actual: shape.len(),
            });
        }
        if shape[0] != sphere.len() {
            return Err(PlanewaveError::ShapeMismatch {
                what: "GField G rows",
                expected: sphere.len(),
                actual: shape[0],
            });
        }
        let ncomp = shape[1];
        if !matches!(ncomp, 1 | 2 | 4) {
            return Err(PlanewaveError::InvalidComponentCount { ncomp });
        }
        Ok(Self { sphere, data })
    }

    /// Zero-filled field on `sphere` with `ncomp` components.
    pub fn zeros(sphere: Arc<Sphere>, ncomp: usize) -> Result<Self, PlanewaveError> {
        if !matches!(ncomp, 1 | 2 | 4) {
            return Err(PlanewaveError::InvalidComponentCount { ncomp });
        }
        let data = TypedTensor::from_vec_col_major(
            [sphere.len(), ncomp],
            vec![Complex64::new(0.0, 0.0); sphere.len() * ncomp],
        )
        .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
        Ok(Self { sphere, data })
    }

    /// Sphere of this field.
    pub fn sphere(&self) -> &Arc<Sphere> {
        &self.sphere
    }

    /// Number of components.
    pub fn ncomp(&self) -> usize {
        self.data.shape()[1]
    }

    /// Underlying tensor.
    pub fn data(&self) -> &TypedTensor<Complex64> {
        &self.data
    }

    /// Host slice of the data.
    pub fn data_slice(&self) -> &[Complex64] {
        self.data.as_slice().expect("GField data is host-resident")
    }

    /// Mutable host slice of the data (shape cannot be changed).
    pub fn data_mut(&mut self) -> &mut [Complex64] {
        self.data
            .host_data_mut()
            .expect("GField data is host-resident")
    }

    pub(crate) fn tensor_mut(&mut self) -> &mut TypedTensor<Complex64> {
        &mut self.data
    }
}

/// Thin wrapper: G-space field → real-space field on the dense box.
pub fn g_to_real(
    fft: &mut DenseFft,
    engine: &mut CpuEngine,
    g: &GField,
    r: &mut RealField,
) -> Result<(), PlanewaveError> {
    if r.box_() != fft.box_() {
        return Err(PlanewaveError::ShapeMismatch {
            what: "RealField box",
            expected: fft.box_().len(),
            actual: r.box_().len(),
        });
    }
    if g.sphere().len() != fft.sphere().len() {
        return Err(PlanewaveError::ShapeMismatch {
            what: "GField sphere",
            expected: fft.sphere().len(),
            actual: g.sphere().len(),
        });
    }
    if g.ncomp() != r.ncomp() {
        return Err(PlanewaveError::ShapeMismatch {
            what: "field components",
            expected: g.ncomp(),
            actual: r.ncomp(),
        });
    }
    fft.to_box(engine, g.data(), r.tensor_mut())
}

/// Thin wrapper: real-space field on the dense box → G-space field.
pub fn real_to_g(
    fft: &mut DenseFft,
    engine: &mut CpuEngine,
    r: &RealField,
    g: &mut GField,
) -> Result<(), PlanewaveError> {
    if r.box_() != fft.box_() {
        return Err(PlanewaveError::ShapeMismatch {
            what: "RealField box",
            expected: fft.box_().len(),
            actual: r.box_().len(),
        });
    }
    if g.sphere().len() != fft.sphere().len() {
        return Err(PlanewaveError::ShapeMismatch {
            what: "GField sphere",
            expected: fft.sphere().len(),
            actual: g.sphere().len(),
        });
    }
    if g.ncomp() != r.ncomp() {
        return Err(PlanewaveError::ShapeMismatch {
            what: "field components",
            expected: r.ncomp(),
            actual: g.ncomp(),
        });
    }
    fft.from_box(engine, r.data(), g.tensor_mut())
}

/// Fourier map between the coarse and dense boxes and its adjoint.
pub struct BoxMap {
    coarse: FftBox,
    dense: FftBox,
    dense_layout: Arc<DenseLayout>,
    grid: Arc<ProcessGrid>,
    pairs: Vec<(usize, usize)>,
    executor: FftExecutor,
    fwd: FftnOptions,
    inv: FftnOptions,
    coarse_buf: Vec<Complex64>,
    dense_buf: Vec<Complex64>,
}

fn signed_axis(index: usize, len: usize) -> Option<i32> {
    if 2 * index < len {
        Some(index as i32)
    } else if 2 * index == len {
        None
    } else {
        Some(index as i32 - len as i32)
    }
}

impl BoxMap {
    /// Build the map; the dense box must contain the coarse box on every axis.
    /// Coarse Nyquist-plane components are dropped in both directions.
    pub fn new(
        coarse: FftBox,
        dense: FftBox,
        dense_layout: Arc<DenseLayout>,
        grid: Arc<ProcessGrid>,
    ) -> Result<Self, PlanewaveError> {
        let coarse_dims = coarse.dims();
        let dense_dims = dense.dims();
        for axis in 0..3 {
            if dense_dims[axis] < coarse_dims[axis] {
                return Err(PlanewaveError::BoxTooSmall {
                    rule: "box nesting",
                    axis,
                    max_index: coarse_dims[axis] as i64,
                    box_len: dense_dims[axis],
                });
            }
        }
        let mut pairs = Vec::new();
        for i2 in 0..coarse_dims[2] {
            let Some(g2) = signed_axis(i2, coarse_dims[2]) else {
                continue;
            };
            for i1 in 0..coarse_dims[1] {
                let Some(g1) = signed_axis(i1, coarse_dims[1]) else {
                    continue;
                };
                for i0 in 0..coarse_dims[0] {
                    let Some(g0) = signed_axis(i0, coarse_dims[0]) else {
                        continue;
                    };
                    let coarse_flat = i0 + coarse_dims[0] * (i1 + coarse_dims[1] * i2);
                    let dense_flat = dense.wrap_index([g0, g1, g2]);
                    pairs.push((coarse_flat, dense_flat));
                }
            }
        }
        let fwd = FftnOptions::default()
            .axes(vec![0, 1, 2])
            .norm(FftNorm::Forward);
        let inv = FftnOptions::default()
            .axes(vec![0, 1, 2])
            .norm(FftNorm::Forward);
        Ok(Self {
            coarse,
            dense,
            dense_layout,
            grid,
            pairs,
            executor: FftExecutor::default(),
            fwd,
            inv,
            coarse_buf: vec![Complex64::new(0.0, 0.0); coarse.len()],
            dense_buf: vec![Complex64::new(0.0, 0.0); dense.len()],
        })
    }

    /// Coarse box.
    pub fn coarse(&self) -> FftBox {
        self.coarse
    }

    /// Dense box.
    pub fn dense(&self) -> FftBox {
        self.dense
    }

    /// Dense-grid rank layout.
    pub fn dense_layout(&self) -> &Arc<DenseLayout> {
        &self.dense_layout
    }

    /// k-group process grid.
    pub fn grid(&self) -> &Arc<ProcessGrid> {
        &self.grid
    }

    fn validate_fields(
        &self,
        coarse: &RealField,
        dense: &RealField,
    ) -> Result<usize, PlanewaveError> {
        if coarse.box_() != self.coarse {
            return Err(PlanewaveError::ShapeMismatch {
                what: "coarse field box",
                expected: self.coarse.len(),
                actual: coarse.box_().len(),
            });
        }
        if dense.box_() != self.dense {
            return Err(PlanewaveError::ShapeMismatch {
                what: "dense field box",
                expected: self.dense.len(),
                actual: dense.box_().len(),
            });
        }
        if coarse.ncomp() != dense.ncomp() {
            return Err(PlanewaveError::ShapeMismatch {
                what: "field components",
                expected: coarse.ncomp(),
                actual: dense.ncomp(),
            });
        }
        Ok(coarse.ncomp())
    }

    /// Fourier zero-pad coarse → dense.
    ///
    /// Exact adjoint of [`Self::dense_to_coarse`] for the grid-normalized
    /// real-space inner product `(1/N) Σ_r f g`; coarse Nyquist-plane
    /// components are dropped.
    pub fn coarse_to_dense(
        &mut self,
        engine: &mut CpuEngine,
        coarse: &RealField,
        dense: &mut RealField,
    ) -> Result<(), PlanewaveError> {
        let ncomp = self.validate_fields(coarse, dense)?;
        let coarse_len = self.coarse.len();
        let dense_len = self.dense.len();
        let coarse_dims = self.coarse.dims();
        let dense_dims = self.dense.dims();
        let coarse_data = coarse.data_slice();
        let dense_data = dense.data_mut();
        for comp in 0..ncomp {
            for flat in 0..coarse_len {
                self.coarse_buf[flat] = Complex64::new(coarse_data[flat + coarse_len * comp], 0.0);
            }
            let coarse_shape = [coarse_dims[0], coarse_dims[1], coarse_dims[2]];
            let write = tensor_write_c64(&coarse_shape, &mut self.coarse_buf)?;
            self.executor
                .fftn_in_place(write, &self.fwd, engine)
                .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
            self.dense_buf.fill(Complex64::new(0.0, 0.0));
            for &(coarse_flat, dense_flat) in &self.pairs {
                self.dense_buf[dense_flat] = self.coarse_buf[coarse_flat];
            }
            let dense_shape = [dense_dims[0], dense_dims[1], dense_dims[2]];
            let write = tensor_write_c64(&dense_shape, &mut self.dense_buf)?;
            self.executor
                .ifftn_in_place(write, &self.inv, engine)
                .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
            for flat in 0..dense_len {
                dense_data[flat + dense_len * comp] = self.dense_buf[flat].re;
            }
        }
        Ok(())
    }

    /// Fourier drop dense → coarse (adjoint of [`Self::coarse_to_dense`]).
    pub fn dense_to_coarse(
        &mut self,
        engine: &mut CpuEngine,
        dense: &RealField,
        coarse: &mut RealField,
    ) -> Result<(), PlanewaveError> {
        let ncomp = self.validate_fields(coarse, dense)?;
        let coarse_len = self.coarse.len();
        let dense_len = self.dense.len();
        let coarse_dims = self.coarse.dims();
        let dense_dims = self.dense.dims();
        let dense_data = dense.data_slice();
        let coarse_data = coarse.data_mut();
        for comp in 0..ncomp {
            for flat in 0..dense_len {
                self.dense_buf[flat] = Complex64::new(dense_data[flat + dense_len * comp], 0.0);
            }
            let dense_shape = [dense_dims[0], dense_dims[1], dense_dims[2]];
            let write = tensor_write_c64(&dense_shape, &mut self.dense_buf)?;
            self.executor
                .fftn_in_place(write, &self.fwd, engine)
                .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
            self.coarse_buf.fill(Complex64::new(0.0, 0.0));
            for &(coarse_flat, dense_flat) in &self.pairs {
                self.coarse_buf[coarse_flat] = self.dense_buf[dense_flat];
            }
            let coarse_shape = [coarse_dims[0], coarse_dims[1], coarse_dims[2]];
            let write = tensor_write_c64(&coarse_shape, &mut self.coarse_buf)?;
            self.executor
                .ifftn_in_place(write, &self.inv, engine)
                .map_err(|error| PlanewaveError::Tensor(error.to_string()))?;
            for flat in 0..coarse_len {
                coarse_data[flat + coarse_len * comp] = self.coarse_buf[flat].re;
            }
        }
        Ok(())
    }
}
