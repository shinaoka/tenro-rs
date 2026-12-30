//! Data types of the block Davidson module.
//!
//! These definitions follow the shapes of `docs/architecture.md`. On `main`
//! the `comm`/`sphere`/`operator`/`metric` modules of `tenro-planewave` do not
//! exist yet, so the solver carries this small local version of the T0.5
//! interface for later reconciliation.

use tenferro_tensor::Complex;

use crate::eigen::scalar::{RealScalar, c_zero};

/// Identity of one k point and spin channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KsId {
    /// Index of the k point.
    pub k: usize,
    /// Spin channel index.
    pub spin: usize,
}

/// Full complex sphere or the half sphere of real wavefunctions at Γ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GSphere {
    /// Full complex sphere.
    Full,
    /// Half sphere for real orbitals at Γ.
    RealGamma,
}

/// A small dense tensor on the host, column-major.
#[derive(Clone, Debug)]
pub struct Tensor<T> {
    /// Shape, column-major.
    pub shape: Vec<usize>,
    /// Flat column-major data.
    pub data: Vec<T>,
}

impl<T> Tensor<T> {
    /// Change the shape without touching the data, if the product matches.
    pub fn reshape(&mut self, shape: Vec<usize>) -> bool {
        let len: usize = shape.iter().product();
        if len != self.data.len() {
            return false;
        }
        self.shape = shape;
        true
    }

    /// Flat index of a 2D element.
    pub fn index2(&self, row: usize, col: usize) -> usize {
        row + self.shape[0] * col
    }
}

impl<T: RealScalar> Tensor<T> {
    /// Allocate a zero-filled tensor of the given shape.
    pub fn zeros(shape: Vec<usize>) -> Self {
        let len = shape.iter().product();
        let mut data = Vec::with_capacity(len);
        data.resize(len, T::zero());
        Self { shape, data }
    }
}

/// Wavefunctions of one or more k/spin slots.
///
/// Data is column-major `[n_g_max, n_spinor, max_band, slot]`. Rows beyond
/// `n_g[slot]` are padding and are kept zero by this module. Only the first
/// `n_band[slot]` columns of a slot are active; the others are unused and
/// zero.
#[derive(Clone, Debug)]
pub struct WaveBlock<T: RealScalar> {
    /// Flat column-major data.
    pub data: Vec<Complex<T>>,
    /// Valid G rows of each slot.
    pub n_g: Vec<usize>,
    /// Spinor components (1 or 2).
    pub n_spinor: usize,
    /// Capacity in bands per slot.
    pub max_band: usize,
    /// Active band columns of each slot.
    pub n_band: Vec<usize>,
    /// Identities of the slots.
    pub slots: Vec<KsId>,
    /// Independent coefficients of each slot.
    pub dim: Vec<usize>,
    /// Sphere mode.
    pub sphere: GSphere,
    /// Allocated G rows per spinor component. Fixed at allocation: removing
    /// the slot with the most G rows must not change the spacing of the data.
    g_stride: usize,
}

impl<T: RealScalar> WaveBlock<T> {
    /// Allocate a zero block for `slots` with the given G counts.
    pub fn new(
        slots: Vec<KsId>,
        n_g: Vec<usize>,
        n_spinor: usize,
        max_band: usize,
        sphere: GSphere,
    ) -> Self {
        assert_eq!(slots.len(), n_g.len());
        let n_slots = slots.len();
        let n_g_max = n_g.iter().copied().max().unwrap_or(0);
        let dim = n_g.iter().map(|&g| g * n_spinor).collect();
        let len = n_slots * n_g_max * n_spinor * max_band;
        let mut data = Vec::with_capacity(len);
        data.resize(len, c_zero());
        Self {
            data,
            n_g,
            n_spinor,
            max_band,
            n_band: vec![0; n_slots],
            slots,
            dim,
            sphere,
            g_stride: n_g_max,
        }
    }

    /// Allocated G rows per spinor component: the maximum over the slots the
    /// block was allocated with, also after a slot was removed.
    pub fn n_g_max(&self) -> usize {
        self.g_stride
    }

    /// Number of rows of one band column (including padding rows).
    pub fn rows_alloc(&self) -> usize {
        self.n_g_max() * self.n_spinor
    }

    /// Number of slots currently stored.
    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    /// Offset of a slot in `data`.
    pub fn slot_base(&self, slot: usize) -> usize {
        slot * self.rows_alloc() * self.max_band
    }

    /// Offset of a band column of a slot in `data`.
    pub fn band_offset(&self, slot: usize, band: usize) -> usize {
        self.slot_base(slot) + band * self.rows_alloc()
    }

    /// Active columns of a slot as a slice.
    pub fn column(&self, slot: usize, band: usize) -> &[Complex<T>] {
        let start = self.band_offset(slot, band);
        &self.data[start..start + self.rows_alloc()]
    }

    /// Active columns of a slot as a mutable slice.
    pub fn column_mut(&mut self, slot: usize, band: usize) -> &mut [Complex<T>] {
        let rows = self.rows_alloc();
        let start = self.band_offset(slot, band);
        &mut self.data[start..start + rows]
    }

    /// Zero every column at or above the active band count of each slot.
    pub fn zero_unused_columns(&mut self) {
        let rows = self.rows_alloc();
        for slot in 0..self.n_slots() {
            for band in self.n_band[slot]..self.max_band {
                let start = self.band_offset(slot, band);
                self.data[start..start + rows].fill(c_zero());
            }
        }
    }

    /// Remove one slot, shifting later slots down.
    pub fn remove_slot(&mut self, index: usize) {
        let n_slots = self.slots.len();
        let stride = self.rows_alloc() * self.max_band;
        if index + 1 < n_slots {
            let start = (index + 1) * stride;
            let end = n_slots * stride;
            self.data.copy_within(start..end, index * stride);
        }
        let last = (n_slots - 1) * stride;
        self.data[last..last + stride].fill(c_zero());
        self.slots.remove(index);
        self.n_g.remove(index);
        self.n_band.remove(index);
        self.dim.remove(index);
    }
}

/// A subspace matrix block, replicated per slot in the 2a layout.
#[derive(Clone, Debug)]
pub struct SubspaceBlock<T: RealScalar> {
    /// Flat data, slot-major, each matrix column-major `max_rows x max_cols`.
    pub data: Vec<Complex<T>>,
    /// Capacity in rows per slot.
    pub max_rows: usize,
    /// Capacity in columns per slot.
    pub max_cols: usize,
    /// Active rows of each slot.
    pub n_rows: Vec<usize>,
    /// Active columns of each slot.
    pub n_cols: Vec<usize>,
}

impl<T: RealScalar> SubspaceBlock<T> {
    /// Allocate a zero block for `n_slots` matrices.
    pub fn zeros(n_slots: usize, max_rows: usize, max_cols: usize) -> Self {
        let len = n_slots * max_rows * max_cols;
        let mut data = Vec::with_capacity(len);
        data.resize(len, c_zero());
        Self {
            data,
            max_rows,
            max_cols,
            n_rows: vec![0; n_slots],
            n_cols: vec![0; n_slots],
        }
    }

    /// Number of slots.
    pub fn n_slots(&self) -> usize {
        self.n_rows.len()
    }

    /// Offset of a slot in `data`.
    pub fn slot_base(&self, slot: usize) -> usize {
        slot * self.max_rows * self.max_cols
    }

    /// Flat index of `(slot, row, col)`.
    pub fn index(&self, slot: usize, row: usize, col: usize) -> usize {
        self.slot_base(slot) + row + self.max_rows * col
    }

    /// Read an element.
    pub fn get(&self, slot: usize, row: usize, col: usize) -> Complex<T> {
        self.data[self.index(slot, row, col)]
    }

    /// Write an element.
    pub fn set(&mut self, slot: usize, row: usize, col: usize, value: Complex<T>) {
        let index = self.index(slot, row, col);
        self.data[index] = value;
    }

    /// Zero the whole block.
    pub fn zero(&mut self) {
        self.data.fill(c_zero());
    }

    /// Remove one slot, shifting later slots down.
    pub fn remove_slot(&mut self, index: usize) {
        let n_slots = self.n_rows.len();
        let stride = self.max_rows * self.max_cols;
        if index + 1 < n_slots {
            let start = (index + 1) * stride;
            let end = n_slots * stride;
            self.data.copy_within(start..end, index * stride);
        }
        let last = (n_slots - 1) * stride;
        self.data[last..last + stride].fill(c_zero());
        self.n_rows.remove(index);
        self.n_cols.remove(index);
    }
}

/// Ritz values of the projected problems, per slot.
#[derive(Clone, Debug)]
pub struct RitzValues {
    /// Capacity in bands per slot.
    pub max_band: usize,
    /// Number of active values of each slot.
    pub n_band: Vec<usize>,
    /// Values `[max_band, slot]` slot-major.
    pub values: Vec<f64>,
    /// Directions dropped during the solve of each slot.
    pub dropped: Vec<usize>,
}

impl RitzValues {
    /// Allocate zero values for `n_slots` slots.
    pub fn new(n_slots: usize, max_band: usize) -> Self {
        Self {
            max_band,
            n_band: vec![0; n_slots],
            values: vec![0.0; n_slots * max_band],
            dropped: vec![0; n_slots],
        }
    }

    /// Number of slots.
    pub fn n_slots(&self) -> usize {
        self.n_band.len()
    }

    /// Active values of a slot.
    pub fn slot_values(&self, slot: usize) -> &[f64] {
        let start = slot * self.max_band;
        &self.values[start..start + self.n_band[slot]]
    }

    /// Write one value.
    pub fn set(&mut self, slot: usize, band: usize, value: f64) {
        self.values[slot * self.max_band + band] = value;
    }

    /// Reset active counts for a new solve.
    pub fn reset(&mut self, n_band: usize) {
        self.n_band.fill(0);
        self.dropped.fill(0);
        if n_band > self.max_band {
            // Callers allocate max_band >= requested bands.
            debug_assert!(false, "RitzValues capacity exceeded");
        }
    }

    /// Remove one slot, shifting later slots down.
    pub fn remove_slot(&mut self, index: usize) {
        let n_slots = self.n_band.len();
        let stride = self.max_band;
        if index + 1 < n_slots {
            self.values
                .copy_within((index + 1) * stride..n_slots * stride, index * stride);
        }
        let last = (n_slots - 1) * stride;
        self.values[last..last + stride].fill(0.0);
        self.n_band.remove(index);
        self.dropped.remove(index);
    }
}
