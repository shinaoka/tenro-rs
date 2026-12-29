//! Preallocated plan for one block application of H and S.

use num_complex::Complex;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftnOptions};
use tenferro_tensor::{DotGeneralAccumulation, DotGeneralConfig, TensorDot};

use crate::error::HpsiError;
use crate::geometry::{Geometry, SphereMode};
use crate::potential::Potential;
use crate::precision::Precision;
use crate::projectors::Projectors;
use crate::waveblock::WaveBlock;

/// Preallocated prototype plan for `H Ψ` and `S Ψ` on one rank.
pub struct HpsiPlan<T: Precision> {
    geometry: Geometry,
    potential: Potential<T>,
    projectors: Projectors<T>,
    engine: CpuEngine,
    executor: FftExecutor,
    ifft_opts: FftnOptions,
    fft_opts: FftnOptions,
    kinetic: Vec<T>,
    box_buf: Vec<Complex<T>>,
    p_buf: Vec<Complex<T>>,
    x_buf: Vec<Complex<T>>,
}

impl<T: Precision> HpsiPlan<T> {
    /// Build a plan for `geometry`, `potential` and `projectors`.
    pub fn new(
        geometry: Geometry,
        potential: Potential<T>,
        projectors: Projectors<T>,
    ) -> Result<Self, HpsiError> {
        potential.validate(&geometry)?;
        projectors.validate(&geometry)?;

        let n_band = geometry.n_band();
        let n_spinor = geometry.n_spinor();
        let kinetic: Vec<T> = geometry
            .kinetic_f64()
            .iter()
            .map(|&value| T::cast_from_f64(value))
            .collect();
        let box_buf = vec![Complex::new(T::zero(), T::zero()); geometry.box_len() * n_spinor];
        let max_proj = projectors.max_chunk_proj();
        let scratch_len = max_proj * n_spinor * n_band;
        let p_buf = vec![Complex::new(T::zero(), T::zero()); scratch_len];
        let x_buf = vec![Complex::new(T::zero(), T::zero()); scratch_len];

        Ok(Self {
            geometry,
            potential,
            projectors,
            engine: CpuEngine::serial(),
            executor: FftExecutor::default(),
            ifft_opts: FftnOptions::default()
                .axes(vec![0, 1, 2])
                .norm(FftNorm::Forward),
            fft_opts: FftnOptions::default()
                .axes(vec![0, 1, 2])
                .norm(FftNorm::Backward),
            kinetic,
            box_buf,
            p_buf,
            x_buf,
        })
    }

    /// Apply `H` and optionally `S` to `psi`.
    ///
    /// Writes `H psi` into `h` and, when `s` is `Some`, `S psi` into `s`.
    /// `P = B† psi` is computed once and reused for both `H` and `S`.
    pub fn apply_hs(
        &mut self,
        psi: &WaveBlock<T>,
        h: &mut WaveBlock<T>,
        mut s: Option<&mut WaveBlock<T>>,
    ) -> Result<(), HpsiError> {
        psi.validate_input_for(&self.geometry)?;
        h.validate_for(&self.geometry)?;
        if let Some(s_block) = s.as_deref_mut() {
            s_block.validate_for(&self.geometry)?;
        }

        let n_g = self.geometry.stored_n_g();
        let n_spinor = self.geometry.n_spinor();
        let n_band = self.geometry.n_band();
        let zero = T::zero();
        for band in 0..n_band {
            for spinor in 0..n_spinor {
                for (g, &kinetic_value) in self.kinetic.iter().enumerate() {
                    let index = g + n_g * (spinor + n_spinor * band);
                    let kinetic = Complex::new(kinetic_value, zero);
                    h.data_mut()[index] = psi.data()[index] * kinetic;
                }
            }
        }
        if let Some(s_block) = s.as_deref_mut() {
            s_block.data_mut().copy_from_slice(psi.data());
        }

        self.add_local_potential(psi, h.data_mut())?;

        let s_data = s.map(|block| block.data_mut());
        self.add_nonlocal(psi, h.data_mut(), s_data)?;
        Ok(())
    }

    fn add_local_potential(
        &mut self,
        psi: &WaveBlock<T>,
        h_data: &mut [Complex<T>],
    ) -> Result<(), HpsiError> {
        let Self {
            geometry,
            potential,
            engine,
            executor,
            ifft_opts,
            fft_opts,
            box_buf,
            ..
        } = self;
        let [n0, n1, n2] = geometry.box_dims();
        let box_len = geometry.box_len();
        let n_spinor = geometry.n_spinor();
        let n_band = geometry.n_band();
        let n_g = geometry.stored_n_g();
        let shape = [n0, n1, n2, n_spinor];
        let box_strides = [1isize, n0 as isize, (n0 * n1) as isize, box_len as isize];
        let inv_n = T::cast_from_f64(1.0 / box_len as f64);
        let zero = Complex::new(T::zero(), T::zero());
        let psi_data = psi.data();

        for band in 0..n_band {
            box_buf.fill(zero);
            match geometry.mode() {
                SphereMode::Full => {
                    for spinor in 0..n_spinor {
                        for g in 0..n_g {
                            let value = psi_data[g + n_g * (spinor + n_spinor * band)];
                            box_buf[geometry.box_index(g) + box_len * spinor] = value;
                        }
                    }
                }
                SphereMode::RealGamma => {
                    for g in 0..n_g {
                        let value = psi_data[g + n_g * band];
                        let index = geometry.box_index(g);
                        box_buf[index] = value;
                        if let Some(neg_index) = geometry.neg_box_index(g)
                            && neg_index != index
                        {
                            box_buf[neg_index] = value.conj();
                        }
                    }
                }
            }

            T::ifftn_in_place(executor, engine, &shape, &box_strides, box_buf, ifft_opts)?;

            if n_spinor == 1 {
                let v0 = &potential.fields[0];
                for index in 0..box_len {
                    let v = v0[index] * inv_n;
                    box_buf[index] = box_buf[index] * Complex::new(v, T::zero());
                }
            } else {
                let v0 = &potential.fields[0];
                let vx = &potential.fields[1];
                let vy = &potential.fields[2];
                let vz = &potential.fields[3];
                for index in 0..box_len {
                    let a = box_buf[index];
                    let b = box_buf[box_len + index];
                    let v0i = v0[index];
                    let vxi = vx[index];
                    let vyi = vy[index];
                    let vzi = vz[index];
                    let v00 = Complex::new((v0i + vzi) * inv_n, T::zero());
                    let v11 = Complex::new((v0i - vzi) * inv_n, T::zero());
                    let v01 = Complex::new(vxi * inv_n, -vyi * inv_n);
                    let v10 = Complex::new(vxi * inv_n, vyi * inv_n);
                    box_buf[index] = v00 * a + v01 * b;
                    box_buf[box_len + index] = v10 * a + v11 * b;
                }
            }

            T::fftn_in_place(executor, engine, &shape, &box_strides, box_buf, fft_opts)?;

            match geometry.mode() {
                SphereMode::Full => {
                    for spinor in 0..n_spinor {
                        for g in 0..n_g {
                            let index = g + n_g * (spinor + n_spinor * band);
                            h_data[index] =
                                h_data[index] + box_buf[geometry.box_index(g) + box_len * spinor];
                        }
                    }
                }
                SphereMode::RealGamma => {
                    let g0 = geometry.g0_stored();
                    for g in 0..n_g {
                        let index = g + n_g * band;
                        let mut value = box_buf[geometry.box_index(g)];
                        if Some(g) == g0 {
                            value.im = T::zero();
                        }
                        h_data[index] = h_data[index] + value;
                    }
                }
            }
        }
        Ok(())
    }

    fn add_nonlocal(
        &mut self,
        psi: &WaveBlock<T>,
        h_data: &mut [Complex<T>],
        mut s_data: Option<&mut [Complex<T>]>,
    ) -> Result<(), HpsiError> {
        let Self {
            geometry,
            projectors,
            engine,
            p_buf,
            x_buf,
            ..
        } = self;
        let n_g = geometry.stored_n_g();
        let n_spinor = geometry.n_spinor();
        let n_band = geometry.n_band();
        let n_g_bands = n_spinor * n_band;
        let psi_data = psi.data();
        let real_gamma = geometry.mode() == SphereMode::RealGamma;

        let contract_g = DotGeneralConfig {
            lhs_contracting_dims: [0].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        };
        let backproject = DotGeneralConfig {
            lhs_contracting_dims: [1].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        };

        for chunk in &projectors.chunks {
            let n_proj_chunk = chunk.atom_range.len() * projectors.n_chan_per_atom;
            let p_len = n_proj_chunk * n_spinor * n_band;
            let g_strides = [1isize, n_g as isize];
            let p_strides = [1isize, n_proj_chunk as isize];

            dot_general(
                engine,
                &[n_g, n_proj_chunk],
                &g_strides,
                0,
                &chunk.b,
                &[n_g, n_g_bands],
                &g_strides,
                0,
                psi_data,
                &contract_g,
                true,
                false,
                &[n_proj_chunk, n_g_bands],
                &p_strides,
                0,
                &mut p_buf[..p_len],
            )?;

            if real_gamma {
                let g0 = geometry
                    .g0_stored()
                    .ok_or(HpsiError::MissingPartner([0, 0, 0]))?;
                let two = T::cast_from_f64(2.0);
                for p in 0..n_proj_chunk {
                    let b0 = chunk.b[g0 + n_g * p];
                    for band in 0..n_band {
                        let index = p + n_proj_chunk * band;
                        let raw = p_buf[index];
                        let psi0 = psi_data[g0 + n_g * band];
                        let correction = (b0.conj() * psi0).re;
                        p_buf[index] = Complex::new(two * raw.re - correction, T::zero());
                    }
                }
            }

            if let Some(s_slice) = s_data.as_deref_mut() {
                apply_atom_blocks(
                    engine,
                    projectors,
                    &chunk.q,
                    n_proj_chunk,
                    n_spinor,
                    n_band,
                    &p_buf[..p_len],
                    &mut x_buf[..p_len],
                )?;
                dot_general(
                    engine,
                    &[n_g, n_proj_chunk],
                    &g_strides,
                    0,
                    &chunk.b,
                    &[n_proj_chunk, n_g_bands],
                    &p_strides,
                    0,
                    &x_buf[..p_len],
                    &backproject,
                    false,
                    true,
                    &[n_g, n_g_bands],
                    &g_strides,
                    0,
                    s_slice,
                )?;
            }

            apply_atom_blocks(
                engine,
                projectors,
                &chunk.d,
                n_proj_chunk,
                n_spinor,
                n_band,
                &p_buf[..p_len],
                &mut x_buf[..p_len],
            )?;
            dot_general(
                engine,
                &[n_g, n_proj_chunk],
                &g_strides,
                0,
                &chunk.b,
                &[n_proj_chunk, n_g_bands],
                &p_strides,
                0,
                &x_buf[..p_len],
                &backproject,
                false,
                true,
                &[n_g, n_g_bands],
                &g_strides,
                0,
                h_data,
            )?;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_atom_blocks<T: Precision>(
    engine: &mut CpuEngine,
    projectors: &Projectors<T>,
    blocks: &[Vec<Complex<T>>],
    n_proj_chunk: usize,
    n_spinor: usize,
    n_band: usize,
    p_buf: &[Complex<T>],
    x_buf: &mut [Complex<T>],
) -> Result<(), HpsiError> {
    let n_chan = projectors.n_chan_per_atom;
    if n_spinor == 1 {
        let config = DotGeneralConfig {
            lhs_contracting_dims: [1].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        };
        for (local_atom, block) in blocks.iter().enumerate() {
            let start = local_atom * n_chan;
            dot_general(
                engine,
                &[n_chan, n_chan],
                &[1, n_chan as isize],
                0,
                block,
                &[n_chan, n_band],
                &[1, n_proj_chunk as isize],
                0,
                &p_buf[start..],
                &config,
                false,
                false,
                &[n_chan, n_band],
                &[1, n_proj_chunk as isize],
                0,
                &mut x_buf[start..],
            )?;
        }
    } else {
        let dim_atom = n_chan * n_spinor;
        let config = DotGeneralConfig {
            lhs_contracting_dims: [2, 3].as_slice().into(),
            rhs_contracting_dims: [0, 1].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        };
        let d_strides = [
            1isize,
            n_chan as isize,
            dim_atom as isize,
            (dim_atom * n_chan) as isize,
        ];
        let p_strides = [
            1isize,
            n_proj_chunk as isize,
            (n_proj_chunk * n_spinor) as isize,
        ];
        for (local_atom, block) in blocks.iter().enumerate() {
            let start = local_atom * n_chan;
            dot_general(
                engine,
                &[n_chan, n_spinor, n_chan, n_spinor],
                &d_strides,
                0,
                block,
                &[n_chan, n_spinor, n_band],
                &p_strides,
                0,
                &p_buf[start..],
                &config,
                false,
                false,
                &[n_chan, n_spinor, n_band],
                &p_strides,
                0,
                &mut x_buf[start..],
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dot_general<T: Precision>(
    engine: &mut CpuEngine,
    lhs_shape: &[usize],
    lhs_strides: &[isize],
    lhs_offset: isize,
    lhs: &[Complex<T>],
    rhs_shape: &[usize],
    rhs_strides: &[isize],
    rhs_offset: isize,
    rhs: &[Complex<T>],
    config: &DotGeneralConfig,
    lhs_conj: bool,
    accumulate: bool,
    out_shape: &[usize],
    out_strides: &[isize],
    out_offset: isize,
    out: &mut [Complex<T>],
) -> Result<(), HpsiError> {
    let lhs_read = T::read_view(lhs_shape, lhs_strides, lhs_offset, lhs)?;
    let rhs_read = T::read_view(rhs_shape, rhs_strides, rhs_offset, rhs)?;
    let dtype = lhs_read.dtype();
    let mut accumulation = if accumulate {
        DotGeneralAccumulation::add_to(dtype)?
    } else {
        DotGeneralAccumulation::overwrite(dtype)?
    };
    accumulation.lhs_conj = lhs_conj;
    let out_write = T::write_view(out_shape, out_strides, out_offset, out)?;
    engine.dot_general_read_into_accum(lhs_read, rhs_read, config, accumulation, out_write)?;
    Ok(())
}
