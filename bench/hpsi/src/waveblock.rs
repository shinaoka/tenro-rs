//! Wavefunction block `[G, spinor, band]` in column-major layout.

use num_complex::Complex;

use crate::error::HpsiError;
use crate::geometry::{Geometry, SphereMode};
use crate::precision::Precision;

/// Wavefunction block with shape `[stored G, spinor, band]`, column-major.
#[derive(Clone, Debug)]
pub struct WaveBlock<T: Precision> {
    n_g: usize,
    n_spinor: usize,
    n_band: usize,
    data: Vec<Complex<T>>,
}

impl<T: Precision> WaveBlock<T> {
    /// Allocate a zero-filled block matching `geometry`.
    pub fn zeros(geometry: &Geometry) -> Self {
        let n_g = geometry.stored_n_g();
        let n_spinor = geometry.n_spinor();
        let n_band = geometry.n_band();
        Self {
            n_g,
            n_spinor,
            n_band,
            data: vec![Complex::new(T::zero(), T::zero()); n_g * n_spinor * n_band],
        }
    }

    /// Wrap an existing column-major buffer and validate its length.
    pub fn from_vec(geometry: &Geometry, data: Vec<Complex<T>>) -> Result<Self, HpsiError> {
        let expected = geometry.stored_n_g() * geometry.n_spinor() * geometry.n_band();
        if data.len() != expected {
            return Err(HpsiError::WavefunctionMismatch {
                context: "buffer length",
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            n_g: geometry.stored_n_g(),
            n_spinor: geometry.n_spinor(),
            n_band: geometry.n_band(),
            data,
        })
    }

    /// Deterministic synthetic block.
    ///
    /// In real Γ mode the `G = 0` coefficient is real and the other stored
    /// coefficients are arbitrary complex; the partner `-G` is reconstructed by
    /// conjugation, so the input must have a real `G = 0` coefficient. In the
    /// full-sphere mode all coefficients are arbitrary.
    pub fn synthetic(geometry: &Geometry, seed: u64) -> Self {
        let n_g = geometry.stored_n_g();
        let n_spinor = geometry.n_spinor();
        let n_band = geometry.n_band();
        let mut data = vec![Complex::new(T::zero(), T::zero()); n_g * n_spinor * n_band];
        let is_real_gamma = geometry.mode() == SphereMode::RealGamma;
        for band in 0..n_band {
            for spinor in 0..n_spinor {
                let key_band = spinor * n_band + band;
                for g in 0..n_g {
                    let g_vec = geometry.stored_g(g);
                    let raw = tenro_bench_fft::synthetic_coeff(g_vec, key_band, seed);
                    let value = if is_real_gamma && g_vec == [0, 0, 0] {
                        Complex::new(T::cast_from_f64(raw.re), T::zero())
                    } else {
                        Complex::new(T::cast_from_f64(raw.re), T::cast_from_f64(raw.im))
                    };
                    data[g + n_g * (spinor + n_spinor * band)] = value;
                }
            }
        }
        Self {
            n_g,
            n_spinor,
            n_band,
            data,
        }
    }

    /// Validate dimensions and length against `geometry`.
    ///
    /// This is the output check: the buffers may be reused from a previous
    /// application and carry rounding-level imaginary parts at `G = 0`.
    pub fn validate_for(&self, geometry: &Geometry) -> Result<(), HpsiError> {
        if self.n_g != geometry.stored_n_g() {
            return Err(HpsiError::WavefunctionMismatch {
                context: "G dimension",
                expected: geometry.stored_n_g(),
                actual: self.n_g,
            });
        }
        if self.n_spinor != geometry.n_spinor() {
            return Err(HpsiError::WavefunctionMismatch {
                context: "spinor dimension",
                expected: geometry.n_spinor(),
                actual: self.n_spinor,
            });
        }
        if self.n_band != geometry.n_band() {
            return Err(HpsiError::WavefunctionMismatch {
                context: "band dimension",
                expected: geometry.n_band(),
                actual: self.n_band,
            });
        }
        let expected = self.n_g * self.n_spinor * self.n_band;
        if self.data.len() != expected {
            return Err(HpsiError::WavefunctionMismatch {
                context: "buffer length",
                expected,
                actual: self.data.len(),
            });
        }
        Ok(())
    }

    /// Validate a wavefunction used as input to `H` and `S`.
    ///
    /// In real Γ mode the `G = 0` coefficient must be exactly real.
    pub fn validate_input_for(&self, geometry: &Geometry) -> Result<(), HpsiError> {
        self.validate_for(geometry)?;
        if geometry.mode() == SphereMode::RealGamma {
            let g0 = geometry
                .g0_stored()
                .ok_or(HpsiError::MissingPartner([0, 0, 0]))?;
            for band in 0..self.n_band {
                if self.data[g0 + self.n_g * band].im != T::zero() {
                    return Err(HpsiError::RealGammaRequiresReal {
                        context: "wavefunction G = 0 coefficient",
                    });
                }
            }
        }
        Ok(())
    }

    /// Number of stored G rows.
    pub const fn n_g(&self) -> usize {
        self.n_g
    }

    /// Spinor axis length.
    pub const fn n_spinor(&self) -> usize {
        self.n_spinor
    }

    /// Number of bands.
    pub const fn n_band(&self) -> usize {
        self.n_band
    }

    /// Flat column-major data `[n_g, n_spinor, n_band]`.
    pub fn data(&self) -> &[Complex<T>] {
        &self.data
    }

    /// Mutable flat column-major data.
    pub fn data_mut(&mut self) -> &mut [Complex<T>] {
        &mut self.data
    }

    /// Flat index of `(g, spinor, band)`.
    pub fn index(&self, g: usize, spinor: usize, band: usize) -> usize {
        g + self.n_g * (spinor + self.n_spinor * band)
    }
}
