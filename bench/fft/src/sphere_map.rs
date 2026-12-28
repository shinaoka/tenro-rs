//! Mapping between a stored sphere (full, or the half sphere of real-Γ
//! wavefunctions) and the full FFT box / active-stick geometry.

use std::collections::BTreeMap;

use num_complex::Complex64;

use crate::error::FftBenchError;
use crate::sphere::{GSphere, LineCounts, SkipMode, wrap_index};

/// Whether wavefunctions are stored on the full sphere or as a real-Γ half
/// sphere with two bands packed into one complex FFT lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WavefunctionMode {
    /// Full complex sphere, one band per FFT lane.
    Full,
    /// Real Γ mode: half sphere stored, two bands per complex FFT lane.
    RealGamma,
}

impl WavefunctionMode {
    /// Short label for reports and tables.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::RealGamma => "gamma-half",
        }
    }

    /// Number of complex FFT lanes needed for `n_bands` bands.
    pub const fn n_lanes(self, n_bands: usize) -> usize {
        match self {
            Self::Full => n_bands,
            Self::RealGamma => n_bands.div_ceil(2),
        }
    }
}

/// Geometry mapping each stored sphere coefficient to the full-box positions
/// of `+G` and its real-Γ partner `-G`.
#[derive(Clone, Debug)]
pub struct SphereMap {
    full: GSphere,
    stored: GSphere,
    mode: WavefunctionMode,
    plus_box: Vec<usize>,
    plus_stick: Vec<usize>,
    plus_i0: Vec<usize>,
    minus_box: Vec<Option<usize>>,
    minus_stick: Vec<Option<usize>>,
    minus_i0: Vec<Option<usize>>,
}

impl SphereMap {
    /// Build the map for a stored sphere. In [`WavefunctionMode::RealGamma`]
    /// the stored sphere must be the half sphere returned by
    /// [`GSphere::real_gamma_half`]; the full sphere is reconstructed from it.
    pub fn new(stored: GSphere, mode: WavefunctionMode) -> Result<Self, FftBenchError> {
        let full = match mode {
            WavefunctionMode::Full => stored.clone(),
            WavefunctionMode::RealGamma => stored.expand_real_gamma()?,
        };
        let [n0, n1, n2] = full.box_dims();

        // Map wrapped (i2, i1) to the full-sphere stick index.
        let mut stick_lookup: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for (s_idx, stick) in full.sticks().iter().enumerate() {
            stick_lookup.insert((stick.i2, stick.i1), s_idx);
        }

        let n_stored = stored.n_g();
        let mut plus_box = Vec::with_capacity(n_stored);
        let mut plus_stick = Vec::with_capacity(n_stored);
        let mut plus_i0 = Vec::with_capacity(n_stored);
        let mut minus_box = Vec::with_capacity(n_stored);
        let mut minus_stick = Vec::with_capacity(n_stored);
        let mut minus_i0 = Vec::with_capacity(n_stored);

        for (idx, &g) in stored.g_vecs().iter().enumerate() {
            let i1 = wrap_index(g[1], n1);
            let i2 = wrap_index(g[2], n2);
            let i0 = wrap_index(g[0], n0);
            let s_idx = *stick_lookup
                .get(&(i2, i1))
                .expect("stored G vector must belong to the full sphere");
            plus_box.push(stored.box_indices()[idx]);
            plus_stick.push(s_idx);
            plus_i0.push(i0);

            if mode == WavefunctionMode::RealGamma && g != [0, 0, 0] {
                let pi0 = wrap_index(-g[0], n0);
                let pi1 = wrap_index(-g[1], n1);
                let pi2 = wrap_index(-g[2], n2);
                let ps_idx = *stick_lookup
                    .get(&(pi2, pi1))
                    .expect("partner -G must belong to the full sphere");
                minus_box.push(Some((pi1 + n1 * pi2) * n0 + pi0));
                minus_stick.push(Some(ps_idx));
                minus_i0.push(Some(pi0));
            } else {
                minus_box.push(None);
                minus_stick.push(None);
                minus_i0.push(None);
            }
        }

        Ok(Self {
            full,
            stored,
            mode,
            plus_box,
            plus_stick,
            plus_i0,
            minus_box,
            minus_stick,
            minus_i0,
        })
    }

    /// Full sphere geometry (all active sticks and box indices).
    pub fn full(&self) -> &GSphere {
        &self.full
    }

    /// Stored sphere geometry (half sphere in real-Γ mode).
    pub fn stored(&self) -> &GSphere {
        &self.stored
    }

    /// Wavefunction storage mode.
    pub const fn mode(&self) -> WavefunctionMode {
        self.mode
    }

    /// True in real-Γ half-sphere mode.
    pub const fn is_real_gamma(&self) -> bool {
        matches!(self.mode, WavefunctionMode::RealGamma)
    }

    /// Exact 1D FFT line counts per axis for the full FFT geometry.
    pub fn line_counts(&self, skip_mode: SkipMode) -> LineCounts {
        self.full.line_counts(skip_mode)
    }

    /// Box position of `+G` for stored coefficient `idx`.
    pub fn plus_box(&self, idx: usize) -> usize {
        self.plus_box[idx]
    }

    /// Full-sphere stick index of `+G` for stored coefficient `idx`.
    pub fn plus_stick(&self, idx: usize) -> usize {
        self.plus_stick[idx]
    }

    /// Axis-0 box index of `+G` for stored coefficient `idx`.
    pub fn plus_i0(&self, idx: usize) -> usize {
        self.plus_i0[idx]
    }

    /// Box position of the partner `-G`, or `None` in full mode or at `G = 0`.
    pub fn minus_box(&self, idx: usize) -> Option<usize> {
        self.minus_box[idx]
    }

    /// Full-sphere stick index of the partner `-G`.
    pub fn minus_stick(&self, idx: usize) -> Option<usize> {
        self.minus_stick[idx]
    }

    /// Axis-0 box index of the partner `-G`.
    pub fn minus_i0(&self, idx: usize) -> Option<usize> {
        self.minus_i0[idx]
    }

    /// Pack one lane's stored coefficients for one `G` into the full-box
    /// coefficient(s) `(z_{+G}, z_{-G})`. In full mode `z_{-G}` is `None`.
    #[inline]
    pub fn pack_coeff(
        &self,
        c0: Complex64,
        c1: Option<Complex64>,
        is_origin: bool,
    ) -> (Complex64, Option<Complex64>) {
        match self.mode {
            WavefunctionMode::Full => (c0, None),
            WavefunctionMode::RealGamma => {
                let c1 = c1.unwrap_or(Complex64::new(0.0, 0.0));
                if is_origin {
                    (Complex64::new(c0.re, c1.re), None)
                } else {
                    let z_plus = c0 + Complex64::new(0.0, 1.0) * c1;
                    let z_minus = c0.conj() + Complex64::new(0.0, 1.0) * c1.conj();
                    (z_plus, Some(z_minus))
                }
            }
        }
    }

    /// Unpack one lane's full-box result(s) `(z_{+G}, z_{-G})` back into the
    /// stored coefficients `(c0, c1)`. `c1` is `None` in full mode or for an
    /// odd last band.
    #[inline]
    pub fn unpack_coeff(
        &self,
        z_plus: Complex64,
        z_minus: Option<Complex64>,
        is_origin: bool,
        has_second_band: bool,
    ) -> (Complex64, Option<Complex64>) {
        match self.mode {
            WavefunctionMode::Full => (z_plus, None),
            WavefunctionMode::RealGamma => {
                if is_origin {
                    let c0 = Complex64::new(z_plus.re, 0.0);
                    let c1 = has_second_band.then(|| Complex64::new(z_plus.im, 0.0));
                    (c0, c1)
                } else {
                    let z_minus = z_minus.unwrap_or(Complex64::new(0.0, 0.0));
                    let c0 = (z_plus + z_minus.conj()) * 0.5;
                    let c1 = has_second_band
                        .then(|| (z_plus - z_minus.conj()) * Complex64::new(0.0, -0.5));
                    (c0, c1)
                }
            }
        }
    }

    /// True when the stored coefficient `idx` is the origin `G = 0`.
    pub fn is_origin(&self, idx: usize) -> bool {
        self.stored.g_vecs()[idx] == [0, 0, 0]
    }
}
