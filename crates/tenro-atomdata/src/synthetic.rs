//! Synthetic [`Species`] built in code, without a dataset file.
//!
//! Level-1 tests use synthetic datasets with Gaussian radial functions. The
//! PAW models here use the radial functions, core densities, cutoff radius and
//! shape functions of `tools/check_paw_design.py` in the book at the commit in
//! `SPEC_VERSION` (`0deab0f02ca6e5bee86a3c7ac820f39708f6acc1`), so the same
//! numbers can be used as first tests of the Rust code. The script stores core
//! densities as the coefficient of `Y_00`; here they are converted to true
//! radial densities. Projectors are the duals of the smooth partial waves, so
//! the PAW duality relation holds by construction. The separate-convention
//! kinetic-energy differences are computed from the partial waves inside the
//! cutoff in the gradient form without the surface term (the toy waves of the
//! script are not matched at the cutoff); the zero potential is a fixture.
//!
//! # Examples
//!
//! ```
//! use tenro_atomdata::synthetic;
//!
//! let species = synthetic::paw_augmented().unwrap();
//! species.validate().unwrap();
//! assert_eq!(species.projectors.len(), 3);
//! ```

use std::f64::consts::PI;
use std::fmt;

use crate::radial_grid::{RadialGrid, RadialGridError};
use crate::species::{
    AtomicGuess, Augmentation, Channel, Convention, CoreDensity, DatasetKind, DeltaIjl,
    LocalPotential, Matrix, PartialWaves, Provenance, Species, SpeciesError, XcLabel,
};
use crate::spline::{CubicSpline, SplineError};
use crate::transform::{PairRadialFunction, allowed_pair_l};

/// Error returned while building a synthetic species.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::synthetic::SyntheticError;
///
/// let _ = std::mem::size_of::<SyntheticError>();
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum SyntheticError {
    /// Construction of the radial grid failed.
    Grid(RadialGridError),
    /// Construction of a radial spline failed.
    Spline(SplineError),
    /// The generated species failed [`Species::validate`].
    Species(SpeciesError),
}

impl fmt::Display for SyntheticError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Grid(error) => write!(formatter, "synthetic grid failed: {error}"),
            Self::Spline(error) => write!(formatter, "synthetic spline failed: {error}"),
            Self::Species(error) => write!(formatter, "synthetic species is invalid: {error}"),
        }
    }
}

impl std::error::Error for SyntheticError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Grid(error) => Some(error),
            Self::Spline(error) => Some(error),
            Self::Species(error) => Some(error),
        }
    }
}

impl From<RadialGridError> for SyntheticError {
    fn from(error: RadialGridError) -> Self {
        Self::Grid(error)
    }
}

impl From<SplineError> for SyntheticError {
    fn from(error: SplineError) -> Self {
        Self::Spline(error)
    }
}

impl From<SpeciesError> for SyntheticError {
    fn from(error: SpeciesError) -> Self {
        Self::Species(error)
    }
}

fn radial(grid: &RadialGrid, function: impl Fn(f64) -> f64) -> Vec<f64> {
    grid.r().iter().map(|&r| function(r)).collect()
}

/// A true radial Gaussian density `A exp(-alpha r^2)` whose integral
/// `int 4 pi r^2 n(r) dr` equals `z`.
fn normalized_density(grid: &RadialGrid, z: f64, alpha: f64) -> Result<Vec<f64>, SyntheticError> {
    let raw = radial(grid, |r| (-alpha * r * r).exp());
    let weighted: Vec<f64> = raw
        .iter()
        .zip(grid.r())
        .map(|(&value, &r)| value * r * r)
        .collect();
    let norm = 4.0 * PI * grid.integrate(&weighted)?;
    Ok(raw.into_iter().map(|value| z * value / norm).collect())
}

/// A finite local potential with the tail `-Z_v / r`.
fn local_potential(grid: &RadialGrid, z_valence: f64, softening: f64) -> Vec<f64> {
    radial(grid, |r| {
        -z_valence / (r * r + softening * softening).sqrt()
    })
}

fn gaussian_projector(grid: &RadialGrid, l: usize, alpha: f64) -> Vec<f64> {
    radial(grid, |r| r.powi(l as i32) * (-alpha * r * r).exp())
}

/// Norm-conserving species with two Gaussian projector channels and no core
/// density.
///
/// # Errors
///
/// Returns [`SyntheticError`] if the grid cannot be built or validation fails.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::DatasetKind;
/// use tenro_atomdata::synthetic;
///
/// let species = synthetic::norm_conserving().unwrap();
/// assert_eq!(species.kind, DatasetKind::NormConserving);
/// assert!(species.augmentation.is_none());
/// ```
pub fn norm_conserving() -> Result<Species, SyntheticError> {
    let grid = RadialGrid::linear(401, 0.0, 6.0)?;
    let z = 4.0;
    let projectors = vec![
        Channel {
            l: 0,
            j: None,
            radial: gaussian_projector(&grid, 0, 1.5),
        },
        Channel {
            l: 1,
            j: None,
            radial: gaussian_projector(&grid, 1, 1.0),
        },
    ];
    let d = [[-0.5, 0.0], [0.0, -0.25]];
    let d_ion = Matrix::from_fn(2, 2, |row, column| d[row][column]);
    let species = Species {
        kind: DatasetKind::NormConserving,
        local: LocalPotential {
            radial: local_potential(&grid, z, 0.5),
        },
        core: None,
        augmentation: None,
        paw: None,
        convention: Convention::Augmented,
        d_ion,
        z_valence: z,
        nuclear_charge: z,
        xc: XcLabel::LdaPw,
        atomic: AtomicGuess {
            density: normalized_density(&grid, z, 1.0)?,
            orbitals: Vec::new(),
        },
        provenance: Provenance::Synthetic {
            name: "norm-conserving".to_owned(),
        },
        grid,
        projectors,
    };
    species.validate()?;
    Ok(species)
}

/// Ultrasoft species without partial waves, with pairwise augmentation
/// functions and a smooth core density.
///
/// # Errors
///
/// Returns [`SyntheticError`] if the grid cannot be built or validation fails.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::{Augmentation, DatasetKind};
/// use tenro_atomdata::synthetic;
///
/// let species = synthetic::ultrasoft().unwrap();
/// assert_eq!(species.kind, DatasetKind::Ultrasoft);
/// assert!(matches!(species.augmentation, Some(Augmentation::Pairwise { .. })));
/// assert!(species.paw.is_none());
/// ```
pub fn ultrasoft() -> Result<Species, SyntheticError> {
    let grid = RadialGrid::linear(401, 0.0, 6.0)?;
    let z = 6.0;
    let projectors = vec![
        Channel {
            l: 0,
            j: None,
            radial: gaussian_projector(&grid, 0, 1.2),
        },
        Channel {
            l: 1,
            j: None,
            radial: gaussian_projector(&grid, 1, 0.8),
        },
    ];
    let pair =
        |channel_i: usize, channel_j: usize, l: usize, alpha: f64, scale: f64| PairRadialFunction {
            channel_i,
            channel_j,
            l,
            values: radial(&grid, |r| scale * r.powi(l as i32) * (-alpha * r * r).exp()),
        };
    let augmentation = Augmentation::Pairwise {
        cutoff_index: grid.len() - 1,
        q_ijl: vec![
            pair(0, 0, 0, 1.0, 1.0),
            pair(0, 1, 1, 1.1, 0.5),
            pair(1, 1, 0, 1.2, 0.4),
            pair(1, 1, 2, 1.2, 0.4),
        ],
    };
    let d = [[-0.4, 0.0], [0.0, -0.2]];
    let d_ion = Matrix::from_fn(2, 2, |row, column| d[row][column]);
    let species = Species {
        kind: DatasetKind::Ultrasoft,
        local: LocalPotential {
            radial: local_potential(&grid, z, 0.5),
        },
        core: Some(CoreDensity {
            smooth: radial(&grid, |r| 0.8 * (-2.0 * r * r).exp()),
            all_electron: None,
        }),
        augmentation: Some(augmentation),
        paw: None,
        convention: Convention::Augmented,
        d_ion,
        z_valence: z,
        nuclear_charge: z,
        xc: XcLabel::Pbe,
        atomic: AtomicGuess {
            density: normalized_density(&grid, z, 1.0)?,
            orbitals: Vec::new(),
        },
        provenance: Provenance::Synthetic {
            name: "ultrasoft".to_owned(),
        },
        grid,
        projectors,
    };
    species.validate()?;
    Ok(species)
}

const PAW_RC: f64 = 1.6;

struct PawModel {
    grid: RadialGrid,
    channel_l: Vec<usize>,
    all_electron: Vec<Vec<f64>>,
    smooth: Vec<Vec<f64>>,
    projectors: Vec<Channel>,
    core: CoreDensity,
}

fn paw_model() -> Result<PawModel, SyntheticError> {
    let grid = RadialGrid::linear(401, 0.0, PAW_RC)?;
    let channel_l = vec![0, 0, 1];
    let all_electron = vec![
        radial(&grid, |r| (-1.7 * r).exp()),
        radial(&grid, |r| (1.0 - r) * (-r).exp()),
        radial(&grid, |r| r * (-1.1 * r).exp()),
    ];
    let smooth = vec![
        radial(&grid, |r| (-0.6 * r * r).exp()),
        radial(&grid, |r| 0.3 - 0.2 * r * r),
        radial(&grid, |r| r * (-0.5 * r * r).exp()),
    ];

    // Projectors dual to the smooth partial waves within each l block:
    // <p_i | phi~_j> = delta_ij.
    let r_squared: Vec<f64> = grid.r().iter().map(|&r| r * r).collect();
    let weighted_integral = |a: &[f64], b: &[f64]| -> Result<f64, SyntheticError> {
        let values: Vec<f64> = a
            .iter()
            .zip(b)
            .zip(&r_squared)
            .map(|((&left, &right), &r2)| left * right * r2)
            .collect();
        Ok(grid.integrate(&values)?)
    };
    let g00 = weighted_integral(&smooth[0], &smooth[0])?;
    let g01 = weighted_integral(&smooth[0], &smooth[1])?;
    let g11 = weighted_integral(&smooth[1], &smooth[1])?;
    let g22 = weighted_integral(&smooth[2], &smooth[2])?;
    let det = g00 * g11 - g01 * g01;
    let combine = |a: f64, b: f64| -> Vec<f64> {
        (0..grid.len())
            .map(|index| (a * smooth[0][index] + b * smooth[1][index]) / det)
            .collect()
    };
    let projectors = vec![
        Channel {
            l: 0,
            j: None,
            radial: combine(g11, -g01),
        },
        Channel {
            l: 0,
            j: None,
            radial: combine(-g01, g00),
        },
        Channel {
            l: 1,
            j: None,
            radial: smooth[2].iter().map(|&value| value / g22).collect(),
        },
    ];
    let y00 = 1.0 / (4.0 * PI).sqrt();
    let core = CoreDensity {
        smooth: radial(&grid, |r| y00 * 0.7 * (-1.5 * r * r).exp()),
        all_electron: Some(radial(&grid, |r| y00 * 4.0 * (-3.0 * r).exp())),
    };
    Ok(PawModel {
        grid,
        channel_l,
        all_electron,
        smooth,
        projectors,
        core,
    })
}

fn pair_difference(model: &PawModel, channel_i: usize, channel_j: usize) -> Vec<f64> {
    (0..model.grid.len())
        .map(|index| {
            model.all_electron[channel_i][index] * model.all_electron[channel_j][index]
                - model.smooth[channel_i][index] * model.smooth[channel_j][index]
        })
        .collect()
}

fn shape_functions(
    grid: &RadialGrid,
    channel_l: &[usize],
) -> Result<Vec<Vec<f64>>, SyntheticError> {
    let r_values = grid.r();
    let l_max = 2 * channel_l.iter().copied().max().unwrap_or(0);
    let mut g_l = Vec::with_capacity(l_max + 1);
    for l in 0..=l_max {
        let raw: Vec<f64> = r_values
            .iter()
            .map(|&r| {
                if r < PAW_RC {
                    let t = r / PAW_RC;
                    r.powi(l as i32) * (1.0 - t * t).powi(3)
                } else {
                    0.0
                }
            })
            .collect();
        let weighted: Vec<f64> = raw
            .iter()
            .zip(r_values)
            .map(|(&value, &r)| value * r.powi((2 + l) as i32))
            .collect();
        let norm = grid.integrate(&weighted)?;
        g_l.push(raw.into_iter().map(|value| value / norm).collect());
    }
    Ok(g_l)
}

fn pair_moment(model: &PawModel, difference: &[f64], l: usize) -> Result<f64, SyntheticError> {
    let weighted: Vec<f64> = difference
        .iter()
        .zip(model.grid.r())
        .map(|(&value, &r)| value * r.powi((2 + l) as i32))
        .collect();
    Ok(model.grid.integrate(&weighted)?)
}

fn kinetic_difference_matrix(model: &PawModel) -> Result<Matrix, SyntheticError> {
    let derivatives = |waves: &[Vec<f64>]| -> Result<Vec<Vec<f64>>, SyntheticError> {
        waves
            .iter()
            .map(|values| {
                let spline = CubicSpline::new(&model.grid, values)?;
                model
                    .grid
                    .r()
                    .iter()
                    .map(|&r| Ok(spline.eval_deriv(r, 1)?))
                    .collect()
            })
            .collect()
    };
    let all_electron_derivatives = derivatives(&model.all_electron)?;
    let smooth_derivatives = derivatives(&model.smooth)?;
    let r_squared: Vec<f64> = model.grid.r().iter().map(|&r| r * r).collect();
    let ones = vec![1.0; model.grid.len()];
    let channels = model.channel_l.len();
    let mut entries = vec![vec![0.0; channels]; channels];
    for i in 0..channels {
        for j in 0..channels {
            if model.channel_l[i] != model.channel_l[j] {
                continue;
            }
            let l = model.channel_l[i];
            let integrate = |left: &[f64], right: &[f64], weight: &[f64]| {
                let values: Vec<f64> = left
                    .iter()
                    .zip(right)
                    .zip(weight)
                    .map(|((&a, &b), &w)| a * b * w)
                    .collect();
                model.grid.integrate(&values)
            };
            let gradient_ae = integrate(
                &all_electron_derivatives[i],
                &all_electron_derivatives[j],
                &r_squared,
            )?;
            let gradient_ps =
                integrate(&smooth_derivatives[i], &smooth_derivatives[j], &r_squared)?;
            let value_ae = integrate(&model.all_electron[i], &model.all_electron[j], &ones)?;
            let value_ps = integrate(&model.smooth[i], &model.smooth[j], &ones)?;
            entries[i][j] = 0.5 * (gradient_ae - gradient_ps)
                + 0.5 * (l * (l + 1)) as f64 * (value_ae - value_ps);
        }
    }
    Ok(Matrix::from_fn(channels, channels, |row, column| {
        entries[row][column]
    }))
}

fn paw_common(
    model: &PawModel,
    z: f64,
) -> Result<(f64, AtomicGuess, PartialWaves), SyntheticError> {
    let all_electron = model
        .core
        .all_electron
        .as_ref()
        .expect("the PAW model has an all-electron core");
    let core_charge: Vec<f64> = all_electron
        .iter()
        .zip(model.grid.r())
        .map(|(&density, &r)| 4.0 * PI * r * r * density)
        .collect();
    let n_core = model.grid.integrate(&core_charge)?;
    let z_valence = z - n_core;
    let atomic = AtomicGuess {
        density: normalized_density(&model.grid, z_valence, 3.0)?,
        orbitals: Vec::new(),
    };
    let partial_waves = PartialWaves {
        all_electron: model.all_electron.clone(),
        smooth: model.smooth.clone(),
        zero_potential: None,
        kinetic_differences: None,
        core_energy: Some(-1.5),
        reference_occupations: Some(vec![1.0, 0.5, 0.5]),
    };
    Ok((z_valence, atomic, partial_waves))
}

/// PAW species in the augmented (UPF) convention with pairwise augmentation
/// functions and a nonzero `D_ion`.
///
/// # Errors
///
/// Returns [`SyntheticError`] if the grid cannot be built or validation fails.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::{Augmentation, Convention, DatasetKind};
/// use tenro_atomdata::synthetic;
///
/// let species = synthetic::paw_augmented().unwrap();
/// assert_eq!(species.kind, DatasetKind::Paw);
/// assert_eq!(species.convention, Convention::Augmented);
/// assert!(matches!(species.augmentation, Some(Augmentation::Pairwise { .. })));
/// ```
pub fn paw_augmented() -> Result<Species, SyntheticError> {
    let model = paw_model()?;
    let z = 5.0;
    let (z_valence, atomic, partial_waves) = paw_common(&model, z)?;
    let g_l = shape_functions(&model.grid, &model.channel_l)?;
    let mut q_ijl = Vec::new();
    for channel_i in 0..model.channel_l.len() {
        for channel_j in channel_i..model.channel_l.len() {
            let difference = pair_difference(&model, channel_i, channel_j);
            for l in allowed_pair_l(model.channel_l[channel_i], model.channel_l[channel_j]) {
                let moment = pair_moment(&model, &difference, l)?;
                q_ijl.push(PairRadialFunction {
                    channel_i,
                    channel_j,
                    l,
                    values: g_l[l].iter().map(|&value| moment * value).collect(),
                });
            }
        }
    }
    let d = [[-0.5, 0.1, 0.0], [0.1, -0.3, 0.0], [0.0, 0.0, -0.2]];
    let d_ion = Matrix::from_fn(3, 3, |row, column| d[row][column]);
    let species = Species {
        kind: DatasetKind::Paw,
        local: LocalPotential {
            radial: local_potential(&model.grid, z_valence, 0.5),
        },
        core: Some(model.core.clone()),
        augmentation: Some(Augmentation::Pairwise {
            cutoff_index: model.grid.len() - 1,
            q_ijl,
        }),
        paw: Some(partial_waves),
        convention: Convention::Augmented,
        d_ion,
        z_valence,
        nuclear_charge: z,
        xc: XcLabel::Pbe,
        atomic,
        provenance: Provenance::Synthetic {
            name: "paw-augmented".to_owned(),
        },
        grid: model.grid,
        projectors: model.projectors,
    };
    species.validate()?;
    Ok(species)
}

/// PAW species in the separate convention with shape functions, a zero
/// potential and kinetic-energy differences.
///
/// # Errors
///
/// Returns [`SyntheticError`] if the grid cannot be built or validation fails.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::species::{Augmentation, Convention, DatasetKind};
/// use tenro_atomdata::synthetic;
///
/// let species = synthetic::paw_separate().unwrap();
/// assert_eq!(species.kind, DatasetKind::Paw);
/// assert_eq!(species.convention, Convention::Separate);
/// assert!(matches!(species.augmentation, Some(Augmentation::Shape { .. })));
/// ```
pub fn paw_separate() -> Result<Species, SyntheticError> {
    let model = paw_model()?;
    let z = 5.0;
    let (z_valence, atomic, mut partial_waves) = paw_common(&model, z)?;
    let g_l = shape_functions(&model.grid, &model.channel_l)?;
    let mut delta_ijl = Vec::new();
    for channel_i in 0..model.channel_l.len() {
        for channel_j in channel_i..model.channel_l.len() {
            let difference = pair_difference(&model, channel_i, channel_j);
            for l in allowed_pair_l(model.channel_l[channel_i], model.channel_l[channel_j]) {
                let value = pair_moment(&model, &difference, l)?;
                delta_ijl.push(DeltaIjl {
                    channel_i,
                    channel_j,
                    l,
                    value,
                });
            }
        }
    }
    partial_waves.zero_potential = Some(radial(&model.grid, |r| -2.0 * (-r * r).exp()));
    partial_waves.kinetic_differences = Some(kinetic_difference_matrix(&model)?);
    let species = Species {
        kind: DatasetKind::Paw,
        local: LocalPotential {
            radial: vec![0.0; model.grid.len()],
        },
        core: Some(model.core.clone()),
        augmentation: Some(Augmentation::Shape {
            cutoff_index: model.grid.len() - 1,
            g_l,
            delta_ijl,
        }),
        paw: Some(partial_waves),
        convention: Convention::Separate,
        d_ion: Matrix::zeros(3, 3),
        z_valence,
        nuclear_charge: z,
        xc: XcLabel::Pbe,
        atomic,
        provenance: Provenance::Synthetic {
            name: "paw-separate".to_owned(),
        },
        grid: model.grid,
        projectors: model.projectors,
    };
    species.validate()?;
    Ok(species)
}
