//! Maximally localized Wannier functions and Wannier90 files.
//!
//! The formulas and conventions follow the specification book at the commit
//! recorded in `SPEC_VERSION` (PAW part, *Wannier functions*, and LCAO part,
//! sections 1.1, 1.2 and 1.6). The Wannier90 file formats follow the
//! documented format of the Wannier90 user guide; no Wannier90 source code was
//! read.

mod dense;
pub mod disentangle;
mod error;
pub mod files;
pub mod interpolation;
pub mod localization;
pub mod shells;
pub mod spread;

pub use dense::ComplexMatrix;
pub use error::{ParseErrorKind, WannierError};

/// Result type of this crate.
pub type Result<T> = std::result::Result<T, WannierError>;
