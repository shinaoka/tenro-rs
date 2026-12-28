//! Occupations, chemical potential, and Anderson mixing.
//!
//! Step C1 provides the occupations, the entropy term and the chemical
//! potential. The conventions and the rules for the chemical potential are in
//! the specification book (commit in `SPEC_VERSION`), section "Eigensolver and
//! SCF", subsection "Occupations".

pub mod mixing;
pub mod occupations;

pub use mixing::{Anderson, MixReport, MixerState, MixingConfigError, MixingError, MixingSpace};
pub use occupations::{
    KsBands, LevelOccupations, Occupations, OccupationsError, OccupationsInput, Smearing, Warning,
    WeightedOccupations, occupations,
};
