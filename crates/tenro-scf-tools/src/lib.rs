//! Occupations, chemical potential, and Anderson mixing.

pub mod mixing;

pub use mixing::{Anderson, MixReport, MixerState, MixingConfigError, MixingError, MixingSpace};
