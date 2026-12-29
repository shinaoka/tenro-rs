//! UPF v2 reader for the internal dataset form.
//!
//! The conventions are those of `methods/paw/modules/datasets.md` in the
//! specification book at the commit in `SPEC_VERSION`
//! (`0deab0f02ca6e5bee86a3c7ac820f39708f6acc1`). The reader follows the file
//! format documented there and in the UPF 2.0.1 reference, and the handling of
//! `PP_BETA` cutoff indices and inconsistent `PP_NLCC` arrays of SIRIUS
//! `src/unit_cell/atom_type.cpp` at commit
//! `035af6f177f761aa2eb9fdb94b30921f9c0a6b2e` (BSD-3-Clause). No code was
//! copied.
//!
//! The crate `upf` 0.1.1 was evaluated on the test files and rejected: its
//! model only admits `PP_BETA.1..3` and `PP_CHI.1..3`, does not keep
//! `PP_OCCUPATIONS`, `PP_AE_NLCC`, `PP_Q`, `PP_QIJL` indices or the cutoff
//! indices, and its validation does not perform the dataset-kind checks.
//! This module therefore uses a small reader of its own without a new
//! dependency.
//!
//! UPF lengths are in bohr and energies in Ry. The reader converts energies to
//! Hartree and stores true radial functions (not multiplied by `r` or by
//! `4 pi r^2`).
//!
//! # Checks
//!
//! For every pair with equal `(l, j)` the integral of `Q^0_ij` must agree with
//! `PP_Q_ij` within
//! `1e-4 * max(|PP_Q_ij|, sqrt(|PP_Q_ii * PP_Q_jj|))`; when all three entries
//! are zero the integral itself must be at most `1e-4`. `PP_Q` is the analytic
//! normalization of the shape function while the tabulated `Q^0` is that shape
//! on a coarser radial grid, so their grid integrals differ by a small common
//! factor. The condition is unchanged when a projector is rescaled.
//!
//! The check of `PP_Q` against the partial-wave difference and every
//! `PP_QIJL` multipole check use the scale
//! `S = integral of r^(l+2) (|phi_i phi_j| + |phi~_i phi~_j|)` over the same
//! range as the residual (`l = 0` for `PP_Q`): the residual must be at most
//! `1e-4 * S`, or at most `1e-4` when `S` is zero. Both sides scale by the
//! product of the two channel normalizations, so the condition is unchanged
//! when projectors or partial waves are rescaled.

use std::borrow::Cow;
use std::f64::consts::PI;
use std::fmt;
use std::fs;
use std::path::Path;

use crate::radial_grid::{RadialGrid, RadialGridError};
use crate::species::{
    AtomicGuess, Augmentation, Channel, Convention, CoreDensity, DatasetKind, LocalPotential,
    Matrix, PartialWaves, Provenance, Species, SpeciesError, StartOrbital, XcLabel,
};
use crate::transform::{PairRadialFunction, allowed_pair_l};

/// Warning returned while reading a UPF file.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::upf::UpfWarning;
///
/// let warning = UpfWarning::IgnoredNlcc { element: "Si".to_owned() };
/// assert!(warning.to_string().contains("Si"));
/// ```
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum UpfWarning {
    /// `PP_NLCC` was nonzero although `core_correction` is off in the header;
    /// the flag wins and the array is ignored.
    IgnoredNlcc {
        /// Element symbol from `PP_HEADER`.
        element: String,
    },
    /// The local-potential tail residual
    /// `delta = |r V_loc + 2 Z_v|` in Ry*bohr is above `1e-6` and at most
    /// `1e-3` at the checked point (the first grid point `>= 8 bohr`, or the
    /// last point of a shorter grid). The file is still read; a residual
    /// above `1e-3` is an error.
    LocalPotentialTail {
        /// Name of the file the dataset was read from (`<memory>` for strings).
        file: String,
        /// Element symbol from `PP_HEADER`.
        element: String,
        /// `delta = |r V_loc + 2 Z_v|` in Ry*bohr.
        residual_ry_bohr: f64,
        /// Radius of the checked grid point in bohr.
        radius_bohr: f64,
    },
    /// The integrated `PP_RHOATOM` differs from `z_valence` by more than
    /// `1e-2`. `PP_RHOATOM` is only the start density: a grid truncated before
    /// the density tail (the SG15 ONCV grids end at 6.01 bohr and lose up to
    /// 0.11 electrons) or an ionic reference density
    /// (`Fe.pbe-sp-van_ak.UPF` integrates to 15.5 with `Z_v = 16`) cannot
    /// integrate to `Z_v`. The file is still read; this warning carries the
    /// integral, `Z_v`, the relative difference and the grid's `r_max` so a
    /// caller can decide whether the start density is adequate.
    ValenceChargeMismatch {
        /// Element symbol from `PP_HEADER`.
        element: String,
        /// Integral of `PP_RHOATOM`.
        integrated: f64,
        /// `z_valence` from `PP_HEADER`.
        z_valence: f64,
        /// `|integrated - z_valence| / z_valence` (zero when `z_valence` is
        /// zero).
        relative_difference: f64,
        /// Largest radius of the radial grid.
        r_max: f64,
    },
}

impl fmt::Display for UpfWarning {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IgnoredNlcc { element } => write!(
                formatter,
                "{element}: PP_NLCC is nonzero but core_correction is false; ignoring PP_NLCC"
            ),
            Self::LocalPotentialTail {
                file,
                element,
                residual_ry_bohr,
                radius_bohr,
            } => write!(
                formatter,
                "{file}: {element}: local potential tail residual |r V_loc + 2 Z_v| = {residual_ry_bohr:.3e} Ry*bohr at r = {radius_bohr:.3} bohr exceeds 1e-6"
            ),
            Self::ValenceChargeMismatch {
                element,
                integrated,
                z_valence,
                relative_difference,
                r_max,
            } => write!(
                formatter,
                "{element}: PP_RHOATOM integrates to {integrated:.6} but z_valence is {z_valence:.6} (relative difference {relative_difference:.3e}, r_max = {r_max:.3} bohr)"
            ),
        }
    }
}

/// An I/O failure together with its [`std::io::Error`] source.
///
/// The wrapper keeps [`UpfError`] cloneable and comparable while preserving
/// the original error for [`std::error::Error::source`].
#[derive(Debug)]
pub struct UpfIoError {
    kind: std::io::ErrorKind,
    message: String,
    source: std::io::Error,
}

impl UpfIoError {
    fn new(source: std::io::Error) -> Self {
        let kind = source.kind();
        let message = source.to_string();
        Self {
            kind,
            message,
            source,
        }
    }

    /// Kind of the underlying I/O error.
    pub fn kind(&self) -> std::io::ErrorKind {
        self.kind
    }

    /// Message of the underlying I/O error.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl Clone for UpfIoError {
    fn clone(&self) -> Self {
        Self {
            kind: self.kind,
            message: self.message.clone(),
            source: std::io::Error::new(self.kind, self.message.clone()),
        }
    }
}

impl PartialEq for UpfIoError {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind && self.message == other.message
    }
}

impl fmt::Display for UpfIoError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for UpfIoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// Typed error returned while reading a UPF v2 file.
///
/// Every error after the element symbol is known names the element.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::upf::{UpfError, from_str};
///
/// let error = from_str("<UPF version=\"2.0.1\"></UPF>").unwrap_err();
/// assert!(matches!(error, UpfError::MissingSection { .. }));
/// ```
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum UpfError {
    /// Reading the file failed.
    Io {
        /// Path that was read.
        path: String,
        /// Operating-system error.
        source: UpfIoError,
    },
    /// The file is not UPF v2 (for example UPF v1 or not a UPF file).
    UnsupportedVersion {
        /// Element symbol when known.
        element: String,
        /// Version string from the root element.
        version: String,
    },
    /// `PP_HEADER` has no element attribute or it is empty.
    MissingElement {
        /// Section where the element was expected.
        section: &'static str,
    },
    /// The element symbol is not in the periodic table.
    UnknownElement {
        /// Element symbol from the header.
        element: String,
    },
    /// A required section is absent.
    MissingSection {
        /// Element symbol.
        element: String,
        /// Missing section.
        section: String,
    },
    /// A required attribute is absent.
    MissingAttribute {
        /// Element symbol.
        element: String,
        /// Section or element name.
        section: String,
        /// Missing attribute.
        attribute: String,
    },
    /// An attribute has an invalid value.
    InvalidAttribute {
        /// Element symbol.
        element: String,
        /// Section or element name.
        section: String,
        /// Attribute name.
        attribute: String,
        /// Supplied value.
        value: String,
    },
    /// A numeric field contains a token that is not a finite number.
    InvalidNumber {
        /// Element symbol.
        element: String,
        /// Section or element name.
        section: String,
        /// Offending token.
        token: String,
    },
    /// An array does not have the required length.
    WrongLength {
        /// Element symbol.
        element: String,
        /// Section or element name.
        section: String,
        /// Required number of values.
        expected: usize,
        /// Supplied number of values.
        actual: usize,
    },
    /// A cutoff index is outside the radial grid.
    InvalidCutoff {
        /// Element symbol.
        element: String,
        /// Section or element name.
        section: String,
        /// Supplied index.
        index: usize,
        /// Number of grid points.
        grid_len: usize,
    },
    /// A numbered projector is absent.
    MissingProjector {
        /// Element symbol.
        element: String,
        /// One-based projector index.
        index: usize,
    },
    /// An allowed augmentation pair is absent.
    MissingAugmentation {
        /// Element symbol.
        element: String,
        /// One-based first channel.
        channel_i: usize,
        /// One-based second channel.
        channel_j: usize,
        /// Angular momentum of the missing function.
        l: usize,
    },
    /// A numbered start orbital is absent.
    MissingStartOrbital {
        /// Element symbol.
        element: String,
        /// One-based orbital index.
        index: usize,
    },
    /// The dataset kind is not supported by this reader.
    UnsupportedKind {
        /// Element symbol.
        element: String,
        /// Name of the kind.
        kind: String,
        /// Short explanation.
        detail: String,
    },
    /// Construction or integration of the radial grid failed.
    Grid {
        /// Element symbol.
        element: String,
        /// Grid error.
        source: RadialGridError,
    },
    /// The XML-like structure could not be parsed.
    Malformed {
        /// Element symbol when known.
        element: String,
        /// Description of the malformed structure.
        message: String,
    },
    /// A dataset-kind check failed.
    CheckFailed {
        /// Element symbol.
        element: String,
        /// Name of the check.
        check: &'static str,
        /// Observed residual or error.
        value: f64,
        /// Allowed tolerance.
        tolerance: f64,
    },
    /// The converted species failed [`Species::validate`].
    InvalidSpecies {
        /// Element symbol.
        element: String,
        /// Structural validation error.
        source: SpeciesError,
    },
}

impl fmt::Display for UpfError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(formatter, "{path}: {source}"),
            Self::UnsupportedVersion { element, version } => {
                write!(formatter, "{element}: unsupported UPF version `{version}`")
            }
            Self::MissingElement { section } => {
                write!(formatter, "{section} is missing the element attribute")
            }
            Self::UnknownElement { element } => {
                write!(formatter, "unknown element symbol `{element}`")
            }
            Self::MissingSection { element, section } => {
                write!(formatter, "{element}: missing section {section}")
            }
            Self::MissingAttribute {
                element,
                section,
                attribute,
            } => write!(
                formatter,
                "{element}: {section} is missing attribute {attribute}"
            ),
            Self::InvalidAttribute {
                element,
                section,
                attribute,
                value,
            } => write!(
                formatter,
                "{element}: {section} has invalid {attribute} = `{value}`"
            ),
            Self::InvalidNumber {
                element,
                section,
                token,
            } => write!(
                formatter,
                "{element}: {section} has invalid number `{token}`"
            ),
            Self::WrongLength {
                element,
                section,
                expected,
                actual,
            } => write!(
                formatter,
                "{element}: {section} has {actual} values, expected {expected}"
            ),
            Self::InvalidCutoff {
                element,
                section,
                index,
                grid_len,
            } => write!(
                formatter,
                "{element}: {section} cutoff index {index} is outside the {grid_len}-point grid"
            ),
            Self::MissingProjector { element, index } => {
                write!(formatter, "{element}: missing PP_BETA.{index}")
            }
            Self::MissingAugmentation {
                element,
                channel_i,
                channel_j,
                l,
            } => write!(
                formatter,
                "{element}: missing augmentation function for channels ({channel_i}, {channel_j}), l = {l}"
            ),
            Self::MissingStartOrbital { element, index } => {
                write!(formatter, "{element}: missing PP_CHI.{index}")
            }
            Self::UnsupportedKind {
                element,
                kind,
                detail,
            } => write!(
                formatter,
                "{element}: unsupported dataset kind {kind} ({detail})"
            ),
            Self::Grid { element, source } => {
                write!(formatter, "{element}: invalid radial grid: {source}")
            }
            Self::Malformed { element, message } => {
                write!(formatter, "{element}: malformed UPF: {message}")
            }
            Self::CheckFailed {
                element,
                check,
                value,
                tolerance,
            } => write!(
                formatter,
                "{element}: check `{check}` failed: {value:.3e} exceeds {tolerance:.3e}"
            ),
            Self::InvalidSpecies { element, source } => {
                write!(formatter, "{element}: invalid species: {source}")
            }
        }
    }
}

impl std::error::Error for UpfError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Grid { source, .. } => Some(source),
            Self::InvalidSpecies { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Reads a UPF v2 dataset from a string.
///
/// Warnings are discarded; use [`from_str_with_warnings`] to receive them.
///
/// # Errors
///
/// Returns [`UpfError`] for unsupported kinds, damaged files and failed
/// dataset-kind checks.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::upf::{UpfError, from_str};
///
/// let error = from_str("<not-upf/>").unwrap_err();
/// assert!(matches!(error, UpfError::UnsupportedVersion { .. }));
/// ```
pub fn from_str(text: &str) -> Result<Species, UpfError> {
    from_str_with_warnings(text).map(|(species, _)| species)
}

/// Reads a UPF v2 dataset from a string and returns warnings.
///
/// # Errors
///
/// Returns [`UpfError`] for unsupported kinds, damaged files and failed
/// dataset-kind checks.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::upf::from_str_with_warnings;
///
/// let error = from_str_with_warnings("<not-upf/>").unwrap_err();
/// assert!(error.to_string().contains("UPF"));
/// ```
pub fn from_str_with_warnings(text: &str) -> Result<(Species, Vec<UpfWarning>), UpfError> {
    parse_upf(text, "<memory>")
}

/// Reads a UPF v2 dataset from a file.
///
/// Warnings are discarded; use [`from_file_with_warnings`] to receive them.
///
/// # Errors
///
/// Returns [`UpfError::Io`] if the file cannot be read, or any error of
/// [`from_str`].
///
/// # Examples
///
/// ```
/// use tenro_atomdata::upf::{UpfError, from_file};
///
/// let error = from_file("this-file-does-not-exist.UPF").unwrap_err();
/// assert!(matches!(error, UpfError::Io { .. }));
/// ```
pub fn from_file(path: impl AsRef<Path>) -> Result<Species, UpfError> {
    from_file_with_warnings(path).map(|(species, _)| species)
}

/// Reads a UPF v2 dataset from a file and returns warnings.
///
/// # Errors
///
/// Returns [`UpfError::Io`] if the file cannot be read, or any error of
/// [`from_str_with_warnings`].
///
/// # Examples
///
/// ```
/// use tenro_atomdata::upf::{UpfError, from_file_with_warnings};
///
/// let error = from_file_with_warnings("this-file-does-not-exist.UPF").unwrap_err();
/// assert!(matches!(error, UpfError::Io { .. }));
/// ```
pub fn from_file_with_warnings(
    path: impl AsRef<Path>,
) -> Result<(Species, Vec<UpfWarning>), UpfError> {
    let path = path.as_ref();
    let text = fs::read_to_string(path).map_err(|error| UpfError::Io {
        path: path.display().to_string(),
        source: UpfIoError::new(error),
    })?;
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("")
        .to_owned();
    parse_upf(&text, &name)
}

struct Element<'a> {
    attrs: Vec<(String, String)>,
    body: &'a str,
}

impl Element<'_> {
    fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }
}

fn decode_entities(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(index) = rest.find('&') {
        output.push_str(&rest[..index]);
        rest = &rest[index..];
        let Some(end) = rest.find(';') else {
            output.push_str(rest);
            return output;
        };
        let entity = &rest[1..end];
        let replacement = match entity {
            "quot" => Some('"'),
            "apos" => Some('\''),
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            _ => None,
        };
        if let Some(character) = replacement {
            output.push(character);
        } else {
            output.push_str(&rest[..=end]);
        }
        rest = &rest[end + 1..];
    }
    output.push_str(rest);
    output
}

fn parse_attrs(slice: &str) -> Result<Vec<(String, String)>, String> {
    let bytes = slice.as_bytes();
    let mut attrs = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        while index < bytes.len() && bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        if index >= bytes.len() {
            break;
        }
        let name_start = index;
        while index < bytes.len() && !bytes[index].is_ascii_whitespace() && bytes[index] != b'=' {
            index += 1;
        }
        let name = &slice[name_start..index];
        if name.is_empty() {
            return Err("empty attribute name".to_owned());
        }
        while index < bytes.len() && bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        if index >= bytes.len() || bytes[index] != b'=' {
            return Err(format!("attribute {name} has no value"));
        }
        index += 1;
        while index < bytes.len() && bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        if index >= bytes.len() {
            return Err(format!("attribute {name} has no value"));
        }
        let quote = bytes[index];
        if quote != b'"' && quote != b'\'' {
            return Err(format!("attribute {name} is not quoted"));
        }
        index += 1;
        let value_start = index;
        while index < bytes.len() && bytes[index] != quote {
            index += 1;
        }
        if index >= bytes.len() {
            return Err(format!("attribute {name} has an unterminated quote"));
        }
        let value = &slice[value_start..index];
        index += 1;
        attrs.push((name.to_owned(), decode_entities(value)));
    }
    Ok(attrs)
}

fn tag_end(text: &str, start: usize) -> Result<usize, String> {
    let bytes = text.as_bytes();
    let mut quote = None;
    let mut index = start;
    while index < bytes.len() {
        let byte = bytes[index];
        if let Some(active) = quote {
            if byte == active {
                quote = None;
            }
        } else if byte == b'"' || byte == b'\'' {
            quote = Some(byte);
        } else if byte == b'>' {
            return Ok(index);
        }
        index += 1;
    }
    Err("unterminated opening tag".to_owned())
}

fn find_close(text: &str, tag: &str, from: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let needle = format!("</{tag}");
    let mut pos = from;
    while let Some(relative) = text[pos..].find(&needle) {
        let start = pos + relative;
        if text[start..].starts_with("<!--") {
            pos = start + 4;
            continue;
        }
        let after = start + needle.len();
        if after >= bytes.len() {
            return None;
        }
        let byte = bytes[after];
        if byte == b'>' || byte.is_ascii_whitespace() {
            let mut end = after;
            while end < bytes.len() && bytes[end].is_ascii_whitespace() {
                end += 1;
            }
            if end < bytes.len() && bytes[end] == b'>' {
                return Some(start);
            }
        }
        pos = start + 1;
    }
    None
}

fn find_element<'a>(text: &'a str, tag: &str) -> Result<Option<Element<'a>>, String> {
    let bytes = text.as_bytes();
    let mut pos = 0;
    while let Some(relative) = text[pos..].find('<') {
        let start = pos + relative;
        if text[start..].starts_with("<!--") {
            let Some(end) = text[start + 4..].find("-->") else {
                return Err("unterminated XML comment".to_owned());
            };
            pos = start + 4 + end + 3;
            continue;
        }
        if text[start..].starts_with("<![CDATA[") {
            let Some(end) = text[start + 9..].find("]]>") else {
                return Err("unterminated CDATA section".to_owned());
            };
            pos = start + 9 + end + 3;
            continue;
        }
        if text[start..].starts_with("</") || text[start..].starts_with("<?") {
            pos = start + 2;
            continue;
        }
        let name_start = start + 1;
        let mut name_end = name_start;
        while name_end < bytes.len()
            && !bytes[name_end].is_ascii_whitespace()
            && bytes[name_end] != b'>'
            && bytes[name_end] != b'/'
        {
            name_end += 1;
        }
        let name = &text[name_start..name_end];
        if name == tag {
            let open_end = tag_end(text, name_end)?;
            let mut attr_slice = &text[name_end..open_end];
            let trimmed = attr_slice.trim_end();
            let self_closing = trimmed.ends_with('/');
            if self_closing {
                attr_slice = trimmed[..trimmed.len() - 1].trim_end();
            }
            let attrs = parse_attrs(attr_slice)?;
            if self_closing {
                return Ok(Some(Element { attrs, body: "" }));
            }
            let body_start = open_end + 1;
            let Some(close_start) = find_close(text, tag, body_start) else {
                return Err(format!("missing closing tag </{tag}>"));
            };
            return Ok(Some(Element {
                attrs,
                body: &text[body_start..close_start],
            }));
        }
        pos = start + 1;
    }
    Ok(None)
}

fn required_element<'a>(text: &'a str, tag: &str, element: &str) -> Result<Element<'a>, UpfError> {
    match find_element(text, tag) {
        Ok(Some(found)) => Ok(found),
        Ok(None) => Err(UpfError::MissingSection {
            element: element.to_owned(),
            section: tag.to_owned(),
        }),
        Err(message) => Err(UpfError::Malformed {
            element: element.to_owned(),
            message,
        }),
    }
}

fn optional_element<'a>(
    text: &'a str,
    tag: &str,
    element: &str,
) -> Result<Option<Element<'a>>, UpfError> {
    match find_element(text, tag) {
        Ok(found) => Ok(found),
        Err(message) => Err(UpfError::Malformed {
            element: element.to_owned(),
            message,
        }),
    }
}

fn parse_number(token: &str, element: &str, section: &str) -> Result<f64, UpfError> {
    let normalized = token.replace(['D', 'd'], "E");
    match normalized.parse::<f64>() {
        Ok(value) if value.is_finite() => Ok(value),
        _ => Err(UpfError::InvalidNumber {
            element: element.to_owned(),
            section: section.to_owned(),
            token: token.to_owned(),
        }),
    }
}

fn strip_comments<'a>(
    text: &'a str,
    element: &str,
    section: &str,
) -> Result<Cow<'a, str>, UpfError> {
    if !text.contains("<!--") {
        return Ok(Cow::Borrowed(text));
    }
    let mut output = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<!--") {
        output.push_str(&rest[..start]);
        let after = &rest[start + 4..];
        let Some(end) = after.find("-->") else {
            return Err(UpfError::Malformed {
                element: element.to_owned(),
                message: format!("unterminated comment in {section}"),
            });
        };
        rest = &after[end + 3..];
    }
    output.push_str(rest);
    Ok(Cow::Owned(output))
}

fn parse_numbers(found: &Element<'_>, section: &str, element: &str) -> Result<Vec<f64>, UpfError> {
    let body = strip_comments(found.body, element, section)?;
    body.split_whitespace()
        .map(|token| parse_number(token, element, section))
        .collect()
}

fn parse_attr_f64(
    found: &Element<'_>,
    section: &str,
    attribute: &str,
    element: &str,
) -> Result<Option<f64>, UpfError> {
    match found.attr(attribute) {
        None => Ok(None),
        Some(value) => Ok(Some(parse_number(
            value.trim(),
            element,
            &format!("{section}@{attribute}"),
        )?)),
    }
}

fn required_attr_f64(
    found: &Element<'_>,
    section: &str,
    attribute: &str,
    element: &str,
) -> Result<f64, UpfError> {
    let Some(value) = found.attr(attribute) else {
        return Err(UpfError::MissingAttribute {
            element: element.to_owned(),
            section: section.to_owned(),
            attribute: attribute.to_owned(),
        });
    };
    parse_number(value.trim(), element, &format!("{section}@{attribute}"))
}

fn parse_attr_usize(
    found: &Element<'_>,
    section: &str,
    attribute: &str,
    element: &str,
) -> Result<Option<usize>, UpfError> {
    let Some(value) = found.attr(attribute) else {
        return Ok(None);
    };
    value
        .trim()
        .parse::<usize>()
        .map(Some)
        .map_err(|_| UpfError::InvalidAttribute {
            element: element.to_owned(),
            section: section.to_owned(),
            attribute: attribute.to_owned(),
            value: value.to_owned(),
        })
}

fn required_attr_usize(
    found: &Element<'_>,
    section: &str,
    attribute: &str,
    element: &str,
) -> Result<usize, UpfError> {
    match parse_attr_usize(found, section, attribute, element)? {
        Some(value) => Ok(value),
        None => Err(UpfError::MissingAttribute {
            element: element.to_owned(),
            section: section.to_owned(),
            attribute: attribute.to_owned(),
        }),
    }
}

fn parse_bool(
    found: &Element<'_>,
    section: &str,
    attribute: &str,
    element: &str,
    default: bool,
) -> Result<bool, UpfError> {
    let Some(value) = found.attr(attribute) else {
        return Ok(default);
    };
    let normalized = value.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "t" | "true" | ".t." | ".true." | "1" => Ok(true),
        "f" | "false" | ".f." | ".false." | "0" => Ok(false),
        _ => Err(UpfError::InvalidAttribute {
            element: element.to_owned(),
            section: section.to_owned(),
            attribute: attribute.to_owned(),
            value: value.to_owned(),
        }),
    }
}

fn required_attr_string(
    found: &Element<'_>,
    section: &str,
    attribute: &str,
    element: &str,
) -> Result<String, UpfError> {
    match found.attr(attribute) {
        Some(value) if !value.trim().is_empty() => Ok(value.trim().to_owned()),
        _ => Err(UpfError::MissingAttribute {
            element: element.to_owned(),
            section: section.to_owned(),
            attribute: attribute.to_owned(),
        }),
    }
}

const ELEMENTS: [&str; 118] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As",
    "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In",
    "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
    "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk",
    "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh",
    "Fl", "Mc", "Lv", "Ts", "Og",
];

fn atomic_number(symbol: &str) -> Option<f64> {
    ELEMENTS
        .iter()
        .position(|candidate| candidate.eq_ignore_ascii_case(symbol))
        .map(|index| (index + 1) as f64)
}

fn parse_xc_label(label: &str) -> XcLabel {
    let trimmed = label.trim();
    let upper = trimmed.to_ascii_uppercase();
    let tokens: Vec<&str> = upper.split_whitespace().collect();
    let compact = tokens.join(" ");
    if compact.contains("PBESOL") || compact.contains("PSOL") {
        return XcLabel::Pbesol;
    }
    if compact == "PBE"
        || tokens.contains(&"PBE")
        || (compact.contains("PBX") && compact.contains("PBC"))
    {
        return XcLabel::Pbe;
    }
    if compact.contains("BLYP") {
        return XcLabel::Blyp;
    }
    if compact == "PZ"
        || compact == "LDA"
        || compact == "LDA-PZ"
        || compact.contains(" PZ ")
        || compact.starts_with("PZ ")
        || compact.ends_with(" PZ")
    {
        return XcLabel::LdaPz;
    }
    if compact == "PW"
        || compact == "LDA-PW"
        || compact == "SLA-PW"
        || compact == "SLA PW NOGX NOGC"
        || compact.contains(" PW ") && compact.contains("NOGX")
    {
        return XcLabel::LdaPw;
    }
    XcLabel::Other(trimmed.to_owned())
}

struct Header {
    element: String,
    kind: DatasetKind,
    full_relativistic: bool,
    core_correction: bool,
    z_valence: f64,
    mesh_size: usize,
    number_of_proj: usize,
    number_of_wfc: usize,
    nuclear_charge: f64,
    xc: XcLabel,
}

fn parse_header(text: &str) -> Result<Header, UpfError> {
    let Some(header) = optional_element(text, "PP_HEADER", "<unknown>")? else {
        return Err(UpfError::MissingSection {
            element: "<unknown>".to_owned(),
            section: "PP_HEADER".to_owned(),
        });
    };
    let Some(element_value) = header.attr("element") else {
        return Err(UpfError::MissingElement {
            section: "PP_HEADER",
        });
    };
    let element = element_value.trim().to_owned();
    if element.is_empty() {
        return Err(UpfError::MissingElement {
            section: "PP_HEADER",
        });
    }
    let Some(nuclear_charge) = atomic_number(&element) else {
        return Err(UpfError::UnknownElement { element });
    };
    let pseudo_type =
        required_attr_string(&header, "PP_HEADER", "pseudo_type", &element)?.to_ascii_uppercase();
    let z_valence = required_attr_f64(&header, "PP_HEADER", "z_valence", &element)?;
    if z_valence < 0.0 {
        return Err(UpfError::InvalidAttribute {
            element,
            section: "PP_HEADER".to_owned(),
            attribute: "z_valence".to_owned(),
            value: z_valence.to_string(),
        });
    }
    let mesh_size = required_attr_usize(&header, "PP_HEADER", "mesh_size", &element)?;
    let number_of_proj = required_attr_usize(&header, "PP_HEADER", "number_of_proj", &element)?;
    let number_of_wfc = required_attr_usize(&header, "PP_HEADER", "number_of_wfc", &element)?;
    let is_ultrasoft = parse_bool(&header, "PP_HEADER", "is_ultrasoft", &element, false)?;
    let is_paw = parse_bool(&header, "PP_HEADER", "is_paw", &element, false)?;
    let is_coulomb = parse_bool(&header, "PP_HEADER", "is_coulomb", &element, false)?;
    let has_so = parse_bool(&header, "PP_HEADER", "has_so", &element, false)?;
    let has_gipaw = parse_bool(&header, "PP_HEADER", "has_gipaw", &element, false)?;
    let core_correction = parse_bool(&header, "PP_HEADER", "core_correction", &element, false)?;
    let relativistic = header
        .attr("relativistic")
        .map(|value| value.trim().to_ascii_lowercase())
        .unwrap_or_else(|| "scalar".to_owned());
    let functional = header.attr("functional").unwrap_or("").to_owned();

    if is_coulomb || pseudo_type == "1/R" || pseudo_type == "COULOMB" {
        return Err(UpfError::UnsupportedKind {
            element,
            kind: "Coulomb".to_owned(),
            detail: "bare Coulomb potential".to_owned(),
        });
    }
    if pseudo_type.contains("GIPAW")
        || (has_gipaw && !text.contains("<PP_LOCAL") && !text.contains("<PP_RHOATOM"))
    {
        return Err(UpfError::UnsupportedKind {
            element,
            kind: "GIPAW-only".to_owned(),
            detail: "no pseudopotential data, only GIPAW reconstruction data".to_owned(),
        });
    }
    let has_nonlocal = number_of_proj > 0 && matches!(find_element(text, "PP_BETA.1"), Ok(Some(_)));
    let has_semilocal = optional_element(text, "PP_SEMILOCAL", &element)?.is_some();
    if has_semilocal && !has_nonlocal {
        return Err(UpfError::UnsupportedKind {
            element,
            kind: "semilocal".to_owned(),
            detail: "PP_SEMILOCAL without projectors loses the nonlocal potential".to_owned(),
        });
    }
    let kind = if is_paw || pseudo_type == "PAW" {
        DatasetKind::Paw
    } else if is_ultrasoft || pseudo_type == "US" || pseudo_type == "USPP" {
        DatasetKind::Ultrasoft
    } else if pseudo_type == "NC" {
        DatasetKind::NormConserving
    } else if pseudo_type == "SL" {
        if !has_nonlocal {
            return Err(UpfError::UnsupportedKind {
                element,
                kind: "semilocal".to_owned(),
                detail: "norm-conserving potential without the nonlocal Kleinman-Bylander form"
                    .to_owned(),
            });
        }
        DatasetKind::NormConserving
    } else {
        return Err(UpfError::UnsupportedKind {
            element,
            kind: pseudo_type,
            detail: "unknown pseudo_type in PP_HEADER".to_owned(),
        });
    };
    let full_relativistic = has_so || relativistic == "full";
    Ok(Header {
        element,
        kind,
        full_relativistic,
        core_correction,
        z_valence,
        mesh_size,
        number_of_proj,
        number_of_wfc,
        nuclear_charge,
        xc: parse_xc_label(&functional),
    })
}

fn divide_by_power_of_r(
    values: &[f64],
    grid: &RadialGrid,
    power: i32,
    angular_l: usize,
    section: &str,
    element: &str,
) -> Result<Vec<f64>, UpfError> {
    let radii = grid.r();
    let first_positive = radii.iter().position(|&radius| radius > 0.0);
    let second_positive = first_positive.and_then(|first| {
        radii[first + 1..]
            .iter()
            .position(|&radius| radius > 0.0)
            .map(|offset| first + 1 + offset)
    });
    let origin_limit = if angular_l > 0 {
        0.0
    } else if let (Some(first), Some(second)) = (first_positive, second_positive) {
        let first_radius = radii[first];
        let second_radius = radii[second];
        let first_value = values[first] / first_radius.powi(power);
        let second_value = values[second] / second_radius.powi(power);
        (first_value * second_radius - second_value * first_radius) / (second_radius - first_radius)
    } else if let Some(first) = first_positive {
        values[first] / radii[first].powi(power)
    } else {
        return Err(UpfError::Malformed {
            element: element.to_owned(),
            message: format!("{section}: grid has no positive radius"),
        });
    };
    let mut result = vec![0.0; values.len()];
    for (index, (&value, &radius)) in values.iter().zip(radii).enumerate() {
        result[index] = if radius > 0.0 {
            value / radius.powi(power)
        } else {
            origin_limit
        };
        if !result[index].is_finite() {
            return Err(UpfError::InvalidNumber {
                element: element.to_owned(),
                section: section.to_owned(),
                token: value.to_string(),
            });
        }
    }
    Ok(result)
}

fn channel_block_key(channel: &Channel) -> (usize, Option<u64>) {
    (channel.l, channel.j.map(f64::to_bits))
}

struct PolynomialCoefficients {
    rinner: Vec<f64>,
    coefficients: Vec<f64>,
    nbf: usize,
    nqlc: usize,
    nqf: usize,
}

impl PolynomialCoefficients {
    fn weighted_value(&self, channel_i: usize, channel_j: usize, l: usize, radius: f64) -> f64 {
        let full_layout = self.coefficients.len() == self.nbf * self.nbf * self.nqlc * self.nqf;
        let pair_index = if full_layout {
            channel_i * self.nbf + channel_j
        } else {
            let (i, j) = if channel_i <= channel_j {
                (channel_i, channel_j)
            } else {
                (channel_j, channel_i)
            };
            i * self.nbf - i * (i + 1) / 2 + j
        };
        let offset = (pair_index * self.nqlc + l) * self.nqf;
        let mut sum = 0.0;
        for k in 0..self.nqf {
            let exponent = (2 * (k + 1) + l) as i32;
            sum += self.coefficients[offset + k] * radius.powi(exponent);
        }
        sum
    }
}

fn parse_polynomial_coefficients(
    aug_body: &str,
    element: &str,
    nbf: usize,
    nqf: usize,
    nqlc: usize,
) -> Result<Option<PolynomialCoefficients>, UpfError> {
    if nqf == 0 {
        return Ok(None);
    }
    if nqlc == 0 {
        return Err(UpfError::InvalidAttribute {
            element: element.to_owned(),
            section: "PP_AUGMENTATION".to_owned(),
            attribute: "nqlc".to_owned(),
            value: "0".to_owned(),
        });
    }
    let Some(rinner_el) = optional_element(aug_body, "PP_RINNER", element)? else {
        return Err(UpfError::MissingSection {
            element: element.to_owned(),
            section: "PP_AUGMENTATION/PP_RINNER".to_owned(),
        });
    };
    let coef_el = match optional_element(aug_body, "PP_QFCOEF", element)? {
        Some(found) => found,
        None => optional_element(aug_body, "PP_QFCOEFF", element)?.ok_or_else(|| {
            UpfError::MissingSection {
                element: element.to_owned(),
                section: "PP_AUGMENTATION/PP_QFCOEF".to_owned(),
            }
        })?,
    };
    let rinner_raw = parse_numbers(&rinner_el, "PP_RINNER", element)?;
    let rinner = if rinner_raw.len() == 2 * nqlc {
        let (pairs, _) = rinner_raw.as_chunks::<2>();
        if pairs
            .iter()
            .enumerate()
            .all(|(index, pair)| (pair[0] - (index + 1) as f64).abs() < 1e-9)
        {
            pairs.iter().map(|pair| pair[1]).collect()
        } else {
            rinner_raw
        }
    } else {
        rinner_raw
    };
    if rinner.len() < nqlc {
        return Err(UpfError::WrongLength {
            element: element.to_owned(),
            section: "PP_RINNER".to_owned(),
            expected: nqlc,
            actual: rinner.len(),
        });
    }
    let coefficients = parse_numbers(&coef_el, "PP_QFCOEF", element)?;
    let pairs = nbf * (nbf + 1) / 2;
    let expected_triangular = pairs * nqlc * nqf;
    let expected_full = nbf * nbf * nqlc * nqf;
    if coefficients.len() != expected_triangular && coefficients.len() != expected_full {
        return Err(UpfError::WrongLength {
            element: element.to_owned(),
            section: "PP_QFCOEF".to_owned(),
            expected: expected_triangular,
            actual: coefficients.len(),
        });
    }
    Ok(Some(PolynomialCoefficients {
        rinner,
        coefficients,
        nbf,
        nqlc,
        nqf,
    }))
}

fn check_failed(element: &str, check: &'static str, value: f64, tolerance: f64) -> UpfError {
    UpfError::CheckFailed {
        element: element.to_owned(),
        check,
        value: value.abs(),
        tolerance,
    }
}

fn partial_wave_scale(
    species: &Species,
    waves: &PartialWaves,
    i: usize,
    j: usize,
    l: usize,
    count: usize,
) -> f64 {
    let radii = species.grid.r();
    let values: Vec<f64> = radii
        .iter()
        .enumerate()
        .map(|(index, &radius)| {
            radius.powi((l + 2) as i32)
                * ((waves.all_electron[i][index] * waves.all_electron[j][index]).abs()
                    + (waves.smooth[i][index] * waves.smooth[j][index]).abs())
        })
        .collect();
    species.grid.integrate_prefix(&values, count)
}

fn run_checks(
    species: &Species,
    pp_q: Option<&[f64]>,
    projector_cutoffs: &[usize],
    element: &str,
) -> Result<(), UpfError> {
    let channels = species.projectors.len();
    if let Some(pp_q) = pp_q {
        let Some(Augmentation::Pairwise { q_ijl, .. }) = &species.augmentation else {
            return Err(UpfError::Malformed {
                element: element.to_owned(),
                message: "PP_Q is present without pairwise augmentation".to_owned(),
            });
        };
        for i in 0..channels {
            for j in i..channels {
                if channel_block_key(&species.projectors[i])
                    != channel_block_key(&species.projectors[j])
                {
                    continue;
                }
                let Some(function) = q_ijl.iter().find(|function| {
                    let (ci, cj) = if function.channel_i <= function.channel_j {
                        (function.channel_i, function.channel_j)
                    } else {
                        (function.channel_j, function.channel_i)
                    };
                    ci == i && cj == j && function.l == 0
                }) else {
                    return Err(UpfError::MissingAugmentation {
                        element: element.to_owned(),
                        channel_i: i + 1,
                        channel_j: j + 1,
                        l: 0,
                    });
                };
                let weighted: Vec<f64> = function
                    .values
                    .iter()
                    .zip(species.grid.r())
                    .map(|(&value, &radius)| value * radius * radius)
                    .collect();
                let integral =
                    species
                        .grid
                        .integrate(&weighted)
                        .map_err(|error| UpfError::Grid {
                            element: element.to_owned(),
                            source: error,
                        })?;
                let expected = pp_q[i * channels + j];
                let diagonal_i = pp_q[i * channels + i];
                let diagonal_j = pp_q[j * channels + j];
                let residual = (integral - expected).abs();
                let scale = expected.abs().max((diagonal_i * diagonal_j).abs().sqrt());
                let tolerance = if expected == 0.0 && diagonal_i == 0.0 && diagonal_j == 0.0 {
                    1e-4
                } else {
                    1e-4 * scale
                };
                if residual > tolerance {
                    return Err(check_failed(
                        element,
                        "integral of Q^0 against PP_Q",
                        residual,
                        tolerance,
                    ));
                }
            }
        }
    }

    if species.kind == DatasetKind::Paw {
        let Some(waves) = &species.paw else {
            return Err(UpfError::Malformed {
                element: element.to_owned(),
                message: "PAW species without partial waves".to_owned(),
            });
        };
        let Some(pp_q) = pp_q else {
            return Err(UpfError::MissingSection {
                element: element.to_owned(),
                section: "PP_Q".to_owned(),
            });
        };
        let Some(Augmentation::Pairwise {
            cutoff_index,
            q_ijl,
        }) = &species.augmentation
        else {
            return Err(UpfError::Malformed {
                element: element.to_owned(),
                message: "PAW species without pairwise augmentation".to_owned(),
            });
        };
        let cutoff_count = cutoff_index + 1;
        let radii = species.grid.r();

        for i in 0..channels {
            for j in 0..channels {
                if channel_block_key(&species.projectors[i])
                    != channel_block_key(&species.projectors[j])
                {
                    continue;
                }
                let values: Vec<f64> = radii
                    .iter()
                    .enumerate()
                    .map(|(index, &radius)| {
                        radius
                            * radius
                            * species.projectors[i].radial[index]
                            * waves.smooth[j][index]
                    })
                    .collect();
                let count = projector_cutoffs
                    .get(i)
                    .copied()
                    .unwrap_or(species.grid.len());
                let integral = species.grid.integrate_prefix(&values, count);
                let expected = if i == j { 1.0 } else { 0.0 };
                let residual = (integral - expected).abs();
                if residual > 1e-3 {
                    return Err(check_failed(element, "projector duality", residual, 1e-3));
                }
            }
        }

        for i in 0..channels {
            for j in i..channels {
                if channel_block_key(&species.projectors[i])
                    != channel_block_key(&species.projectors[j])
                {
                    continue;
                }
                let values: Vec<f64> = radii
                    .iter()
                    .enumerate()
                    .map(|(index, &radius)| {
                        radius
                            * radius
                            * (waves.all_electron[i][index] * waves.all_electron[j][index]
                                - waves.smooth[i][index] * waves.smooth[j][index])
                    })
                    .collect();
                let integral = species.grid.integrate_prefix(&values, cutoff_count);
                let expected = pp_q[i * channels + j];
                let residual = (integral - expected).abs();
                let scale = partial_wave_scale(species, waves, i, j, 0, cutoff_count);
                let tolerance = if scale == 0.0 { 1e-4 } else { 1e-4 * scale };
                if residual > tolerance {
                    return Err(check_failed(
                        element,
                        "PP_Q against partial-wave difference",
                        residual,
                        tolerance,
                    ));
                }
            }
        }

        for function in q_ijl {
            let (i, j) = if function.channel_i <= function.channel_j {
                (function.channel_i, function.channel_j)
            } else {
                (function.channel_j, function.channel_i)
            };
            if i >= channels || j >= channels {
                continue;
            }
            let values: Vec<f64> = radii
                .iter()
                .enumerate()
                .map(|(index, &radius)| {
                    radius.powi((function.l + 2) as i32)
                        * (function.values[index]
                            - waves.all_electron[i][index] * waves.all_electron[j][index]
                            + waves.smooth[i][index] * waves.smooth[j][index])
                })
                .collect();
            let integral = species.grid.integrate_prefix(&values, cutoff_count);
            let residual = integral.abs();
            let scale = partial_wave_scale(species, waves, i, j, function.l, cutoff_count);
            let tolerance = if scale == 0.0 { 1e-4 } else { 1e-4 * scale };
            if residual > tolerance {
                return Err(check_failed(
                    element,
                    "PP_QIJL multipole against partial-wave difference",
                    residual,
                    tolerance,
                ));
            }
        }
    }
    Ok(())
}

fn parse_upf(text: &str, name: &str) -> Result<(Species, Vec<UpfWarning>), UpfError> {
    let root = match find_element(text, "UPF") {
        Ok(found) => found,
        Err(message) => {
            return Err(UpfError::Malformed {
                element: "<unknown>".to_owned(),
                message,
            });
        }
    };
    let Some(root) = root else {
        return Err(UpfError::UnsupportedVersion {
            element: "<unknown>".to_owned(),
            version: "not a UPF v2 document".to_owned(),
        });
    };
    let version = root
        .attr("version")
        .map(str::trim)
        .unwrap_or("unknown")
        .to_owned();
    let header = parse_header(text)?;
    let element = header.element.clone();
    if !version.starts_with("2.") {
        return Err(UpfError::UnsupportedVersion { element, version });
    }

    let mesh_el = required_element(text, "PP_MESH", &element)?;
    let r_el = required_element(mesh_el.body, "PP_R", &element)?;
    let rab_el = required_element(mesh_el.body, "PP_RAB", &element)?;
    let r_values = parse_numbers(&r_el, "PP_R", &element)?;
    let rab_values = parse_numbers(&rab_el, "PP_RAB", &element)?;
    if r_values.len() != header.mesh_size {
        return Err(UpfError::WrongLength {
            element,
            section: "PP_R".to_owned(),
            expected: header.mesh_size,
            actual: r_values.len(),
        });
    }
    if rab_values.len() != header.mesh_size {
        return Err(UpfError::WrongLength {
            element,
            section: "PP_RAB".to_owned(),
            expected: header.mesh_size,
            actual: rab_values.len(),
        });
    }
    let grid = RadialGrid::new(r_values, rab_values).map_err(|error| UpfError::Grid {
        element: element.clone(),
        source: error,
    })?;

    let local_el = required_element(text, "PP_LOCAL", &element)?;
    let local_raw = parse_numbers(&local_el, "PP_LOCAL", &element)?;
    if local_raw.len() != header.mesh_size {
        return Err(UpfError::WrongLength {
            element,
            section: "PP_LOCAL".to_owned(),
            expected: header.mesh_size,
            actual: local_raw.len(),
        });
    }
    let local_radial: Vec<f64> = local_raw.iter().map(|&value| 0.5 * value).collect();
    let last = grid.len() - 1;
    let mut warnings = Vec::new();
    // Local-potential tail: delta = |r V_loc + 2 Z_v| in Ry*bohr, evaluated at
    // the first grid point >= 8 bohr, or at the last point when the grid ends
    // earlier. Above 1e-3 is an error; above 1e-6 is a warning carrying delta;
    // otherwise the tail is accepted (ab-initio-common-rust-substrate#23).
    let tail_index = grid
        .r()
        .iter()
        .position(|&radius| radius >= 8.0)
        .unwrap_or(last);
    let tail_residual_ry_bohr =
        2.0 * (grid.r()[tail_index] * local_radial[tail_index] + header.z_valence);
    let tail_magnitude = tail_residual_ry_bohr.abs();
    if tail_magnitude > 1e-3 {
        return Err(check_failed(
            &element,
            "local potential tail",
            tail_magnitude,
            1e-3,
        ));
    }
    if tail_magnitude > 1e-6 {
        warnings.push(UpfWarning::LocalPotentialTail {
            file: name.to_owned(),
            element: element.clone(),
            residual_ry_bohr: tail_magnitude,
            radius_bohr: grid.r()[tail_index],
        });
    }

    let rho_el = required_element(text, "PP_RHOATOM", &element)?;
    let rho_raw = parse_numbers(&rho_el, "PP_RHOATOM", &element)?;
    if rho_raw.len() != header.mesh_size {
        return Err(UpfError::WrongLength {
            element,
            section: "PP_RHOATOM".to_owned(),
            expected: header.mesh_size,
            actual: rho_raw.len(),
        });
    }
    let charge = grid.integrate(&rho_raw).map_err(|error| UpfError::Grid {
        element: element.clone(),
        source: error,
    })?;
    // A deviation above 1e-2 is a warning rather than an error: PP_RHOATOM is
    // only a start density, and a truncated grid cannot integrate to Z_v
    // (SG15 ONCV stops at 6.01 bohr and loses up to 0.11 electrons); ionic
    // reference densities such as Fe.pbe-sp-van_ak integrate to 15.5 with
    // Z_v = 16. The warning carries the integral, Z_v, relative difference and
    // r_max so a caller can reject it if a neutral start density is required.
    let relative_difference = if header.z_valence > 0.0 {
        (charge - header.z_valence).abs() / header.z_valence
    } else {
        0.0
    };
    if (charge - header.z_valence).abs() > 1e-2 {
        warnings.push(UpfWarning::ValenceChargeMismatch {
            element: element.clone(),
            integrated: charge,
            z_valence: header.z_valence,
            relative_difference,
            r_max: grid.last(),
        });
    }
    let density_scaled: Vec<f64> = rho_raw.iter().map(|&value| value / (4.0 * PI)).collect();
    let density_radial =
        divide_by_power_of_r(&density_scaled, &grid, 2, 0, "PP_RHOATOM", &element)?;

    let nlcc_present = optional_element(text, "PP_NLCC", &element)?;
    let mut smooth_core = None;
    if let Some(nlcc_el) = &nlcc_present {
        let nlcc = parse_numbers(nlcc_el, "PP_NLCC", &element)?;
        if header.core_correction {
            if nlcc.len() != header.mesh_size {
                return Err(UpfError::WrongLength {
                    element,
                    section: "PP_NLCC".to_owned(),
                    expected: header.mesh_size,
                    actual: nlcc.len(),
                });
            }
            smooth_core = Some(nlcc);
        } else if nlcc.iter().any(|&value| value != 0.0) {
            warnings.push(UpfWarning::IgnoredNlcc {
                element: element.clone(),
            });
        }
    } else if header.core_correction {
        return Err(UpfError::MissingSection {
            element,
            section: "PP_NLCC".to_owned(),
        });
    }

    let nonlocal = optional_element(text, "PP_NONLOCAL", &element)?;
    if header.number_of_proj > 0 && nonlocal.is_none() {
        return Err(UpfError::MissingSection {
            element: element.clone(),
            section: "PP_NONLOCAL".to_owned(),
        });
    }
    let nonlocal_body = nonlocal.as_ref().map(|found| found.body).unwrap_or("");
    let spin_orbit = if header.full_relativistic {
        Some(required_element(text, "PP_SPIN_ORB", &element)?)
    } else {
        None
    };
    let mut projectors = Vec::with_capacity(header.number_of_proj);
    let mut projector_cutoffs = Vec::with_capacity(header.number_of_proj);
    for index in 0..header.number_of_proj {
        let section = format!("PP_BETA.{}", index + 1);
        let beta_el = optional_element(nonlocal_body, &section, &element)?.ok_or_else(|| {
            UpfError::MissingProjector {
                element: element.clone(),
                index: index + 1,
            }
        })?;
        let l = required_attr_usize(&beta_el, &section, "angular_momentum", &element)?;
        let raw_beta = parse_numbers(&beta_el, &section, &element)?;
        if raw_beta.len() != header.mesh_size {
            return Err(UpfError::WrongLength {
                element,
                section,
                expected: header.mesh_size,
                actual: raw_beta.len(),
            });
        }
        let declared_cutoff =
            parse_attr_usize(&beta_el, &section, "cutoff_radius_index", &element)?.unwrap_or(0);
        let cutoff = if declared_cutoff > 0 {
            if declared_cutoff > header.mesh_size {
                return Err(UpfError::InvalidCutoff {
                    element,
                    section,
                    index: declared_cutoff,
                    grid_len: header.mesh_size,
                });
            }
            declared_cutoff
        } else {
            let mut last_nonzero = 0;
            for (value_index, &value) in raw_beta.iter().enumerate().rev() {
                if value.abs() > 1e-80 {
                    last_nonzero = value_index + 1;
                    break;
                }
            }
            if last_nonzero == 0 {
                raw_beta.len()
            } else {
                last_nonzero
            }
        };
        let mut truncated = vec![0.0; header.mesh_size];
        truncated[..cutoff].copy_from_slice(&raw_beta[..cutoff]);
        let radial = divide_by_power_of_r(&truncated, &grid, 1, l, &section, &element)?;
        projector_cutoffs.push(cutoff);
        let j = if let Some(spin) = &spin_orbit {
            let beta_section = format!("PP_RELBETA.{}", index + 1);
            let rel_el =
                optional_element(spin.body, &beta_section, &element)?.ok_or_else(|| {
                    UpfError::MissingSection {
                        element: element.clone(),
                        section: beta_section.clone(),
                    }
                })?;
            if let Some(declared_index) =
                parse_attr_usize(&rel_el, &beta_section, "index", &element)?
                && declared_index != index + 1
            {
                return Err(UpfError::InvalidAttribute {
                    element: element.clone(),
                    section: beta_section.clone(),
                    attribute: "index".to_owned(),
                    value: declared_index.to_string(),
                });
            }
            if let Some(declared_l) = parse_attr_usize(&rel_el, &beta_section, "lll", &element)?
                && declared_l != l
            {
                return Err(UpfError::InvalidAttribute {
                    element: element.clone(),
                    section: beta_section.clone(),
                    attribute: "lll".to_owned(),
                    value: declared_l.to_string(),
                });
            }
            Some(required_attr_f64(&rel_el, &beta_section, "jjj", &element)?)
        } else {
            None
        };
        projectors.push(Channel { l, j, radial });
    }

    let channels = projectors.len();
    let d_ion = if channels == 0 {
        Matrix::zeros(0, 0)
    } else {
        let dij_el = required_element(nonlocal_body, "PP_DIJ", &element)?;
        let raw_dij = parse_numbers(&dij_el, "PP_DIJ", &element)?;
        if raw_dij.len() != channels * channels {
            return Err(UpfError::WrongLength {
                element,
                section: "PP_DIJ".to_owned(),
                expected: channels * channels,
                actual: raw_dij.len(),
            });
        }
        let mut d = vec![vec![0.0; channels]; channels];
        for row in 0..channels {
            for column in 0..channels {
                d[row][column] = 0.5 * raw_dij[row + column * channels];
            }
        }
        for (row, row_values) in d.iter().enumerate() {
            for (column, &value) in row_values.iter().enumerate().skip(row + 1) {
                let residual = (value - d[column][row]).abs();
                if residual > 1e-12 {
                    return Err(check_failed(&element, "D_ion symmetry", residual, 1e-12));
                }
            }
        }
        for row in 0..channels {
            for column in row + 1..channels {
                if channel_block_key(&projectors[row]) != channel_block_key(&projectors[column]) {
                    let residual = d[row][column].abs().max(d[column][row].abs());
                    if residual > 1e-12 {
                        return Err(check_failed(
                            &element,
                            "D_ion channel coupling",
                            residual,
                            1e-12,
                        ));
                    }
                    // Values below the rounding tolerance of the coupling
                    // check are set to exact zero for `Species::validate`.
                    d[row][column] = 0.0;
                    d[column][row] = 0.0;
                }
            }
        }
        Matrix::from_fn(channels, channels, |row, column| {
            0.5 * (d[row][column] + d[column][row])
        })
    };

    let mut pp_q = None;
    let augmentation = if matches!(header.kind, DatasetKind::Ultrasoft | DatasetKind::Paw) {
        let aug_el = optional_element(nonlocal_body, "PP_AUGMENTATION", &element)?
            .or(optional_element(text, "PP_AUGMENTATION", &element)?)
            .ok_or_else(|| UpfError::MissingSection {
                element: element.clone(),
                section: "PP_AUGMENTATION".to_owned(),
            })?;
        let q_with_l = parse_bool(&aug_el, "PP_AUGMENTATION", "q_with_l", &element, true)?;
        let nqf = parse_attr_usize(&aug_el, "PP_AUGMENTATION", "nqf", &element)?.unwrap_or(0);
        let nqlc =
            parse_attr_usize(&aug_el, "PP_AUGMENTATION", "nqlc", &element)?.unwrap_or_else(|| {
                2 * projectors
                    .iter()
                    .map(|channel| channel.l)
                    .max()
                    .unwrap_or(0)
                    + 1
            });
        let cutoff_index = if let Some(index) =
            parse_attr_usize(&aug_el, "PP_AUGMENTATION", "cutoff_r_index", &element)?
                .filter(|&value| value > 0)
                .or(
                    parse_attr_usize(&aug_el, "PP_AUGMENTATION", "iraug", &element)?
                        .filter(|&value| value > 0),
                ) {
            if index > header.mesh_size {
                return Err(UpfError::InvalidCutoff {
                    element,
                    section: "PP_AUGMENTATION".to_owned(),
                    index,
                    grid_len: header.mesh_size,
                });
            }
            index - 1
        } else {
            header.mesh_size - 1
        };
        let q_el = optional_element(aug_el.body, "PP_Q", &element)?
            .or(optional_element(text, "PP_Q", &element)?)
            .ok_or_else(|| UpfError::MissingSection {
                element: element.clone(),
                section: "PP_AUGMENTATION/PP_Q".to_owned(),
            })?;
        let q_values = parse_numbers(&q_el, "PP_Q", &element)?;
        if q_values.len() != channels * channels {
            return Err(UpfError::WrongLength {
                element,
                section: "PP_Q".to_owned(),
                expected: channels * channels,
                actual: q_values.len(),
            });
        }
        for row in 0..channels {
            for column in row + 1..channels {
                let residual =
                    (q_values[row * channels + column] - q_values[column * channels + row]).abs();
                if residual > 1e-12 {
                    return Err(check_failed(&element, "PP_Q symmetry", residual, 1e-12));
                }
            }
        }
        pp_q = Some(q_values);
        let polynomial = if q_with_l {
            None
        } else {
            parse_polynomial_coefficients(aug_el.body, &element, channels, nqf, nqlc)?
        };
        let mut q_ijl = Vec::new();
        if q_with_l {
            for i in 0..channels {
                for j in i..channels {
                    for l in allowed_pair_l(projectors[i].l, projectors[j].l) {
                        let section = format!("PP_QIJL.{}.{}.{}", i + 1, j + 1, l);
                        let q_el = optional_element(aug_el.body, &section, &element)?
                            .or(optional_element(text, &section, &element)?)
                            .ok_or_else(|| UpfError::MissingAugmentation {
                                element: element.clone(),
                                channel_i: i + 1,
                                channel_j: j + 1,
                                l,
                            })?;
                        let raw = parse_numbers(&q_el, &section, &element)?;
                        if raw.len() != header.mesh_size {
                            return Err(UpfError::WrongLength {
                                element,
                                section,
                                expected: header.mesh_size,
                                actual: raw.len(),
                            });
                        }
                        let values = divide_by_power_of_r(&raw, &grid, 2, l, &section, &element)?;
                        q_ijl.push(PairRadialFunction {
                            channel_i: i,
                            channel_j: j,
                            l,
                            values,
                        });
                    }
                }
            }
        } else {
            for i in 0..channels {
                for j in i..channels {
                    let section = format!("PP_QIJ.{}.{}", i + 1, j + 1);
                    let q_el = optional_element(aug_el.body, &section, &element)?
                        .or(optional_element(text, &section, &element)?)
                        .ok_or_else(|| UpfError::MissingAugmentation {
                            element: element.clone(),
                            channel_i: i + 1,
                            channel_j: j + 1,
                            l: 0,
                        })?;
                    let raw = parse_numbers(&q_el, &section, &element)?;
                    if raw.len() != header.mesh_size {
                        return Err(UpfError::WrongLength {
                            element,
                            section,
                            expected: header.mesh_size,
                            actual: raw.len(),
                        });
                    }
                    for l in allowed_pair_l(projectors[i].l, projectors[j].l) {
                        let weighted: Vec<f64> = if let Some(polynomial) = &polynomial {
                            if l >= polynomial.nqlc {
                                return Err(UpfError::InvalidAttribute {
                                    element: element.clone(),
                                    section: "PP_AUGMENTATION".to_owned(),
                                    attribute: "nqlc".to_owned(),
                                    value: polynomial.nqlc.to_string(),
                                });
                            }
                            let inner_radius = polynomial.rinner[l];
                            grid.r()
                                .iter()
                                .enumerate()
                                .map(|(index, &radius)| {
                                    if radius < inner_radius {
                                        polynomial.weighted_value(i, j, l, radius)
                                    } else {
                                        raw[index]
                                    }
                                })
                                .collect()
                        } else {
                            raw.clone()
                        };
                        let values = divide_by_power_of_r(
                            &weighted,
                            &grid,
                            2,
                            l,
                            &format!("PP_QIJ.{}.{}.{}", i + 1, j + 1, l),
                            &element,
                        )?;
                        q_ijl.push(PairRadialFunction {
                            channel_i: i,
                            channel_j: j,
                            l,
                            values,
                        });
                    }
                }
            }
        }
        Some(Augmentation::Pairwise {
            cutoff_index,
            q_ijl,
        })
    } else {
        None
    };

    let mut orbitals = Vec::with_capacity(header.number_of_wfc);
    if header.number_of_wfc > 0 {
        let pswfc = required_element(text, "PP_PSWFC", &element)?;
        for index in 0..header.number_of_wfc {
            let section = format!("PP_CHI.{}", index + 1);
            let chi_el = optional_element(pswfc.body, &section, &element)?.ok_or_else(|| {
                UpfError::MissingStartOrbital {
                    element: element.clone(),
                    index: index + 1,
                }
            })?;
            let l = required_attr_usize(&chi_el, &section, "l", &element)?;
            let j = parse_attr_f64(&chi_el, &section, "j", &element)?;
            let occupation = parse_attr_f64(&chi_el, &section, "occupation", &element)?;
            let raw = parse_numbers(&chi_el, &section, &element)?;
            if raw.len() != header.mesh_size {
                return Err(UpfError::WrongLength {
                    element,
                    section,
                    expected: header.mesh_size,
                    actual: raw.len(),
                });
            }
            let radial = divide_by_power_of_r(&raw, &grid, 1, l, &section, &element)?;
            orbitals.push(StartOrbital {
                l,
                j,
                radial,
                occupation,
            });
        }
    }

    let mut all_electron_core = None;
    let mut paw_core_energy = None;
    let mut reference_occupations = None;
    let mut partial_waves = None;
    if header.kind == DatasetKind::Paw {
        let paw_el = required_element(text, "PP_PAW", &element)?;
        paw_core_energy =
            parse_attr_f64(&paw_el, "PP_PAW", "core_energy", &element)?.map(|value| 0.5 * value);
        if let Some(occupations_el) = optional_element(paw_el.body, "PP_OCCUPATIONS", &element)? {
            let occupations = parse_numbers(&occupations_el, "PP_OCCUPATIONS", &element)?;
            if occupations.len() != channels {
                return Err(UpfError::WrongLength {
                    element,
                    section: "PP_OCCUPATIONS".to_owned(),
                    expected: channels,
                    actual: occupations.len(),
                });
            }
            let mut per_component = Vec::with_capacity(channels);
            for (index, &occupation) in occupations.iter().enumerate() {
                let denominator = if let Some(j) = projectors[index].j {
                    2.0 * j + 1.0
                } else {
                    (2 * projectors[index].l + 1) as f64
                };
                per_component.push(occupation / denominator);
            }
            reference_occupations = Some(per_component);
        }
        let ae_nlcc_el = required_element(paw_el.body, "PP_AE_NLCC", &element)?;
        let ae_nlcc = parse_numbers(&ae_nlcc_el, "PP_AE_NLCC", &element)?;
        if ae_nlcc.len() != header.mesh_size {
            return Err(UpfError::WrongLength {
                element,
                section: "PP_AE_NLCC".to_owned(),
                expected: header.mesh_size,
                actual: ae_nlcc.len(),
            });
        }
        all_electron_core = Some(ae_nlcc);
    }

    let full_wfc_present = optional_element(text, "PP_FULL_WFC", &element)?;
    if matches!(header.kind, DatasetKind::Paw) || full_wfc_present.is_some() {
        if header.kind == DatasetKind::NormConserving {
            return Err(UpfError::InvalidSpecies {
                element,
                source: SpeciesError::KindFieldMismatch {
                    kind: header.kind,
                    field: "paw",
                    expected_present: false,
                    actual_present: true,
                },
            });
        }
        let full_wfc = match full_wfc_present {
            Some(found) => found,
            None => {
                return Err(UpfError::MissingSection {
                    element,
                    section: "PP_FULL_WFC".to_owned(),
                });
            }
        };
        let mut all_electron = Vec::with_capacity(channels);
        let mut smooth = Vec::with_capacity(channels);
        for (index, projector) in projectors.iter().enumerate() {
            let ae_section = format!("PP_AEWFC.{}", index + 1);
            let ae_el =
                optional_element(full_wfc.body, &ae_section, &element)?.ok_or_else(|| {
                    UpfError::MissingSection {
                        element: element.clone(),
                        section: ae_section.clone(),
                    }
                })?;
            let raw_ae = parse_numbers(&ae_el, &ae_section, &element)?;
            if raw_ae.len() != header.mesh_size {
                return Err(UpfError::WrongLength {
                    element,
                    section: ae_section,
                    expected: header.mesh_size,
                    actual: raw_ae.len(),
                });
            }
            all_electron.push(divide_by_power_of_r(
                &raw_ae,
                &grid,
                1,
                projector.l,
                &ae_section,
                &element,
            )?);

            let ps_section = format!("PP_PSWFC.{}", index + 1);
            let ps_el =
                optional_element(full_wfc.body, &ps_section, &element)?.ok_or_else(|| {
                    UpfError::MissingSection {
                        element: element.clone(),
                        section: ps_section.clone(),
                    }
                })?;
            let raw_ps = parse_numbers(&ps_el, &ps_section, &element)?;
            if raw_ps.len() != header.mesh_size {
                return Err(UpfError::WrongLength {
                    element,
                    section: ps_section,
                    expected: header.mesh_size,
                    actual: raw_ps.len(),
                });
            }
            smooth.push(divide_by_power_of_r(
                &raw_ps,
                &grid,
                1,
                projector.l,
                &ps_section,
                &element,
            )?);
        }
        partial_waves = Some(PartialWaves {
            all_electron,
            smooth,
            zero_potential: None,
            kinetic_differences: None,
            core_energy: paw_core_energy,
            reference_occupations,
        });
    }

    let core = match header.kind {
        DatasetKind::Paw => Some(CoreDensity {
            smooth: smooth_core.unwrap_or_else(|| vec![0.0; header.mesh_size]),
            all_electron: all_electron_core,
        }),
        _ => smooth_core.map(|smooth| CoreDensity {
            smooth,
            all_electron: None,
        }),
    };

    let species = Species {
        kind: header.kind,
        grid,
        projectors,
        local: LocalPotential {
            radial: local_radial,
        },
        core,
        augmentation,
        paw: partial_waves,
        convention: Convention::Augmented,
        d_ion,
        z_valence: header.z_valence,
        nuclear_charge: header.nuclear_charge,
        xc: header.xc,
        atomic: AtomicGuess {
            density: density_radial,
            orbitals,
        },
        provenance: Provenance::File {
            name: name.to_owned(),
            sha256: sha256_hex(text.as_bytes()),
        },
    };
    species
        .validate()
        .map_err(|source| UpfError::InvalidSpecies {
            element: element.clone(),
            source,
        })?;
    run_checks(&species, pp_q.as_deref(), &projector_cutoffs, &element)?;
    Ok((species, warnings))
}

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = data.to_vec();
    let bit_length = (data.len() as u64).wrapping_mul(8);
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_length.to_be_bytes());
    let (chunks, _) = message.as_chunks::<64>();
    for chunk in chunks {
        let mut words = [0u32; 64];
        let (word_chunks, _) = chunk.as_chunks::<4>();
        for (index, bytes) in word_chunks.iter().enumerate() {
            words[index] = u32::from_be_bytes(*bytes);
        }
        for index in 16..64 {
            let s0 = words[index - 15].rotate_right(7)
                ^ words[index - 15].rotate_right(18)
                ^ (words[index - 15] >> 3);
            let s1 = words[index - 2].rotate_right(17)
                ^ words[index - 2].rotate_right(19)
                ^ (words[index - 2] >> 10);
            words[index] = words[index - 16]
                .wrapping_add(s0)
                .wrapping_add(words[index - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for index in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choice = (e & f) ^ (!e & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(choice)
                .wrapping_add(K[index])
                .wrapping_add(words[index]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
    let mut hex = String::with_capacity(64);
    for word in state {
        use std::fmt::Write as _;
        let _ = write!(hex, "{word:08x}");
    }
    hex
}
