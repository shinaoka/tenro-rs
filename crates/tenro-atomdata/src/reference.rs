//! Reader for the `tenro-reference` v1 text format used by the SIRIUS
//! component driver.
//!
//! The format is a small line-oriented text format.  A file starts with
//! `tenro-reference 1` and contains records:
//!
//! ```text
//! record scf-step
//! meta program SIRIUS
//! int num_atoms 1
//! float total -3.7357e+00
//! array density_input c128 2 1 3
//! 1.0 0.0 2.0 0.0 3.0 0.0
//! end
//! ```
//!
//! Arrays carry an explicit dtype and shape.  `f64` and `i64` arrays have
//! one scalar per token; `c128` arrays have two scalars (`re im`) per element.
//! Values are stored in row-major (C) order with the last dimension varying
//! fastest.  The complete format, including the record kinds and their
//! conventions, is documented in `docs/reference-format.md`.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

/// Format version written by the reference driver.
pub const FORMAT_VERSION: u32 = 1;

/// Complex number stored in a `c128` array.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

/// Typed array stored in a record.
#[derive(Debug, Clone, PartialEq)]
pub enum Array {
    /// IEEE-754 binary64 array.
    F64 {
        /// Array dimensions in row-major order.
        dims: Vec<usize>,
        /// Flattened values.
        data: Vec<f64>,
    },
    /// Signed 64-bit integer array.
    I64 {
        /// Array dimensions in row-major order.
        dims: Vec<usize>,
        /// Flattened values.
        data: Vec<i64>,
    },
    /// Complex binary64 array.
    C128 {
        /// Array dimensions in row-major order.
        dims: Vec<usize>,
        /// Flattened values.
        data: Vec<Complex64>,
    },
}

impl Array {
    /// Dimensions of the array.
    pub fn dims(&self) -> &[usize] {
        match self {
            Self::F64 { dims, .. } | Self::I64 { dims, .. } | Self::C128 { dims, .. } => dims,
        }
    }
}

/// One record of a reference file.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    /// Record kind (`projectors`, `augmentation-q`, `d-operator`, `onsite`,
    /// `energy-terms`, `vloc`, `potential`, `scf-step`, ...).
    pub kind: String,
    /// Metadata key/value pairs.
    pub meta: BTreeMap<String, String>,
    /// Integer scalars.
    pub ints: BTreeMap<String, i64>,
    /// Floating-point scalars.
    pub floats: BTreeMap<String, f64>,
    /// Arrays by name.
    pub arrays: BTreeMap<String, Array>,
}

/// Parsed reference file.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceFile {
    /// Format version from the header.
    pub version: u32,
    /// Records in file order.
    pub records: Vec<Record>,
}

/// Error returned when reading or decoding a reference file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReferenceError {
    /// The file could not be read.
    Io(String),
    /// The header line is missing or not `tenro-reference <version>`.
    MissingHeader,
    /// The header version is not supported.
    UnsupportedVersion(u32),
    /// A line could not be parsed.
    Syntax {
        /// 1-based line number.
        line: usize,
        /// Human-readable reason.
        message: String,
    },
    /// A record was not terminated by `end`.
    UnclosedRecord,
    /// A field name was repeated inside one record.
    DuplicateField {
        /// Record kind.
        record: String,
        /// Field name.
        field: String,
    },
    /// A requested field is missing.
    MissingField {
        /// Record kind.
        record: String,
        /// Field name.
        field: String,
    },
    /// A field has a different type than requested.
    WrongType {
        /// Record kind.
        record: String,
        /// Field name.
        field: String,
        /// Expected type description.
        expected: &'static str,
    },
    /// Array dimensions do not have the expected rank.
    RankMismatch {
        /// Record kind.
        record: String,
        /// Field name.
        field: String,
        /// Expected rank.
        expected: usize,
        /// Found rank.
        found: usize,
    },
    /// Array dimensions do not match the expected shape.
    ShapeMismatch {
        /// Record kind.
        record: String,
        /// Field name.
        field: String,
        /// Expected shape.
        expected: Vec<usize>,
        /// Found shape.
        found: Vec<usize>,
    },
}

impl fmt::Display for ReferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(message) => write!(f, "cannot read reference file: {message}"),
            Self::MissingHeader => write!(f, "missing tenro-reference header"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported tenro-reference version {version}")
            }
            Self::Syntax { line, message } => {
                write!(f, "line {line}: {message}")
            }
            Self::UnclosedRecord => write!(f, "record is not terminated by 'end'"),
            Self::DuplicateField { record, field } => {
                write!(f, "record {record}: duplicate field {field}")
            }
            Self::MissingField { record, field } => {
                write!(f, "record {record}: missing field {field}")
            }
            Self::WrongType {
                record,
                field,
                expected,
            } => write!(f, "record {record}: field {field} is not {expected}"),
            Self::RankMismatch {
                record,
                field,
                expected,
                found,
            } => write!(
                f,
                "record {record}: field {field} has rank {found}, expected {expected}"
            ),
            Self::ShapeMismatch {
                record,
                field,
                expected,
                found,
            } => write!(
                f,
                "record {record}: field {field} has shape {found:?}, expected {expected:?}"
            ),
        }
    }
}

impl std::error::Error for ReferenceError {}

impl From<std::io::Error> for ReferenceError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error.to_string())
    }
}

impl ReferenceFile {
    /// Reads and parses a reference file from disk.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError`] when the file cannot be read or the text is
    /// not a valid `tenro-reference` v1 file.
    pub fn read_file(path: impl AsRef<Path>) -> Result<Self, ReferenceError> {
        let text = std::fs::read_to_string(path)?;
        parse(&text)
    }

    /// Returns the first record of the given kind.
    pub fn record(&self, kind: &str) -> Option<&Record> {
        self.records.iter().find(|record| record.kind == kind)
    }

    /// Returns all records of the given kind in file order.
    pub fn records_of_kind<'a>(&'a self, kind: &'a str) -> impl Iterator<Item = &'a Record> {
        self.records
            .iter()
            .filter(move |record| record.kind == kind)
    }
}

impl Record {
    /// Returns a metadata value.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::MissingField`] if the key is absent.
    pub fn meta(&self, key: &str) -> Result<&str, ReferenceError> {
        self.meta
            .get(key)
            .map(String::as_str)
            .ok_or_else(|| ReferenceError::MissingField {
                record: self.kind.clone(),
                field: key.to_owned(),
            })
    }

    /// Returns an integer scalar.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::MissingField`] if the key is absent.
    pub fn integer(&self, key: &str) -> Result<i64, ReferenceError> {
        self.ints
            .get(key)
            .copied()
            .ok_or_else(|| ReferenceError::MissingField {
                record: self.kind.clone(),
                field: key.to_owned(),
            })
    }

    /// Returns a floating-point scalar.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::MissingField`] if the key is absent.
    pub fn scalar(&self, key: &str) -> Result<f64, ReferenceError> {
        self.floats
            .get(key)
            .copied()
            .ok_or_else(|| ReferenceError::MissingField {
                record: self.kind.clone(),
                field: key.to_owned(),
            })
    }

    /// Returns an array, or a typed error if it is missing or has another type.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::MissingField`] if the key is absent and
    /// [`ReferenceError::WrongType`] if the stored array has another dtype.
    pub fn array(&self, key: &str) -> Result<&Array, ReferenceError> {
        self.arrays
            .get(key)
            .ok_or_else(|| ReferenceError::MissingField {
                record: self.kind.clone(),
                field: key.to_owned(),
            })
    }

    /// Returns a floating-point array with its dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::MissingField`] or [`ReferenceError::WrongType`].
    pub fn f64_array(&self, key: &str) -> Result<(&[usize], &[f64]), ReferenceError> {
        match self.array(key)? {
            Array::F64 { dims, data } => Ok((dims, data)),
            _ => Err(self.wrong_type(key, "an f64 array")),
        }
    }

    /// Returns an integer array with its dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::MissingField`] or [`ReferenceError::WrongType`].
    pub fn i64_array(&self, key: &str) -> Result<(&[usize], &[i64]), ReferenceError> {
        match self.array(key)? {
            Array::I64 { dims, data } => Ok((dims, data)),
            _ => Err(self.wrong_type(key, "an i64 array")),
        }
    }

    /// Returns a complex array with its dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::MissingField`] or [`ReferenceError::WrongType`].
    pub fn c128_array(&self, key: &str) -> Result<(&[usize], &[Complex64]), ReferenceError> {
        match self.array(key)? {
            Array::C128 { dims, data } => Ok((dims, data)),
            _ => Err(self.wrong_type(key, "a c128 array")),
        }
    }

    /// Checks that an array has exactly `expected` dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::MissingField`], [`ReferenceError::WrongType`]
    /// or [`ReferenceError::RankMismatch`].
    pub fn expect_rank(&self, key: &str, expected: usize) -> Result<&Array, ReferenceError> {
        let array = self.array(key)?;
        let found = array.dims().len();
        if found != expected {
            return Err(ReferenceError::RankMismatch {
                record: self.kind.clone(),
                field: key.to_owned(),
                expected,
                found,
            });
        }
        Ok(array)
    }

    /// Checks that an f64 array has exactly the expected shape.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::MissingField`], [`ReferenceError::WrongType`]
    /// or [`ReferenceError::ShapeMismatch`].
    pub fn expect_f64_shape(
        &self,
        key: &str,
        expected: &[usize],
    ) -> Result<&[f64], ReferenceError> {
        let (dims, data) = self.f64_array(key)?;
        check_shape(self, key, dims, expected)?;
        Ok(data)
    }

    /// Checks that an i64 array has exactly the expected shape.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::MissingField`], [`ReferenceError::WrongType`]
    /// or [`ReferenceError::ShapeMismatch`].
    pub fn expect_i64_shape(
        &self,
        key: &str,
        expected: &[usize],
    ) -> Result<&[i64], ReferenceError> {
        let (dims, data) = self.i64_array(key)?;
        check_shape(self, key, dims, expected)?;
        Ok(data)
    }

    /// Checks that a c128 array has exactly the expected shape.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::MissingField`], [`ReferenceError::WrongType`]
    /// or [`ReferenceError::ShapeMismatch`].
    pub fn expect_c128_shape(
        &self,
        key: &str,
        expected: &[usize],
    ) -> Result<&[Complex64], ReferenceError> {
        let (dims, data) = self.c128_array(key)?;
        check_shape(self, key, dims, expected)?;
        Ok(data)
    }

    fn wrong_type(&self, key: &str, expected: &'static str) -> ReferenceError {
        ReferenceError::WrongType {
            record: self.kind.clone(),
            field: key.to_owned(),
            expected,
        }
    }
}

fn check_shape(
    record: &Record,
    key: &str,
    found: &[usize],
    expected: &[usize],
) -> Result<(), ReferenceError> {
    if found != expected {
        return Err(ReferenceError::ShapeMismatch {
            record: record.kind.clone(),
            field: key.to_owned(),
            expected: expected.to_vec(),
            found: found.to_vec(),
        });
    }
    Ok(())
}

fn has_field(record: &Record, key: &str) -> bool {
    record.meta.contains_key(key)
        || record.ints.contains_key(key)
        || record.floats.contains_key(key)
        || record.arrays.contains_key(key)
}

/// Parses a `tenro-reference` v1 text.
///
/// # Errors
///
/// Returns [`ReferenceError`] when the header is missing/unsupported, a record
/// is malformed, a field is duplicated, or an array is truncated.
pub fn parse(text: &str) -> Result<ReferenceFile, ReferenceError> {
    let all_lines: Vec<(usize, &str)> = text.lines().enumerate().collect();
    let mut cursor = 0usize;
    let mut header = None;
    while cursor < all_lines.len() {
        let (line_no, line) = all_lines[cursor];
        cursor += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        header = Some((line_no + 1, trimmed.to_owned()));
        break;
    }
    let Some((header_line, header_text)) = header else {
        return Err(ReferenceError::MissingHeader);
    };
    let header_parts: Vec<&str> = header_text.split_whitespace().collect();
    if header_parts.len() != 2 || header_parts[0] != "tenro-reference" {
        return Err(ReferenceError::Syntax {
            line: header_line,
            message: "expected 'tenro-reference <version>'".to_owned(),
        });
    }
    let version = header_parts[1]
        .parse::<u32>()
        .map_err(|_| ReferenceError::Syntax {
            line: header_line,
            message: format!("invalid version {:?}", header_parts[1]),
        })?;
    if version != FORMAT_VERSION {
        return Err(ReferenceError::UnsupportedVersion(version));
    }

    let mut records = Vec::new();
    let mut current: Option<Record> = None;
    while cursor < all_lines.len() {
        let (line_index, raw_line) = all_lines[cursor];
        cursor += 1;
        let line_no = line_index + 1;
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if current.is_none() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() != 2 || parts[0] != "record" {
                return Err(ReferenceError::Syntax {
                    line: line_no,
                    message: "expected 'record <kind>'".to_owned(),
                });
            }
            current = Some(Record {
                kind: parts[1].to_owned(),
                meta: BTreeMap::new(),
                ints: BTreeMap::new(),
                floats: BTreeMap::new(),
                arrays: BTreeMap::new(),
            });
            continue;
        }
        let record = current.as_mut().expect("checked above");
        if line == "end" {
            records.push(current.take().expect("record present"));
            continue;
        }
        let (directive, rest) = split_once_ws(line).ok_or_else(|| ReferenceError::Syntax {
            line: line_no,
            message: "empty directive".to_owned(),
        })?;
        match directive {
            "meta" => {
                let (key, value) = split_once_ws(rest).ok_or_else(|| ReferenceError::Syntax {
                    line: line_no,
                    message: "meta needs a key".to_owned(),
                })?;
                if has_field(record, key) {
                    return Err(ReferenceError::DuplicateField {
                        record: record.kind.clone(),
                        field: key.to_owned(),
                    });
                }
                record.meta.insert(key.to_owned(), value.trim().to_owned());
            }
            "int" => {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if parts.len() != 2 {
                    return Err(ReferenceError::Syntax {
                        line: line_no,
                        message: "int needs a key and a value".to_owned(),
                    });
                }
                let value = parts[1]
                    .parse::<i64>()
                    .map_err(|_| ReferenceError::Syntax {
                        line: line_no,
                        message: format!("invalid integer {:?}", parts[1]),
                    })?;
                if has_field(record, parts[0]) {
                    return Err(ReferenceError::DuplicateField {
                        record: record.kind.clone(),
                        field: parts[0].to_owned(),
                    });
                }
                record.ints.insert(parts[0].to_owned(), value);
            }
            "float" => {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if parts.len() != 2 {
                    return Err(ReferenceError::Syntax {
                        line: line_no,
                        message: "float needs a key and a value".to_owned(),
                    });
                }
                let value = parts[1]
                    .parse::<f64>()
                    .map_err(|_| ReferenceError::Syntax {
                        line: line_no,
                        message: format!("invalid float {:?}", parts[1]),
                    })?;
                if has_field(record, parts[0]) {
                    return Err(ReferenceError::DuplicateField {
                        record: record.kind.clone(),
                        field: parts[0].to_owned(),
                    });
                }
                record.floats.insert(parts[0].to_owned(), value);
            }
            "array" => {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if parts.len() < 3 {
                    return Err(ReferenceError::Syntax {
                        line: line_no,
                        message: "array needs a name, dtype and rank".to_owned(),
                    });
                }
                let key = parts[0];
                if has_field(record, key) {
                    return Err(ReferenceError::DuplicateField {
                        record: record.kind.clone(),
                        field: key.to_owned(),
                    });
                }
                let dtype = parts[1];
                let rank = parts[2]
                    .parse::<usize>()
                    .map_err(|_| ReferenceError::Syntax {
                        line: line_no,
                        message: format!("invalid array rank {:?}", parts[2]),
                    })?;
                if parts.len() - 3 != rank {
                    return Err(ReferenceError::Syntax {
                        line: line_no,
                        message: "array rank does not match dimension count".to_owned(),
                    });
                }
                let mut dims = Vec::with_capacity(rank);
                for part in &parts[3..] {
                    dims.push(part.parse::<usize>().map_err(|_| ReferenceError::Syntax {
                        line: line_no,
                        message: format!("invalid array dimension {part:?}"),
                    })?);
                }
                let mut count = 1usize;
                for dim in &dims {
                    count = count
                        .checked_mul(*dim)
                        .ok_or_else(|| ReferenceError::Syntax {
                            line: line_no,
                            message: "array size overflows".to_owned(),
                        })?;
                }
                let array = read_array(&all_lines, &mut cursor, key, dtype, dims, count)?;
                record.arrays.insert(key.to_owned(), array);
            }
            other => {
                return Err(ReferenceError::Syntax {
                    line: line_no,
                    message: format!("unknown directive {other:?}"),
                });
            }
        }
    }
    if current.is_some() {
        return Err(ReferenceError::UnclosedRecord);
    }
    Ok(ReferenceFile { version, records })
}

fn read_array(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    key: &str,
    dtype: &str,
    dims: Vec<usize>,
    count: usize,
) -> Result<Array, ReferenceError> {
    let mut tokens: Vec<(usize, String)> = Vec::new();
    let needed = match dtype {
        "f64" | "i64" => count,
        "c128" => count.checked_mul(2).ok_or_else(|| ReferenceError::Syntax {
            line: 0,
            message: "complex array size overflows".to_owned(),
        })?,
        other => {
            return Err(ReferenceError::Syntax {
                line: 0,
                message: format!("unknown array dtype {other:?} for {key}"),
            });
        }
    };
    while tokens.len() < needed {
        if *cursor >= lines.len() {
            return Err(ReferenceError::Syntax {
                line: 0,
                message: format!("truncated array {key}"),
            });
        }
        let (line_index, raw_line) = lines[*cursor];
        *cursor += 1;
        let line_no = line_index + 1;
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "end"
            || line.starts_with("meta ")
            || line.starts_with("int ")
            || line.starts_with("float ")
            || line.starts_with("array ")
            || line.starts_with("record ")
        {
            return Err(ReferenceError::Syntax {
                line: line_no,
                message: format!("truncated array {key}"),
            });
        }
        for token in line.split_whitespace() {
            tokens.push((line_no, token.to_owned()));
            if tokens.len() > needed {
                return Err(ReferenceError::Syntax {
                    line: line_no,
                    message: format!("too many values for array {key}"),
                });
            }
        }
    }
    let data = match dtype {
        "f64" => Array::F64 {
            dims,
            data: tokens
                .into_iter()
                .map(|(line, token)| parse_f64(line, &token))
                .collect::<Result<Vec<_>, _>>()?,
        },
        "i64" => Array::I64 {
            dims,
            data: tokens
                .into_iter()
                .map(|(line, token)| {
                    token.parse::<i64>().map_err(|_| ReferenceError::Syntax {
                        line,
                        message: format!("invalid integer {token:?}"),
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
        },
        "c128" => {
            let mut data = Vec::with_capacity(count);
            let mut iter = tokens.into_iter();
            while let (Some((re_line, re_token)), Some((im_line, im_token))) =
                (iter.next(), iter.next())
            {
                let re = parse_f64(re_line, &re_token)?;
                let im = parse_f64(im_line, &im_token)?;
                data.push(Complex64 { re, im });
            }
            Array::C128 { dims, data }
        }
        _ => unreachable!("dtype checked above"),
    };
    Ok(data)
}

fn parse_f64(line: usize, token: &str) -> Result<f64, ReferenceError> {
    token.parse::<f64>().map_err(|_| ReferenceError::Syntax {
        line,
        message: format!("invalid float {token:?}"),
    })
}

fn split_once_ws(text: &str) -> Option<(&str, &str)> {
    let text = text.trim_start();
    if text.is_empty() {
        return None;
    }
    match text.find(char::is_whitespace) {
        Some(index) => Some((&text[..index], &text[index + 1..])),
        None => Some((text, "")),
    }
}
