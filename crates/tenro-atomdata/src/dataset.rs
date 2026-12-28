//! Locating downloaded test datasets in the cache outside the repository.
//!
//! `scripts/fetch-datasets.py` downloads files listed in `datasets/manifest.toml`
//! into the cache and verifies their hashes. Tests use [`test_file`] to find a
//! file: locally a missing file skips the test with a message, while in CI the
//! same lookup is an error.

use std::env;
use std::ffi::OsString;
use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Environment variable that overrides the dataset cache directory.
pub const DATASET_CACHE_ENV: &str = "TENRO_DATASET_CACHE";

/// Errors from locating a dataset file.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::dataset::{self, DatasetError};
///
/// match dataset::find("example.UPF") {
///     Ok(path) => println!("using {}", path.display()),
///     Err(DatasetError::Missing { name, path }) => {
///         println!("{name} is missing at {}", path.display())
///     }
///     Err(DatasetError::NoCacheDirectory) => println!("no cache directory is configured"),
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DatasetError {
    /// Neither the cache variable nor the usual home/cache variables are set.
    NoCacheDirectory,
    /// The dataset file is not present in the cache.
    Missing {
        /// Dataset file name from the manifest.
        name: String,
        /// Path where the file was expected.
        path: PathBuf,
    },
}

impl fmt::Display for DatasetError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoCacheDirectory => {
                write!(
                    formatter,
                    "no dataset cache directory: set {DATASET_CACHE_ENV}, XDG_CACHE_HOME or HOME"
                )
            }
            Self::Missing { name, path } => {
                write!(formatter, "dataset {name} is missing at {}", path.display())
            }
        }
    }
}

impl std::error::Error for DatasetError {}

/// Returns the dataset cache directory.
///
/// The directory is `$TENRO_DATASET_CACHE`, else
/// `$XDG_CACHE_HOME/tenro/datasets`, else `$HOME/.cache/tenro/datasets`.
///
/// # Errors
///
/// Returns [`DatasetError::NoCacheDirectory`] when none of those environment
/// variables is set to a non-empty value.
///
/// # Examples
///
/// ```
/// use std::env;
/// use std::path::PathBuf;
/// use tenro_atomdata::dataset;
///
/// let directory = dataset::cache_dir().expect("cache location");
/// if let Some(explicit) = env::var_os(dataset::DATASET_CACHE_ENV).filter(|v| !v.is_empty()) {
///     assert_eq!(directory, PathBuf::from(explicit));
/// } else if let Some(xdg) = env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
///     assert_eq!(directory, PathBuf::from(xdg).join("tenro").join("datasets"));
/// } else {
///     let home = PathBuf::from(env::var_os("HOME").expect("HOME"));
///     assert_eq!(directory, home.join(".cache").join("tenro").join("datasets"));
/// }
/// ```
pub fn cache_dir() -> Result<PathBuf, DatasetError> {
    cache_dir_from(
        env::var_os(DATASET_CACHE_ENV),
        env::var_os("XDG_CACHE_HOME"),
        env::var_os("HOME"),
    )
}

/// Finds a dataset file in the cache.
///
/// `name` is the file name from `datasets/manifest.toml`.
///
/// # Errors
///
/// Returns [`DatasetError::NoCacheDirectory`] when no cache directory is
/// configured, or [`DatasetError::Missing`] when the file is absent.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::dataset;
///
/// match dataset::find("Si.pbe-n-kjpaw_psl.1.0.0.UPF") {
///     Ok(path) => println!("using {}", path.display()),
///     Err(error) => println!("not cached: {error}"),
/// }
/// ```
pub fn find(name: &str) -> Result<PathBuf, DatasetError> {
    find_in(&cache_dir()?, name)
}

/// Finds a dataset file for a test.
///
/// Returns `Ok(Some(path))` when the file is present. When it is missing, this
/// returns `Ok(None)` outside CI and prints a skip message; inside CI
/// (`CI` set to a non-empty value other than `0` or `false`) the same missing
/// file returns [`DatasetError::Missing`] so the test fails.
///
/// # Errors
///
/// Returns [`DatasetError::NoCacheDirectory`] when no cache directory is
/// configured, and [`DatasetError::Missing`] when the file is missing in CI.
///
/// # Examples
///
/// ```
/// use tenro_atomdata::dataset;
///
/// let Some(path) = dataset::test_file("Si.pbe-n-kjpaw_psl.1.0.0.UPF").expect("lookup") else {
///     return;
/// };
/// assert!(path.is_file());
/// ```
pub fn test_file(name: &str) -> Result<Option<PathBuf>, DatasetError> {
    let cache = cache_dir()?;
    match test_file_in(&cache, name, is_ci()) {
        Ok(Some(path)) => Ok(Some(path)),
        Ok(None) => {
            let _ = writeln!(
                std::io::stderr(),
                "skipping: dataset {name} is missing from {}; run `python3 scripts/fetch-datasets.py`",
                cache.display()
            );
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

fn cache_dir_from(
    explicit: Option<OsString>,
    xdg_cache_home: Option<OsString>,
    home: Option<OsString>,
) -> Result<PathBuf, DatasetError> {
    if let Some(directory) = explicit.filter(|value| !value.is_empty()) {
        return Ok(PathBuf::from(directory));
    }
    if let Some(directory) = xdg_cache_home.filter(|value| !value.is_empty()) {
        return Ok(PathBuf::from(directory).join("tenro").join("datasets"));
    }
    if let Some(directory) = home.filter(|value| !value.is_empty()) {
        return Ok(PathBuf::from(directory)
            .join(".cache")
            .join("tenro")
            .join("datasets"));
    }
    Err(DatasetError::NoCacheDirectory)
}

fn find_in(cache: &Path, name: &str) -> Result<PathBuf, DatasetError> {
    let path = cache.join(name);
    if path.is_file() {
        Ok(path)
    } else {
        Err(DatasetError::Missing {
            name: name.to_owned(),
            path,
        })
    }
}

fn test_file_in(cache: &Path, name: &str, ci: bool) -> Result<Option<PathBuf>, DatasetError> {
    match find_in(cache, name) {
        Ok(path) => Ok(Some(path)),
        Err(error) if ci => Err(error),
        Err(_) => Ok(None),
    }
}

fn is_ci() -> bool {
    is_ci_from(env::var_os("CI"))
}

fn is_ci_from(value: Option<OsString>) -> bool {
    value.is_some_and(|value| {
        let text = value.to_string_lossy();
        !text.is_empty() && text != "0" && !text.eq_ignore_ascii_case("false")
    })
}

#[cfg(test)]
mod tests;
