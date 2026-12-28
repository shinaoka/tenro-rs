use std::ffi::OsString;
use std::fs;
use std::path::PathBuf;

use super::{DatasetError, cache_dir_from, is_ci_from, test_file_in};

fn os(value: &str) -> Option<OsString> {
    Some(OsString::from(value))
}

#[test]
fn cache_dir_prefers_explicit_variable() {
    let directory = cache_dir_from(os("/tmp/explicit"), os("/tmp/xdg"), os("/tmp/home")).unwrap();
    assert_eq!(directory, PathBuf::from("/tmp/explicit"));
}

#[test]
fn cache_dir_uses_xdg_then_home() {
    let xdg = cache_dir_from(None, os("/tmp/xdg"), os("/tmp/home")).unwrap();
    assert_eq!(xdg, PathBuf::from("/tmp/xdg/tenro/datasets"));
    let home = cache_dir_from(None, None, os("/tmp/home")).unwrap();
    assert_eq!(home, PathBuf::from("/tmp/home/.cache/tenro/datasets"));
}

#[test]
fn cache_dir_without_any_location_is_an_error() {
    assert_eq!(
        cache_dir_from(Some(OsString::new()), None, None),
        Err(DatasetError::NoCacheDirectory)
    );
}

#[test]
fn ci_detection_follows_the_ci_variable() {
    assert!(!is_ci_from(None));
    assert!(!is_ci_from(os("")));
    assert!(!is_ci_from(os("0")));
    assert!(!is_ci_from(os("false")));
    assert!(is_ci_from(os("true")));
    assert!(is_ci_from(os("1")));
}

#[test]
fn missing_dataset_skips_locally_and_fails_in_ci() {
    let cache = std::env::temp_dir().join(format!("tenro-dataset-test-{}", std::process::id()));
    let name = "missing.UPF";
    assert_eq!(test_file_in(&cache, name, false).unwrap(), None);
    assert_eq!(
        test_file_in(&cache, name, true),
        Err(DatasetError::Missing {
            name: name.to_owned(),
            path: cache.join(name),
        })
    );
}

#[test]
fn present_dataset_is_found() {
    let cache =
        std::env::temp_dir().join(format!("tenro-dataset-test-present-{}", std::process::id()));
    fs::create_dir_all(&cache).unwrap();
    let path = cache.join("present.UPF");
    fs::write(&path, b"fixture").unwrap();
    assert_eq!(
        test_file_in(&cache, "present.UPF", false).unwrap(),
        Some(path.clone())
    );
    assert_eq!(
        test_file_in(&cache, "present.UPF", true).unwrap(),
        Some(path)
    );
    fs::remove_dir_all(&cache).unwrap();
}
