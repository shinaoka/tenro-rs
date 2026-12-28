use std::io::Cursor;

use tenferro_tensor::Complex64;

use super::{Amn, read_amn, write_amn};
use crate::{ComplexMatrix, ParseErrorKind, WannierError};

fn complex(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn sample_amn() -> Amn {
    let mut values = Vec::new();
    for k in 0..2 {
        let data = vec![
            complex(1.0 + k as f64, 0.1),
            complex(0.2, -0.3),
            complex(-0.4, 0.5),
            complex(0.6, 0.7 + k as f64),
        ];
        values.push(ComplexMatrix::from_col_major(2, 2, data).unwrap());
    }
    Amn {
        comment: "amn test".to_string(),
        num_bands: 2,
        num_kpts: 2,
        num_wann: 2,
        values,
    }
}

#[test]
fn amn_round_trip_preserves_values() {
    let original = sample_amn();
    let mut bytes = Vec::new();
    write_amn(&mut bytes, &original).unwrap();
    let parsed = read_amn(Cursor::new(bytes)).unwrap();
    assert_eq!(parsed, original);
}

#[test]
fn amn_rejects_duplicate_and_missing_entries() {
    let duplicate = "comment\n1 1 1\n1 1 1 1.0 0.0\n1 1 1 2.0 0.0\n";
    match read_amn(Cursor::new(duplicate)) {
        Err(WannierError::Parse {
            file, line, kind, ..
        }) => {
            assert_eq!(file, "amn");
            assert_eq!(line, 4);
            assert_eq!(kind, ParseErrorKind::DuplicateEntry);
        }
        other => panic!("expected duplicate error, got {other:?}"),
    }

    let missing = "comment\n2 1 1\n1 1 1 1.0 0.0\n";
    match read_amn(Cursor::new(missing)) {
        Err(WannierError::Parse {
            file, line, kind, ..
        }) => {
            assert_eq!(file, "amn");
            assert_eq!(line, 1);
            assert_eq!(kind, ParseErrorKind::MissingEntry);
        }
        other => panic!("expected missing error, got {other:?}"),
    }
}

#[test]
fn amn_rejects_unverified_huge_counts() {
    for header in [
        "comment\n1 4000000000 4000000000\n",
        "comment\n4000000000 4000000000 4000000000\n",
    ] {
        match read_amn(Cursor::new(header)) {
            Err(WannierError::Parse { file, .. }) => assert_eq!(file, "amn"),
            other => panic!("expected parse error, got {other:?}"),
        }
    }
}

#[test]
fn amn_rejects_non_finite_values() {
    for value in ["NaN 0.0", "0.0 inf", "-inf 0.0"] {
        let text = format!("comment\n1 1 1\n1 1 1 {value}\n");
        match read_amn(Cursor::new(text)) {
            Err(WannierError::Parse { file, line, kind }) => {
                assert_eq!(file, "amn");
                assert_eq!(line, 3);
                assert_eq!(kind, ParseErrorKind::InvalidValue);
            }
            other => panic!("expected parse error, got {other:?}"),
        }
    }
}
