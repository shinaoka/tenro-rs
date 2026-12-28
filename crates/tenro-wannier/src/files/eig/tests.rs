use std::io::Cursor;

use super::{Eig, read_eig, write_eig};
use crate::{ParseErrorKind, WannierError};

#[test]
fn eig_round_trip_preserves_values() {
    let original = Eig {
        num_bands: 2,
        num_kpts: 3,
        values: vec![-1.5, 0.25, -0.75, 1.0, 2.5, 3.125],
    };
    let mut bytes = Vec::new();
    write_eig(&mut bytes, &original).unwrap();
    let parsed = read_eig(Cursor::new(bytes)).unwrap();
    assert_eq!(parsed, original);
    assert_eq!(parsed.value(1, 0), -0.75);
    assert_eq!(parsed.value(1, 1), 1.0);
    assert_eq!(parsed.value(2, 1), 3.125);
}

#[test]
fn eig_rejects_zero_index() {
    let bad = "0 1 1.0\n";
    match read_eig(Cursor::new(bad)) {
        Err(WannierError::Parse {
            file, line, kind, ..
        }) => {
            assert_eq!(file, "eig");
            assert_eq!(line, 1);
            assert_eq!(kind, ParseErrorKind::InvalidIndex);
        }
        other => panic!("expected parse error, got {other:?}"),
    }
}

#[test]
fn eig_rejects_non_finite_values() {
    for value in ["NaN", "inf", "-inf"] {
        let text = format!("1 1 {value}\n");
        match read_eig(Cursor::new(text)) {
            Err(WannierError::Parse { file, line, kind }) => {
                assert_eq!(file, "eig");
                assert_eq!(line, 1);
                assert_eq!(kind, ParseErrorKind::InvalidValue);
            }
            other => panic!("expected parse error, got {other:?}"),
        }
    }
}
