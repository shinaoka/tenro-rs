use std::io::Cursor;

use tenferro_tensor::Complex64;

use super::{Mmn, MmnBlock, read_mmn, write_mmn};
use crate::{ComplexMatrix, ParseErrorKind, WannierError};

fn complex(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn sample_mmn() -> Mmn {
    let mut blocks = Vec::new();
    for k in 0..2 {
        for neighbor in 0..2 {
            let data = vec![
                complex(1.0 + k as f64, 0.1),
                complex(0.2, -0.3 - neighbor as f64),
                complex(-0.4, 0.5),
                complex(0.6 - k as f64, 0.7 + neighbor as f64),
            ];
            blocks.push(MmnBlock {
                k,
                kp: (k + neighbor) % 2,
                g: [neighbor as i32, -(k as i32), 1],
                overlap: ComplexMatrix::from_col_major(2, 2, data).unwrap(),
            });
        }
    }
    Mmn {
        comment: "mmn test".to_string(),
        num_bands: 2,
        num_kpts: 2,
        num_neighbors: 2,
        blocks,
    }
}

#[test]
fn mmn_round_trip_preserves_blocks_and_order() {
    let original = sample_mmn();
    let mut bytes = Vec::new();
    write_mmn(&mut bytes, &original).unwrap();
    let text = String::from_utf8(bytes.clone()).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], "mmn test");
    assert_eq!(lines[1], "2 2 2");
    assert_eq!(lines[2], "1 1 0 0 1");
    // m is fastest: the second matrix line is M(1, 0).
    let first: Vec<f64> = lines[3]
        .split_whitespace()
        .map(|token| token.parse().unwrap())
        .collect();
    let second: Vec<f64> = lines[4]
        .split_whitespace()
        .map(|token| token.parse().unwrap())
        .collect();
    assert!((first[0] - 1.0).abs() < 1e-15);
    assert!((first[1] - 0.1).abs() < 1e-15);
    assert!((second[0] - 0.2).abs() < 1e-15);
    assert!((second[1] + 0.3).abs() < 1e-15);

    let parsed = read_mmn(Cursor::new(bytes)).unwrap();
    assert_eq!(parsed, original);
}

#[test]
fn mmn_rejects_bad_header_and_bad_index() {
    let bad_header = "comment\n2 2\n";
    match read_mmn(Cursor::new(bad_header)) {
        Err(WannierError::Parse {
            file, line, kind, ..
        }) => {
            assert_eq!(file, "mmn");
            assert_eq!(line, 2);
            assert_eq!(kind, ParseErrorKind::UnexpectedTokenCount);
        }
        other => panic!("expected parse error, got {other:?}"),
    }

    let bad_index = "comment\n1 1 1\n2 1 0 0 0\n0.0 0.0\n";
    match read_mmn(Cursor::new(bad_index)) {
        Err(WannierError::Parse {
            file, line, kind, ..
        }) => {
            assert_eq!(file, "mmn");
            assert_eq!(line, 3);
            assert_eq!(kind, ParseErrorKind::InvalidIndex);
        }
        other => panic!("expected parse error, got {other:?}"),
    }
}

#[test]
fn mmn_rejects_unverified_huge_counts() {
    for header in [
        "comment\n1 4000000000 4000000000\n",
        "comment\n4000000000 1 1\n",
        "comment\n1 18446744073709551615 2\n",
    ] {
        match read_mmn(Cursor::new(header)) {
            Err(WannierError::Parse { file, .. }) => assert_eq!(file, "mmn"),
            other => panic!("expected parse error, got {other:?}"),
        }
    }
}

#[test]
fn mmn_rejects_non_finite_values() {
    for value in ["NaN 0.0", "inf 0.0", "0.0 -inf"] {
        let text = format!("comment\n1 1 1\n1 1 0 0 0\n{value}\n");
        match read_mmn(Cursor::new(text)) {
            Err(WannierError::Parse { file, line, kind }) => {
                assert_eq!(file, "mmn");
                assert_eq!(line, 4);
                assert_eq!(kind, ParseErrorKind::InvalidValue);
            }
            other => panic!("expected parse error, got {other:?}"),
        }
    }
}

#[test]
fn mmn_rejects_wrong_k_point_coverage() {
    let text = "comment\n1 2 1\n1 1 0 0 0\n1.0 0.0\n1 1 0 0 1\n1.0 0.0\n";
    match read_mmn(Cursor::new(text)) {
        Err(WannierError::Parse { file, kind, .. }) => {
            assert_eq!(file, "mmn");
            assert_eq!(kind, ParseErrorKind::InvalidValue);
        }
        other => panic!("expected parse error, got {other:?}"),
    }
}

#[test]
fn mmn_rejects_repeated_k_kp_g_link() {
    let text = "comment\n1 1 2\n\
        1 1 0 0 0\n1.0 0.0\n\
        1 1 0 0 0\n1.0 0.0\n";
    match read_mmn(Cursor::new(text)) {
        Err(WannierError::Parse { file, line, kind }) => {
            assert_eq!(file, "mmn");
            assert_eq!(line, 5);
            assert_eq!(kind, ParseErrorKind::DuplicateEntry);
        }
        other => panic!("expected duplicate link error, got {other:?}"),
    }
}
