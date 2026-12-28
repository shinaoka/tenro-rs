use tenferro_tensor::Complex64;

use std::io::Cursor;

use super::{HrDat, read_hr_dat, write_hr_dat};
use crate::{ComplexMatrix, ParseErrorKind, WannierError};

fn complex(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn matrix(num_wann: usize, offset: f64) -> ComplexMatrix {
    let mut matrix = ComplexMatrix::zeros(num_wann, num_wann);
    for row in 0..num_wann {
        for col in 0..num_wann {
            *matrix.get_mut(row, col) = complex(offset + row as f64 + 10.0 * col as f64, -offset);
        }
    }
    matrix
}

#[test]
fn hr_dat_writes_header_degeneracies_and_m_fastest_lines() {
    let data = HrDat {
        header: "Created on 1Jan2026 at 00:00:00".to_string(),
        num_wann: 2,
        r_vectors: vec![[0, 0, 0], [1, 0, 0]],
        degeneracies: vec![1, 2],
        hoppings: vec![matrix(2, 0.5), matrix(2, 1.5)],
    };
    let mut bytes = Vec::new();
    write_hr_dat(&mut bytes, &data).unwrap();
    let text = String::from_utf8(bytes).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], "Created on 1Jan2026 at 00:00:00");
    assert_eq!(lines[1], "2");
    assert_eq!(lines[2], "2");
    assert_eq!(lines[3], "1 2");
    let first: Vec<&str> = lines[4].split_whitespace().collect();
    assert_eq!(&first[0..5], &["0", "0", "0", "1", "1"]);
    assert!((first[5].parse::<f64>().unwrap() - 0.5).abs() < 1e-15);
    assert!((first[6].parse::<f64>().unwrap() + 0.5).abs() < 1e-15);
    // m is fastest: the next line is (m=2, n=1).
    let second: Vec<&str> = lines[5].split_whitespace().collect();
    assert_eq!(&second[3..5], &["2", "1"]);
    assert_eq!(lines.len(), 4 + 2 * 2 * 2);
}

#[test]
fn hr_dat_wraps_degeneracy_block_at_fifteen_entries() {
    let r_vectors: Vec<[i32; 3]> = (0..16).map(|index| [index, 0, 0]).collect();
    let data = HrDat {
        header: "hr".to_string(),
        num_wann: 1,
        degeneracies: vec![1; 16],
        hoppings: (0..16).map(|index| matrix(1, index as f64)).collect(),
        r_vectors,
    };
    let mut bytes = Vec::new();
    write_hr_dat(&mut bytes, &data).unwrap();
    let text = String::from_utf8(bytes).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[3].split_whitespace().count(), 15);
    assert_eq!(lines[4].split_whitespace().count(), 1);
    assert_eq!(lines.len(), 5 + 16);
}

#[test]
fn hr_dat_rejects_inconsistent_shapes() {
    let data = HrDat {
        header: "hr".to_string(),
        num_wann: 2,
        r_vectors: vec![[0, 0, 0]],
        degeneracies: vec![1, 1],
        hoppings: vec![matrix(2, 0.0)],
    };
    let mut bytes = Vec::new();
    match write_hr_dat(&mut bytes, &data) {
        Err(WannierError::DimensionMismatch { context, .. }) => {
            assert_eq!(context, "hr.dat degeneracies");
        }
        other => panic!("expected shape error, got {other:?}"),
    }
}

#[test]
fn hr_dat_round_trip_reads_what_was_written() {
    let original = HrDat {
        header: "round trip".to_string(),
        num_wann: 2,
        r_vectors: vec![[0, 0, 0], [1, 0, 0], [-1, 0, 0]],
        degeneracies: vec![1, 1, 1],
        hoppings: vec![matrix(2, 0.5), matrix(2, 1.5), matrix(2, -0.5)],
    };
    let mut bytes = Vec::new();
    write_hr_dat(&mut bytes, &original).unwrap();
    let parsed = read_hr_dat(Cursor::new(bytes)).unwrap();
    assert_eq!(parsed, original);
}

#[test]
fn hr_dat_reads_degeneracies_across_lines() {
    let text = "header\n1\n2\n1\n2\n\
        0 0 0 1 1 1.0 0.0\n\
        1 0 0 1 1 2.0 0.0\n";
    let parsed = read_hr_dat(Cursor::new(text)).unwrap();
    assert_eq!(parsed.degeneracies, vec![1, 2]);
    assert_eq!(parsed.r_vectors, vec![[0, 0, 0], [1, 0, 0]]);
    assert_eq!(parsed.hoppings[0].get(0, 0), complex(1.0, 0.0));
    assert_eq!(parsed.hoppings[1].get(0, 0), complex(2.0, 0.0));
}

#[test]
fn hr_dat_rejects_malformed_and_incomplete_input() {
    let bad_header = "header\n2\n";
    match read_hr_dat(Cursor::new(bad_header)) {
        Err(WannierError::Parse {
            file, line, kind, ..
        }) => {
            assert_eq!(file, "hr");
            assert_eq!(line, 2);
            assert_eq!(kind, ParseErrorKind::UnexpectedEof);
        }
        other => panic!("expected parse error, got {other:?}"),
    }

    let missing = "header\n1\n2\n1 1\n0 0 0 1 1 1.0 0.0\n";
    match read_hr_dat(Cursor::new(missing)) {
        Err(WannierError::Parse { file, kind, .. }) => {
            assert_eq!(file, "hr");
            assert_eq!(kind, ParseErrorKind::MissingEntry);
        }
        other => panic!("expected missing entry, got {other:?}"),
    }

    let extra = "header\n1\n1\n1\n0 0 0 1 1 1.0 0.0\n0 0 0 1 1 2.0 0.0\n";
    match read_hr_dat(Cursor::new(extra)) {
        Err(WannierError::Parse { file, kind, .. }) => {
            assert_eq!(file, "hr");
            assert_eq!(kind, ParseErrorKind::UnexpectedContent);
        }
        other => panic!("expected trailing content error, got {other:?}"),
    }

    let duplicate = "header\n2\n1\n1\n\
        0 0 0 1 1 1.0 0.0\n\
        0 0 0 1 1 2.0 0.0\n\
        0 0 0 1 2 3.0 0.0\n\
        0 0 0 2 2 4.0 0.0\n";
    match read_hr_dat(Cursor::new(duplicate)) {
        Err(WannierError::Parse { file, kind, .. }) => {
            assert_eq!(file, "hr");
            assert_eq!(kind, ParseErrorKind::DuplicateEntry);
        }
        other => panic!("expected duplicate entry, got {other:?}"),
    }

    let bad_index = "header\n1\n1\n1\n0 0 0 2 1 1.0 0.0\n";
    match read_hr_dat(Cursor::new(bad_index)) {
        Err(WannierError::Parse { file, kind, .. }) => {
            assert_eq!(file, "hr");
            assert_eq!(kind, ParseErrorKind::InvalidIndex);
        }
        other => panic!("expected invalid index, got {other:?}"),
    }

    let non_finite = "header\n1\n1\n1\n0 0 0 1 1 NaN 0.0\n";
    match read_hr_dat(Cursor::new(non_finite)) {
        Err(WannierError::Parse { file, line, kind }) => {
            assert_eq!(file, "hr");
            assert_eq!(line, 5);
            assert_eq!(kind, ParseErrorKind::InvalidValue);
        }
        other => panic!("expected non-finite error, got {other:?}"),
    }
}

#[test]
fn hr_dat_rejects_zero_degeneracy_and_duplicate_r() {
    let zero = "header\n1\n1\n0\n0 0 0 1 1 1.0 0.0\n";
    match read_hr_dat(Cursor::new(zero)) {
        Err(WannierError::Parse { file, kind, .. }) => {
            assert_eq!(file, "hr");
            assert_eq!(kind, ParseErrorKind::InvalidValue);
        }
        other => panic!("expected invalid value, got {other:?}"),
    }
    let duplicate_r = "header\n1\n2\n1 1\n\
        0 0 0 1 1 1.0 0.0\n\
        0 0 0 1 1 2.0 0.0\n";
    match read_hr_dat(Cursor::new(duplicate_r)) {
        Err(WannierError::Parse { file, kind, .. }) => {
            assert_eq!(file, "hr");
            assert_eq!(kind, ParseErrorKind::DuplicateEntry);
        }
        other => panic!("expected duplicate R error, got {other:?}"),
    }
}

#[test]
fn hr_dat_reads_hand_written_fixed_width_fixture() {
    let text = "Created on 1Jan2026 at 00:00:00\n\
2\n\
2\n\
 1 2\n\
    0    0    0    1    1    0.500000    0.000000\n\
    0    0    0    2    1    0.000000   -0.250000\n\
    0    0    0    1    2    0.000000    0.250000\n\
    0    0    0    2    2   -0.500000    0.000000\n\
    1    0    0    1    1    0.125000    0.000000\n\
    1    0    0    2    1    0.000000    0.062500\n\
    1    0    0    1    2    0.000000   -0.062500\n\
    1    0    0    2    2   -0.125000    0.000000\n";
    let parsed = read_hr_dat(Cursor::new(text)).unwrap();
    assert_eq!(parsed.header, "Created on 1Jan2026 at 00:00:00");
    assert_eq!(parsed.num_wann, 2);
    assert_eq!(parsed.r_vectors, vec![[0, 0, 0], [1, 0, 0]]);
    assert_eq!(parsed.degeneracies, vec![1, 2]);
    assert_eq!(parsed.hoppings[0].get(0, 0), complex(0.5, 0.0));
    assert_eq!(parsed.hoppings[0].get(1, 0), complex(0.0, -0.25));
    assert_eq!(parsed.hoppings[0].get(0, 1), complex(0.0, 0.25));
    assert_eq!(parsed.hoppings[0].get(1, 1), complex(-0.5, 0.0));
    assert_eq!(parsed.hoppings[1].get(0, 0), complex(0.125, 0.0));
    assert_eq!(parsed.hoppings[1].get(1, 0), complex(0.0, 0.0625));
    assert_eq!(parsed.hoppings[1].get(0, 1), complex(0.0, -0.0625));
    assert_eq!(parsed.hoppings[1].get(1, 1), complex(-0.125, 0.0));
}
