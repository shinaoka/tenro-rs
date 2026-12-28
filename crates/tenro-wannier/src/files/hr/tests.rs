use tenferro_tensor::Complex64;

use super::{HrDat, write_hr_dat};
use crate::{ComplexMatrix, WannierError};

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
