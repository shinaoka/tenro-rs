use super::{Shell, ShellSearchOptions, Shells, find_shells};
use crate::WannierError;

fn axes(scale: f64) -> Vec<[f64; 3]> {
    vec![
        [scale, 0.0, 0.0],
        [-scale, 0.0, 0.0],
        [0.0, scale, 0.0],
        [0.0, -scale, 0.0],
        [0.0, 0.0, scale],
        [0.0, 0.0, -scale],
    ]
}

#[test]
fn cubic_first_shell_has_weight_two() {
    let shells = find_shells(&axes(0.5), &ShellSearchOptions::default()).unwrap();
    assert_eq!(shells.shells().len(), 1);
    assert_eq!(shells.n_links(), 6);
    assert!((shells.shells()[0].weight - 2.0).abs() < 1e-12);
    assert!(shells.completeness_residual() < 1e-12);
    shells.check_completeness(1e-12).unwrap();
}

#[test]
fn orthorhombic_shells_are_added_in_length_order() {
    let candidates = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, -2.0, 0.0],
        [0.0, 0.0, 3.0],
        [0.0, 0.0, -3.0],
    ];
    let shells = find_shells(&candidates, &ShellSearchOptions::default()).unwrap();
    assert_eq!(shells.shells().len(), 3);
    let weights: Vec<f64> = shells.shells().iter().map(|shell| shell.weight).collect();
    assert!((weights[0] - 0.5).abs() < 1e-12);
    assert!((weights[1] - 0.125).abs() < 1e-12);
    assert!((weights[2] - 1.0 / 18.0).abs() < 1e-12);
    assert!(shells.completeness_residual() < 1e-12);
}

#[test]
fn linearly_dependent_shell_is_discarded() {
    let candidates = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [-2.0, 0.0, 0.0],
        [0.0, 3.0, 0.0],
        [0.0, -3.0, 0.0],
        [0.0, 0.0, 4.0],
        [0.0, 0.0, -4.0],
    ];
    let shells = find_shells(&candidates, &ShellSearchOptions::default()).unwrap();
    assert_eq!(shells.shells().len(), 3);
    let lengths: Vec<f64> = shells
        .shells()
        .iter()
        .map(|shell| {
            let b = shell.vectors[0];
            (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt()
        })
        .collect();
    assert_eq!(lengths, vec![1.0, 3.0, 4.0]);
    assert!(shells.completeness_residual() < 1e-12);
}

#[test]
fn shell_search_fails_when_limit_is_too_small() {
    let candidates = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, -2.0, 0.0],
        [0.0, 0.0, 3.0],
        [0.0, 0.0, -3.0],
    ];
    let options = ShellSearchOptions {
        max_shells: 2,
        ..ShellSearchOptions::default()
    };
    match find_shells(&candidates, &options) {
        Err(WannierError::ShellSearchFailed { shells_tried, .. }) => {
            assert_eq!(shells_tried, 2);
        }
        other => panic!("expected ShellSearchFailed, got {other:?}"),
    }
}

#[test]
fn incomplete_manual_shells_are_reported() {
    let shells = Shells::new(vec![Shell {
        vectors: vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
        weight: 0.5,
    }])
    .unwrap();
    assert!((shells.completeness_residual() - 1.0).abs() < 1e-12);
    match shells.check_completeness(1e-5) {
        Err(WannierError::IncompleteShells { max_residual }) => {
            assert!((max_residual - 1.0).abs() < 1e-12);
        }
        other => panic!("expected IncompleteShells, got {other:?}"),
    }
}

#[test]
fn rejects_zero_and_non_finite_vectors() {
    assert!(matches!(
        find_shells(&[[0.0, 0.0, 0.0]], &ShellSearchOptions::default()),
        Err(WannierError::InvalidInput { .. })
    ));
    assert!(matches!(
        find_shells(&[[f64::NAN, 0.0, 0.0]], &ShellSearchOptions::default()),
        Err(WannierError::NonFinite { .. })
    ));
}

#[test]
fn find_shells_rejects_unpaired_vectors() {
    let candidates = vec![
        [0.5, 0.0, 0.0],
        [-0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, -0.5, 0.0],
        [0.0, 0.0, 0.5],
    ];
    match find_shells(&candidates, &ShellSearchOptions::default()) {
        Err(WannierError::MissingOppositeVector { shell, b }) => {
            assert_eq!(shell, 0);
            assert_eq!(b, [0.0, 0.0, 0.5]);
        }
        other => panic!("expected MissingOppositeVector, got {other:?}"),
    }
}

#[test]
fn stray_farther_vector_beyond_max_shells_is_ignored() {
    let mut candidates = axes(0.5);
    candidates.push([2.0, 0.0, 0.0]);
    let options = ShellSearchOptions {
        max_shells: 1,
        ..ShellSearchOptions::default()
    };
    let shells = find_shells(&candidates, &options).unwrap();
    assert_eq!(shells.shells().len(), 1);
    assert_eq!(shells.n_links(), 6);
}
