use super::*;

#[test]
fn standard_box_line_counts_and_boundary() {
    let sphere = GSphere::new([16, 16, 16], GSphere::standard_radius([16, 16, 16])).unwrap();
    assert!(sphere.n_g() > 0);
    let err = GSphere::new([16, 16, 16], 4.0).unwrap_err();
    assert!(matches!(err, FftBenchError::AliasingBoundary { .. }));
}
