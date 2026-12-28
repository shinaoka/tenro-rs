use std::f64::consts::PI;

use tenro_crystal::{
    FullMesh, KList, KMeshError, Path, ReciprocalRotation, Representatives, UniformMesh, WEIGHT_TOL,
};

fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected}, got {actual} (tol {tol})"
    );
}

fn assert_vec_close(actual: [f64; 3], expected: [f64; 3], tol: f64) {
    for axis in 0..3 {
        assert_close(actual[axis], expected[axis], tol);
    }
}

fn cubic_rotations() -> Vec<ReciprocalRotation> {
    let permutations = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut rotations = Vec::new();
    for permutation in permutations {
        for signs in 0..8_u32 {
            let mut matrix = [[0_i32; 3]; 3];
            for row in 0..3 {
                let sign = if (signs >> row) & 1 == 0 { 1 } else { -1 };
                matrix[row][permutation[row]] = sign;
            }
            rotations.push(ReciprocalRotation::new(matrix));
        }
    }
    assert_eq!(rotations.len(), 48);
    rotations
}

#[test]
fn uniform_mesh_points_and_weights() {
    let mesh = UniformMesh::new([2, 3, 4], [0.0, 0.0, 0.0]).unwrap();
    assert_eq!(mesh.len(), 24);
    assert_close(mesh.weight(), 1.0 / 24.0, 1e-15);
    let points: Vec<[f64; 3]> = mesh.points().collect();
    assert_eq!(points.len(), 24);
    assert_vec_close(points[0], [0.0, 0.0, 0.0], 1e-15);
    assert_vec_close(points[1], [0.0, 0.0, 0.25], 1e-15);
    assert_vec_close(points[4], [0.0, 1.0 / 3.0, 0.0], 1e-15);
    assert_vec_close(points[12], [0.5, 0.0, 0.0], 1e-15);
    let weight_sum: f64 = points.iter().map(|_| mesh.weight()).sum();
    assert_close(weight_sum, 1.0, 1e-14);

    let full = FullMesh::uniform(mesh.clone());
    assert_eq!(full.len(), 24);
    assert_eq!(full.uniform_mesh(), Some(&mesh));
    assert_close(full.weight_sum(), 1.0, WEIGHT_TOL);
}

#[test]
fn shifted_mesh_matches_grid_step_convention() {
    let mesh = UniformMesh::new([2, 3, 4], [0.5, 0.0, 0.5]).unwrap();
    let points: Vec<[f64; 3]> = mesh.points().collect();
    assert_vec_close(points[0], [0.25, 0.0, 0.125], 1e-15);
    assert_vec_close(points[1], [0.25, 0.0, 0.375], 1e-15);
    assert_vec_close(points[4], [0.25, 1.0 / 3.0, 0.125], 1e-15);
    assert_vec_close(points[12], [0.75, 0.0, 0.125], 1e-15);
    assert!(
        points
            .iter()
            .all(|point| point[0] != 0.0 && point[2] != 0.0)
    );
}

#[test]
fn shift_is_normalized_modulo_one() {
    let mesh = UniformMesh::new([1, 1, 1], [1.0, -0.5, 2.25]).unwrap();
    let shift = mesh.shift();
    assert_close(shift[0], 0.0, 1e-15);
    assert_close(shift[1], 0.5, 1e-15);
    assert_close(shift[2], 0.25, 1e-15);
    let point = mesh.points().next().unwrap();
    assert_vec_close(point, [0.0, 0.5, 0.25], 1e-15);
}

#[test]
fn uniform_mesh_rejects_bad_dimensions_and_shift() {
    assert_eq!(
        UniformMesh::new([0, 2, 2], [0.0; 3]),
        Err(KMeshError::ZeroDimension { axis: 0 })
    );
    assert_eq!(
        UniformMesh::new([2, 2, 0], [0.0; 3]),
        Err(KMeshError::ZeroDimension { axis: 2 })
    );
    assert_eq!(
        UniformMesh::new([2, 2, 2], [0.0, f64::NAN, 0.0]),
        Err(KMeshError::NonFiniteShift { axis: 1 })
    );
}

#[test]
fn classify_explicit_recognizes_shuffled_uniform_mesh() {
    let mesh = UniformMesh::new([4, 6, 4], [0.5, 0.5, 0.5]).unwrap();
    let mut points: Vec<[f64; 3]> = mesh.points().collect();
    let weights = vec![mesh.weight(); points.len()];
    points.reverse();
    let list = KList::classify_explicit(&points, Some(&weights)).unwrap();
    assert!(matches!(list, KList::FullMesh(_)));
    assert_eq!(list.len(), 96);
    let KList::FullMesh(full) = list else {
        panic!("expected a full mesh");
    };
    let detected = full.uniform_mesh().unwrap();
    assert_eq!(detected.dims(), [4, 6, 4]);
    for axis in 0..3 {
        assert_close(detected.shift()[axis], 0.5, 1e-12);
    }
    assert_close(full.weight_sum(), 1.0, WEIGHT_TOL);
}

#[test]
fn classify_explicit_without_weights_uses_equal_weights() {
    let mesh = UniformMesh::new([3, 2, 2], [0.5, 0.0, 0.0]).unwrap();
    let points: Vec<[f64; 3]> = mesh.points().collect();
    let list = KList::classify_explicit(&points, None).unwrap();
    let KList::FullMesh(full) = list else {
        panic!("expected a full mesh");
    };
    let detected = full.uniform_mesh().unwrap();
    assert_eq!(detected.dims(), [3, 2, 2]);
    assert_close(detected.shift()[0], 0.5, 1e-12);
    for point in full.points() {
        assert_close(point.weight, 1.0 / 12.0, 1e-15);
    }
}

#[test]
fn explicit_ambiguous_and_malformed_lists_are_rejected() {
    let ambiguous_points = [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]];
    let ambiguous_weights = [1.0 / 3.0; 3];
    assert_eq!(
        KList::classify_explicit(&ambiguous_points, Some(&ambiguous_weights)),
        Err(KMeshError::AmbiguousList)
    );

    let duplicate = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    assert_eq!(
        KList::classify_explicit(&duplicate, None),
        Err(KMeshError::DuplicatePoint {
            first: 0,
            second: 1
        })
    );

    let bad_sum = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]];
    assert_eq!(
        KList::classify_explicit(&bad_sum, Some(&[0.2, 0.2])),
        Err(KMeshError::WeightsNotNormalized { sum: 0.4 })
    );

    let bad_length = KList::classify_explicit(&bad_sum, Some(&[1.0]));
    assert_eq!(
        bad_length,
        Err(KMeshError::WeightsLengthMismatch {
            points: 2,
            weights: 1
        })
    );

    let negative = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]];
    assert_eq!(
        KList::classify_explicit(&negative, Some(&[-0.5, 1.5])),
        Err(KMeshError::NonPositiveWeight {
            index: 0,
            weight: -0.5
        })
    );

    let non_finite = [[f64::NAN, 0.0, 0.0]];
    assert_eq!(
        KList::classify_explicit(&non_finite, None),
        Err(KMeshError::NonFiniteCoordinate)
    );

    assert_eq!(
        KList::classify_explicit(&[], None),
        Err(KMeshError::EmptyList)
    );
}

#[test]
fn explicit_full_list_without_symmetrization_is_allowed_only_when_declared() {
    let points = [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]];
    let weights = [0.25, 0.75];
    let full = FullMesh::from_explicit(&points, &weights).unwrap();
    assert_eq!(full.len(), 2);
    assert_eq!(full.uniform_mesh(), None);
    assert_close(full.weight_sum(), 1.0, WEIGHT_TOL);
    let list = KList::FullMesh(full);
    assert!(matches!(list, KList::FullMesh(_)));
}

#[test]
fn representatives_validate_weights_and_duplicates() {
    let reps = Representatives::new([
        ([0.0, 0.0, 0.0], 1.0 / 8.0),
        ([0.5, 0.0, 0.0], 3.0 / 8.0),
        ([0.5, 0.5, 0.0], 3.0 / 8.0),
        ([0.5, 0.5, 0.5], 1.0 / 8.0),
    ])
    .unwrap();
    assert_eq!(reps.len(), 4);
    assert_close(reps.weight_sum(), 1.0, WEIGHT_TOL);
    let list = KList::Representatives(reps);
    assert!(matches!(list, KList::Representatives(_)));
    assert_eq!(list.len(), 4);

    assert_eq!(Representatives::new(Vec::new()), Err(KMeshError::EmptyList));
    assert_eq!(
        Representatives::new([([0.0, 0.0, 0.0], 0.5), ([1.0, 0.0, 0.0], 0.5)]),
        Err(KMeshError::DuplicatePoint {
            first: 0,
            second: 1
        })
    );
    assert_eq!(
        Representatives::new([([0.0, 0.0, 0.0], 0.9)]),
        Err(KMeshError::WeightsNotNormalized { sum: 0.9 })
    );
    assert_eq!(
        Representatives::new([([0.0, 0.0, 0.0], 0.0)]),
        Err(KMeshError::NonPositiveWeight {
            index: 0,
            weight: 0.0
        })
    );
}

#[test]
fn representatives_expand_to_full_uniform_mesh() {
    let reps = Representatives::new([
        ([0.0, 0.0, 0.0], 1.0 / 8.0),
        ([0.5, 0.0, 0.0], 3.0 / 8.0),
        ([0.5, 0.5, 0.0], 3.0 / 8.0),
        ([0.5, 0.5, 0.5], 1.0 / 8.0),
    ])
    .unwrap();
    let rotations = cubic_rotations();
    let expanded = reps.expand(&rotations).unwrap();
    assert_eq!(expanded.len(), 8);
    let uniform = expanded.uniform_mesh().unwrap();
    assert_eq!(uniform.dims(), [2, 2, 2]);
    for axis in 0..3 {
        assert_close(uniform.shift()[axis], 0.0, 1e-12);
    }
    for point in expanded.points() {
        assert_close(point.weight, 1.0 / 8.0, 1e-14);
    }
    assert_close(expanded.weight_sum(), 1.0, WEIGHT_TOL);
}

#[test]
fn rotation_wraps_fractional_coordinates() {
    let inversion = ReciprocalRotation::new([[-1, 0, 0], [0, -1, 0], [0, 0, -1]]);
    let image = inversion.apply([0.25, 0.5, 0.0]);
    assert_vec_close(image, [0.75, 0.5, 0.0], 1e-15);
    assert_vec_close(
        ReciprocalRotation::IDENTITY.apply([0.125, 0.25, 0.375]),
        [0.125, 0.25, 0.375],
        1e-15,
    );
}

#[test]
fn path_is_a_distinct_kind_without_weights() {
    let path = Path::new([[0.0, 0.0, 0.0], [-0.25, 0.5, 1.25]]).unwrap();
    assert_eq!(path.len(), 2);
    assert_vec_close(path.points()[0], [0.0, 0.0, 0.0], 1e-15);
    assert_vec_close(path.points()[1], [-0.25, 0.5, 1.25], 1e-15);
    let list = KList::Path(path);
    assert!(matches!(list, KList::Path(_)));
    assert_eq!(list.len(), 2);
    let segment = Path::new([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]).unwrap();
    assert_vec_close(segment.points()[0], [0.0, 0.0, 0.0], 1e-15);
    assert_vec_close(segment.points()[1], [1.0, 0.0, 0.0], 1e-15);
    assert_eq!(Path::new(Vec::new()), Err(KMeshError::EmptyList));
    assert_eq!(
        Path::new([[f64::INFINITY, 0.0, 0.0]]),
        Err(KMeshError::NonFiniteCoordinate)
    );
}

#[test]
fn weights_sum_to_one_for_cubic_and_shifted_meshes() {
    for shift in [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.0, 0.5]] {
        let mesh = UniformMesh::new([4, 6, 4], shift).unwrap();
        let full = FullMesh::uniform(mesh);
        assert_close(full.weight_sum(), 1.0, WEIGHT_TOL);
    }
}

#[test]
fn near_boundary_points_are_not_falsely_merged() {
    let reps =
        Representatives::new([([0.8e-9, 0.0, 0.0], 0.5), ([-0.8e-9, 0.0, 0.0], 0.5)]).unwrap();
    assert_eq!(reps.len(), 2);
    assert_eq!(
        Representatives::new([([0.0, 0.0, 0.0], 0.5), ([-0.5e-9, 0.0, 0.0], 0.5)]),
        Err(KMeshError::DuplicatePoint {
            first: 0,
            second: 1
        })
    );
}

fn circular_distance(a: f64, b: f64) -> f64 {
    let diff = (a - b).abs();
    diff.min(1.0 - diff)
}

fn same_point(a: [f64; 3], b: [f64; 3]) -> bool {
    (0..3).all(|axis| circular_distance(a[axis], b[axis]) <= 1e-9)
}

fn find_point(points: &[[f64; 3]], target: [f64; 3]) -> usize {
    points
        .iter()
        .position(|point| same_point(*point, target))
        .expect("image must be a mesh point")
}

fn sign_flip_rotations() -> Vec<ReciprocalRotation> {
    let mut rotations = Vec::new();
    for signs in 0..8_u32 {
        let mut matrix = [[0_i32; 3]; 3];
        for (axis, row) in matrix.iter_mut().enumerate() {
            row[axis] = if (signs >> axis) & 1 == 0 { 1 } else { -1 };
        }
        rotations.push(ReciprocalRotation::new(matrix));
    }
    rotations
}

fn orbits(points: &[[f64; 3]], rotations: &[ReciprocalRotation]) -> Vec<Vec<usize>> {
    let mut visited = vec![false; points.len()];
    let mut out = Vec::new();
    for start in 0..points.len() {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let mut orbit = vec![start];
        let mut stack = vec![start];
        while let Some(current) = stack.pop() {
            for rotation in rotations {
                let image = rotation.apply(points[current]);
                let index = find_point(points, image);
                if !visited[index] {
                    visited[index] = true;
                    orbit.push(index);
                    stack.push(index);
                }
            }
        }
        orbit.sort_unstable();
        out.push(orbit);
    }
    out
}

fn representatives_from_orbits(points: &[[f64; 3]], orbits: &[Vec<usize>]) -> Representatives {
    let count = points.len() as f64;
    Representatives::new(
        orbits
            .iter()
            .map(|orbit| (points[orbit[0]], orbit.len() as f64 / count)),
    )
    .unwrap()
}

fn symmetric_function(k: [f64; 3]) -> f64 {
    (2.0 * PI * k[0]).cos() + (2.0 * PI * k[1]).cos() + (2.0 * PI * k[2]).cos()
}

#[test]
fn unequal_weights_are_not_a_uniform_mesh() {
    let points = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]];
    let weights = [0.25, 0.75];
    assert_eq!(
        KList::classify_explicit(&points, Some(&weights)),
        Err(KMeshError::AmbiguousList)
    );

    let full = FullMesh::from_explicit(&points, &weights).unwrap();
    assert_eq!(full.uniform_mesh(), None);
    assert_close(full.points()[0].weight, 0.25, 1e-15);
    assert_close(full.points()[1].weight, 0.75, 1e-15);

    let reps = Representatives::new([
        ([0.0, 0.0, 0.0], 0.25),
        ([0.5, 0.0, 0.0], 0.25),
        ([0.5, 0.5, 0.0], 0.25),
        ([0.5, 0.5, 0.5], 0.25),
    ])
    .unwrap();
    let expanded = reps.expand(&cubic_rotations()).unwrap();
    assert_eq!(expanded.len(), 8);
    assert_eq!(expanded.uniform_mesh(), None);
    assert_close(expanded.weight_sum(), 1.0, WEIGHT_TOL);
    assert!(
        expanded
            .points()
            .iter()
            .any(|point| (point.weight - 1.0 / 12.0).abs() < 1e-12)
    );
}

#[test]
fn classify_explicit_rejects_non_gamma_or_half_shifted_lists() {
    let single = [[0.25, 0.25, 0.25]];
    assert_eq!(
        KList::classify_explicit(&single, None),
        Err(KMeshError::AmbiguousList)
    );
    assert_eq!(
        KList::classify_explicit(&single, Some(&[1.0])),
        Err(KMeshError::AmbiguousList)
    );

    let two = [[0.25, 0.25, 0.0], [0.25, 0.25, 0.5]];
    assert_eq!(
        KList::classify_explicit(&two, Some(&[0.5, 0.5])),
        Err(KMeshError::AmbiguousList)
    );

    let explicit = FullMesh::from_explicit(&two, &[0.5, 0.5]).unwrap();
    assert_eq!(explicit.len(), 2);
    assert_close(explicit.weight_sum(), 1.0, WEIGHT_TOL);
}

#[test]
fn rounded_mesh_coordinates_are_rejected_not_snapped() {
    let coords = [0.0, 0.33333333, 0.66666667];
    let mut points = Vec::new();
    for &x in &coords {
        for &y in &coords {
            points.push([x, y, 0.0]);
        }
    }
    assert_eq!(
        KList::classify_explicit(&points, None),
        Err(KMeshError::AmbiguousList)
    );

    let weights = vec![1.0 / points.len() as f64; points.len()];
    let explicit = FullMesh::from_explicit(&points, &weights).unwrap();
    assert_eq!(explicit.uniform_mesh(), None);

    let reps = Representatives::new(
        points
            .iter()
            .map(|&point| (point, 1.0 / points.len() as f64)),
    )
    .unwrap();
    let expanded = reps.expand(&[ReciprocalRotation::IDENTITY]).unwrap();
    assert_eq!(expanded.uniform_mesh(), None);
}

#[test]
fn expand_rejects_non_unimodular_rotations() {
    let reps = Representatives::new([([0.25, 0.0, 0.0], 1.0)]).unwrap();
    let zero = ReciprocalRotation::new([[0; 3]; 3]);
    assert_eq!(
        reps.expand(&[zero]),
        Err(KMeshError::InvalidRotation { index: 0 })
    );
    let doubled = ReciprocalRotation::new([[2, 0, 0], [0, 1, 0], [0, 0, 1]]);
    assert_eq!(
        reps.expand(&[ReciprocalRotation::IDENTITY, doubled]),
        Err(KMeshError::InvalidRotation { index: 1 })
    );
}

#[test]
fn expand_reports_representative_indices_for_overlapping_stars() {
    let reps = Representatives::new([([0.25, 0.0, 0.0], 0.5), ([0.75, 0.0, 0.0], 0.5)]).unwrap();
    let inversion = ReciprocalRotation::new([[-1, 0, 0], [0, -1, 0], [0, 0, -1]]);
    assert_eq!(
        reps.expand(&[inversion]),
        Err(KMeshError::DuplicatePoint {
            first: 0,
            second: 1
        })
    );
}

#[test]
fn symmetric_sum_matches_between_representatives_and_full_mesh() {
    let rotations = sign_flip_rotations();
    for shift in [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.0, 0.5]] {
        let mesh = UniformMesh::new([4, 6, 4], shift).unwrap();
        let points: Vec<[f64; 3]> = mesh.points().collect();
        let orbits = orbits(&points, &rotations);
        let reps = representatives_from_orbits(&points, &orbits);

        let full_sum = points
            .iter()
            .map(|&point| symmetric_function(point))
            .sum::<f64>()
            / points.len() as f64;
        let representative_sum: f64 = reps
            .points()
            .iter()
            .map(|point| point.weight * symmetric_function(point.frac))
            .sum();
        assert_close(representative_sum, full_sum, 1e-12);

        let expanded = reps.expand(&rotations).unwrap();
        assert_eq!(expanded.len(), points.len());
        let uniform = expanded.uniform_mesh().unwrap();
        assert_eq!(uniform.dims(), [4, 6, 4]);
        for (axis, &expected_shift) in shift.iter().enumerate() {
            assert_close(uniform.shift()[axis], expected_shift, 1e-12);
        }
        for point in expanded.points() {
            assert_close(point.weight, mesh.weight(), WEIGHT_TOL);
        }
        let expanded_sum: f64 = expanded
            .points()
            .iter()
            .map(|point| point.weight * symmetric_function(point.frac))
            .sum();
        assert_close(expanded_sum, full_sum, 1e-12);
    }
}

#[test]
fn expansion_under_smaller_group_matches_orbits_and_symmetric_sum() {
    let r90 = ReciprocalRotation::new([[0, -1, 0], [1, 0, 0], [0, 0, 1]]);
    let r180 = ReciprocalRotation::new([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]);
    let r270 = ReciprocalRotation::new([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]);
    let rotations = vec![r90, r180, r270];
    let mesh = UniformMesh::new([4, 4, 4], [0.0, 0.0, 0.0]).unwrap();
    let points: Vec<[f64; 3]> = mesh.points().collect();
    let orbits = orbits(&points, &rotations);
    let quarter_orbit = orbits
        .iter()
        .find(|orbit| {
            orbit
                .iter()
                .any(|&index| same_point(points[index], [0.25, 0.0, 0.0]))
        })
        .unwrap();
    assert_eq!(quarter_orbit.len(), 4);

    let reps = representatives_from_orbits(&points, &orbits);
    let full_sum = points
        .iter()
        .map(|&point| symmetric_function(point))
        .sum::<f64>()
        / points.len() as f64;
    let representative_sum: f64 = reps
        .points()
        .iter()
        .map(|point| point.weight * symmetric_function(point.frac))
        .sum();
    assert_close(representative_sum, full_sum, 1e-12);

    let expanded = reps.expand(&rotations).unwrap();
    assert_eq!(expanded.len(), points.len());
    assert_eq!(expanded.uniform_mesh().unwrap().dims(), [4, 4, 4]);
    let expanded_sum: f64 = expanded
        .points()
        .iter()
        .map(|point| point.weight * symmetric_function(point.frac))
        .sum();
    assert_close(expanded_sum, full_sum, 1e-12);
}
