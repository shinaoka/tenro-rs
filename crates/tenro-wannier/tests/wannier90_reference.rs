use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use tenro_crystal::{Matrix3, UniformMesh};
use tenro_wannier::disentangle::{
    BandSelection, DisentanglementOptions, band_selection_from_windows, disentangle,
};
use tenro_wannier::files::{
    Eig, HrDat, Nnkp, read_amn, read_eig, read_hr_dat, read_mmn, read_nnkp,
};
use tenro_wannier::interpolation::{ImageOptions, WannierHamiltonian};
use tenro_wannier::localization::LocalizationOptions;
use tenro_wannier::shells::{ShellSearchOptions, find_shells};
use tenro_wannier::{ComplexMatrix, WannierError};

const A: f64 = 5.0;
const N: usize = 4;
const TAU: f64 = std::f64::consts::TAU;

fn reference_dir(case: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/reference/wannier90")
        .join(case)
}

struct Reference {
    eig: Eig,
    hr: HrDat,
    shells: tenro_wannier::shells::Shells,
    n_k: usize,
    overlaps: Vec<ComplexMatrix>,
    neighbors: Vec<usize>,
    projections: Vec<ComplexMatrix>,
}

fn read_file<T>(path: &Path, f: impl FnOnce(File) -> Result<T, WannierError>) -> T {
    let file = File::open(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    f(file).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn b_vector(nnkp: &Nnkp, k: usize, neighbor: usize, g: [i32; 3]) -> [f64; 3] {
    let kf = nnkp.kpoints[k];
    let kpf = nnkp.kpoints[neighbor];
    let scale = TAU / nnkp.real_lattice[0][0];
    [
        scale * (kpf[0] - kf[0] + f64::from(g[0])),
        scale * (kpf[1] - kf[1] + f64::from(g[1])),
        scale * (kpf[2] - kf[2] + f64::from(g[2])),
    ]
}

fn load_case(case: &str) -> Reference {
    let dir = reference_dir(case);
    let nnkp = read_file(&dir.join("seed.nnkp"), read_nnkp);
    let mmn = read_file(&dir.join("seed.mmn"), read_mmn);
    let amn = read_file(&dir.join("seed.amn"), read_amn);
    let eig = read_file(&dir.join("seed.eig"), read_eig);
    let hr = read_file(&dir.join("seed_hr.dat"), read_hr_dat);
    let n_k = nnkp.kpoints.len();
    assert_eq!(n_k, N * N * N);
    assert_eq!(nnkp.links.len(), n_k * nnkp.nntot);
    assert_eq!(mmn.num_kpts, n_k);
    assert_eq!(mmn.num_bands, amn.num_bands);
    assert_eq!(eig.num_kpts, n_k);
    assert_eq!(eig.num_bands, mmn.num_bands);
    assert_eq!(nnkp.nntot, 6);
    assert_eq!(mmn.num_neighbors, 6);
    assert_eq!(nnkp.real_lattice[0][0], A);
    assert_eq!(nnkp.real_lattice[1][1], A);
    assert_eq!(nnkp.real_lattice[2][2], A);
    assert_eq!(hr.num_wann, 2);
    assert_eq!(amn.num_wann, 2);
    assert_eq!(amn.num_kpts, n_k);
    match case {
        "isolated" => assert_eq!(eig.num_bands, 2),
        "entangled" => assert_eq!(eig.num_bands, 3),
        _ => panic!("unknown case {case}"),
    }

    let mut candidates: Vec<[f64; 3]> = Vec::new();
    for link in &nnkp.links {
        let b = b_vector(&nnkp, link.k, link.neighbor, link.g);
        let exists = candidates
            .iter()
            .any(|other| (0..3).all(|axis| (other[axis] - b[axis]).abs() < 1.0e-8));
        if !exists {
            candidates.push(b);
        }
    }
    let shells = find_shells(&candidates, &ShellSearchOptions::default()).unwrap();
    shells.check_completeness(1.0e-8).unwrap();
    let n_links = shells.n_links();
    assert_eq!(n_links, nnkp.nntot);

    let mut block_index: HashMap<(usize, usize, [i32; 3]), usize> = HashMap::new();
    for (index, block) in mmn.blocks.iter().enumerate() {
        block_index.insert((block.k, block.kp, block.g), index);
    }
    let mut overlaps = vec![ComplexMatrix::zeros(mmn.num_bands, mmn.num_bands); n_k * n_links];
    let mut neighbors = vec![0usize; n_k * n_links];
    for link in &nnkp.links {
        let b = b_vector(&nnkp, link.k, link.neighbor, link.g);
        let link_index = shells
            .links()
            .iter()
            .position(|candidate| (0..3).all(|axis| (candidate.b[axis] - b[axis]).abs() < 1.0e-8))
            .unwrap_or_else(|| panic!("{case}: link b {b:?} not in shells"));
        let index = block_index
            .get(&(link.k, link.neighbor, link.g))
            .unwrap_or_else(|| panic!("{case}: missing mmn block for link"));
        overlaps[link.k * n_links + link_index] = mmn.blocks[*index].overlap.clone();
        neighbors[link.k * n_links + link_index] = link.neighbor;
    }
    let projections = amn.values.clone();
    Reference {
        eig,
        hr,
        shells,
        n_k,
        overlaps,
        neighbors,
        projections,
    }
}

struct StoredSpreads {
    omega_i: f64,
    omega_d: f64,
    omega_od: f64,
    omega_total: f64,
    centers: Vec<[f64; 3]>,
    converged: bool,
}

fn parse_json_number(text: &str, key: &str) -> f64 {
    let marker = format!("\"{key}\":");
    let start = text.find(&marker).unwrap() + marker.len();
    let rest = text[start..].trim_start();
    let end = rest
        .find(|ch: char| {
            !(ch.is_ascii_digit() || ch == '.' || ch == '-' || ch == '+' || ch == 'e' || ch == 'E')
        })
        .unwrap();
    rest[..end].parse().unwrap()
}

fn parse_json_bool(text: &str, key: &str) -> bool {
    let marker = format!("\"{key}\":");
    let start = text.find(&marker).unwrap() + marker.len();
    let rest = text[start..].trim_start();
    rest.starts_with("true")
}

fn parse_centers(text: &str) -> Vec<[f64; 3]> {
    let marker = "\"centers_angstrom\":";
    let start = text.find(marker).unwrap() + marker.len();
    let rest = &text[start..];
    let open = rest.find('[').unwrap();
    let mut depth = 0usize;
    let mut end = 0usize;
    for (index, ch) in rest[open..].char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    end = open + index;
                    break;
                }
            }
            _ => {}
        }
    }
    let body = &rest[open + 1..end];
    let mut centers = Vec::new();
    let mut depth = 0usize;
    let mut current = String::new();
    let mut values: Vec<f64> = Vec::new();
    for ch in body.chars() {
        match ch {
            '[' => depth += 1,
            ']' => {
                if depth == 1 {
                    values.push(current.trim().parse().unwrap());
                    current.clear();
                    centers.push([values[0], values[1], values[2]]);
                    values.clear();
                }
                depth -= 1;
            }
            ',' => {
                if depth == 1 {
                    values.push(current.trim().parse().unwrap());
                    current.clear();
                }
            }
            _ => {
                if depth == 1 {
                    current.push(ch);
                }
            }
        }
    }
    centers
}

fn stored_spreads(case: &str) -> StoredSpreads {
    let path = reference_dir(case).join("spreads.json");
    let text = std::fs::read_to_string(&path).unwrap();
    StoredSpreads {
        omega_i: parse_json_number(&text, "omega_i"),
        omega_d: parse_json_number(&text, "omega_d"),
        omega_od: parse_json_number(&text, "omega_od"),
        omega_total: parse_json_number(&text, "omega_total"),
        centers: parse_centers(&text),
        converged: parse_json_bool(&text, "converged"),
    }
}

fn lattice() -> Matrix3 {
    [[A, 0.0, 0.0], [0.0, A, 0.0], [0.0, 0.0, A]]
}

#[test]
fn wannier90_isolated_reference_matches_tenro() {
    let reference = load_case("isolated");
    let stored = stored_spreads("isolated");
    assert!(stored.converged);
    let n_band = reference.eig.num_bands;
    let n_k = reference.n_k;
    let selection = BandSelection::new(
        n_k,
        n_band,
        vec![false; n_k * n_band],
        vec![false; n_k * n_band],
    )
    .unwrap();
    for k in 0..n_k {
        assert_eq!(
            (0..n_band).filter(|&b| selection.is_frozen(k, b)).count(),
            0
        );
        assert_eq!(
            (0..n_band).filter(|&b| selection.is_excluded(k, b)).count(),
            0
        );
        assert_eq!((0..n_band).filter(|&b| selection.is_free(k, b)).count(), 2);
    }
    let options = DisentanglementOptions {
        max_disentanglement_iterations: 1000,
        omega_i_tolerance: 1.0e-10,
        mixing: 0.5,
        localization: LocalizationOptions {
            max_iterations: 1000,
            gradient_tolerance: 1.0e-10,
            ..LocalizationOptions::default()
        },
    };
    let result = disentangle(
        &reference.shells,
        &reference.overlaps,
        &reference.neighbors,
        Some(&reference.projections),
        &selection,
        0,
        &options,
    )
    .unwrap();
    let mesh = UniformMesh::new([N, N, N], [0.0, 0.0, 0.0]).unwrap();
    let tenro_hamiltonian = WannierHamiltonian::from_gauge(
        lattice(),
        &mesh,
        &reference.eig.values,
        &result.unitaries,
        &ImageOptions::default(),
    )
    .unwrap();
    let w90_hamiltonian = WannierHamiltonian::from_hr_dat(&reference.hr, lattice()).unwrap();
    let kpoints: Vec<[f64; 3]> = mesh.points().collect();
    let mut max_band_diff = 0.0_f64;
    for (k_index, k) in kpoints.iter().enumerate() {
        let mut a = vec![0.0; 2];
        let mut b = vec![0.0; 2];
        tenro_hamiltonian.bands_at(*k, &mut a).unwrap();
        w90_hamiltonian.bands_at(*k, &mut b).unwrap();
        for band in 0..2 {
            max_band_diff = max_band_diff.max((a[band] - b[band]).abs());
        }
        let mut direct = [
            reference.eig.values[k_index * 2],
            reference.eig.values[k_index * 2 + 1],
        ];
        direct.sort_by(f64::total_cmp);
        for band in 0..2 {
            assert!(
                (a[band] - direct[band]).abs() < 1.0e-10,
                "isolated mesh band {k:?} band {band}: {} vs {}",
                a[band],
                direct[band]
            );
        }
    }
    // [0.5, 0.5, 0.5] is a point of the 4x4x4 mesh; the other two are off-mesh.
    let probe_points = [[0.13, 0.27, 0.41], [0.5, 0.5, 0.5], [0.125, 0.375, 0.625]];
    for k in probe_points {
        let mut a = vec![0.0; 2];
        let mut b = vec![0.0; 2];
        tenro_hamiltonian.bands_at(k, &mut a).unwrap();
        w90_hamiltonian.bands_at(k, &mut b).unwrap();
        for band in 0..2 {
            max_band_diff = max_band_diff.max((a[band] - b[band]).abs());
        }
    }
    assert!(result.converged);
    assert!((result.spread.omega_i - stored.omega_i).abs() < 1.0e-6);
    assert!((result.spread.omega_d - stored.omega_d).abs() < 1.0e-6);
    assert!((result.spread.omega_od - stored.omega_od).abs() < 1.0e-6);
    assert!((result.spread.total() - stored.omega_total).abs() < 1.0e-6);
    assert_eq!(stored.centers.len(), result.centers.len());
    for (expected, found) in stored.centers.iter().zip(result.centers.iter()) {
        let diff = (0..3)
            .map(|axis| (expected[axis] - found[axis]).abs())
            .fold(0.0_f64, f64::max);
        assert!(diff < 1.0e-6, "center {expected:?} vs {found:?}");
    }
    // Wannier90 writes hr.dat with six decimal places; the 125 cell images
    // accumulate at most ~1e-5 eV of rounding in the interpolated bands. The
    // stored bands are compared against tenro's full-precision Hamiltonian.
    assert!(max_band_diff < 5.0e-5, "max band diff {max_band_diff}");
}

#[test]
fn wannier90_entangled_reference_matches_tenro() {
    let reference = load_case("entangled");
    let stored = stored_spreads("entangled");
    assert!(stored.converged);
    let n_band = reference.eig.num_bands;
    let n_k = reference.n_k;
    let selection = band_selection_from_windows(
        &reference.eig.values,
        n_k,
        n_band,
        [-3.0, 3.0],
        Some([-2.5, -1.5]),
    )
    .unwrap();
    for k in 0..n_k {
        assert!(selection.is_frozen(k, 0));
        assert_eq!(
            (0..n_band).filter(|&b| selection.is_frozen(k, b)).count(),
            1
        );
        assert_eq!(
            (0..n_band).filter(|&b| selection.is_excluded(k, b)).count(),
            0
        );
        assert_eq!((0..n_band).filter(|&b| selection.is_free(k, b)).count(), 2);
    }
    let options = DisentanglementOptions {
        max_disentanglement_iterations: 1000,
        omega_i_tolerance: 1.0e-10,
        mixing: 0.5,
        localization: LocalizationOptions {
            max_iterations: 1000,
            gradient_tolerance: 1.0e-10,
            ..LocalizationOptions::default()
        },
    };
    let result = disentangle(
        &reference.shells,
        &reference.overlaps,
        &reference.neighbors,
        Some(&reference.projections),
        &selection,
        0,
        &options,
    )
    .unwrap();
    let mesh = UniformMesh::new([N, N, N], [0.0, 0.0, 0.0]).unwrap();
    let tenro_hamiltonian = WannierHamiltonian::from_gauge(
        lattice(),
        &mesh,
        &reference.eig.values,
        &result.unitaries,
        &ImageOptions::default(),
    )
    .unwrap();
    let w90_hamiltonian = WannierHamiltonian::from_hr_dat(&reference.hr, lattice()).unwrap();
    let kpoints: Vec<[f64; 3]> = mesh.points().collect();
    let mut max_band_diff = 0.0_f64;
    for (k_index, k) in kpoints.iter().enumerate() {
        let mut a = vec![0.0; 2];
        let mut b = vec![0.0; 2];
        tenro_hamiltonian.bands_at(*k, &mut a).unwrap();
        w90_hamiltonian.bands_at(*k, &mut b).unwrap();
        for band in 0..2 {
            max_band_diff = max_band_diff.max((a[band] - b[band]).abs());
        }
        let mut direct = [
            reference.eig.values[k_index * n_band],
            reference.eig.values[k_index * n_band + 1],
            reference.eig.values[k_index * n_band + 2],
        ];
        direct.sort_by(f64::total_cmp);
        // Only the frozen band is pinned to an input eigenvalue. The upper
        // Wannier band is a mixture of the two free bands and may differ from
        // them by up to 0.157 eV at mesh points.
        assert!(
            (a[0] - direct[0]).abs() < 1.0e-10,
            "entangled mesh frozen band {k:?}: {} vs {}",
            a[0],
            direct[0]
        );
    }
    // [0.5, 0.5, 0.5] is a point of the 4x4x4 mesh; the other two are off-mesh.
    let probe_points = [[0.13, 0.27, 0.41], [0.5, 0.5, 0.5], [0.125, 0.375, 0.625]];
    for k in probe_points {
        let mut a = vec![0.0; 2];
        let mut b = vec![0.0; 2];
        tenro_hamiltonian.bands_at(k, &mut a).unwrap();
        w90_hamiltonian.bands_at(k, &mut b).unwrap();
        for band in 0..2 {
            max_band_diff = max_band_diff.max((a[band] - b[band]).abs());
        }
    }
    assert!(result.converged);
    assert!((result.spread.omega_i - stored.omega_i).abs() < 1.0e-6);
    assert!((result.spread.omega_d - stored.omega_d).abs() < 1.0e-6);
    assert!((result.spread.omega_od - stored.omega_od).abs() < 1.0e-6);
    assert!((result.spread.total() - stored.omega_total).abs() < 1.0e-6);
    assert_eq!(stored.centers.len(), result.centers.len());
    for (expected, found) in stored.centers.iter().zip(result.centers.iter()) {
        let diff = (0..3)
            .map(|axis| (expected[axis] - found[axis]).abs())
            .fold(0.0_f64, f64::max);
        assert!(diff < 1.0e-6, "center {expected:?} vs {found:?}");
    }
    // Two effects contribute to the stored-band difference:
    // - Both programs stop disentanglement at 1e-10 (Wannier90 dis_conv_tol,
    //   tenro omega_i_tolerance), leaving the stored H(R) up to 5.0e-6 eV per
    //   element away from tenro's.
    // - Wannier90 prints hr.dat to six decimal places; with both runs tight
    //   (1e-14 on Wannier90, 1e-13 on tenro) the H(R) difference falls to
    //   4.98e-7 eV per element and the band difference to 6.64e-6 eV, i.e. the
    //   6-decimal rounding of the 125 cell images.
    // The stored bands are compared against tenro's full-precision Hamiltonian.
    assert!(max_band_diff < 5.0e-5, "max band diff {max_band_diff}");
}
