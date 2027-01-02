//! `S` with the overlap metric, atom blocks with augmentation, and real
//! wavefunctions on the half sphere at Gamma (step 2b.2).

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use common::lcg;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex64, TypedTensor};
use tenro_atomdata::bessel::DEFAULT_Q_SPACING;
use tenro_atomdata::{Augmentation, AugmentationTransform, GauntTable, Species, synthetic};
use tenro_crystal::{Atom, Cell};
use tenro_planewave::atoms::{ProjectorChunkSource, ProjectorTable};
use tenro_planewave::{
    AugmentationIntegrals, BandMap, BlockOperator, DenseFft, DenseLayout, Density, FftBox, GField,
    GMap, GSphere, KsId, PlaneWaveOperator, PlanewaveError, ProcessGrid, RealField, Sphere,
    SphereBoxMap, WaveBlock, block_norms_sq, block_overlap, ionic_d_blocks,
};

const ID: KsId = KsId { k: 0, spin: 0 };

/// Range of the augmentation tables: above every `|G|` of this file.
const Q_MAX: f64 = 5.4;

/// Norm-conserving, ultrasoft and PAW atoms in one low-symmetry cell.
fn mixed_cell(a: f64) -> (Cell, Vec<Species>) {
    let species = vec![
        synthetic::norm_conserving().unwrap(),
        synthetic::ultrasoft().unwrap(),
        synthetic::paw_augmented().unwrap(),
    ];
    let atoms = [
        ([0.0, 0.0, 0.0], 1),
        ([0.27, 0.22, 0.31], 2),
        ([0.55, 0.1, 0.6], 0),
        ([0.71, 0.63, 0.2], 1),
    ];
    let cell = Cell::new(
        [
            [a, 0.0, 0.0],
            [0.2 * a, 1.05 * a, 0.0],
            [0.1 * a, 0.15 * a, 0.95 * a],
        ],
        atoms
            .iter()
            .map(|&(position, index)| Atom::new(position, index).unwrap())
            .collect(),
    )
    .unwrap();
    (cell, species)
}

/// A real potential with low Fourier components and no inversion symmetry.
fn real_potential(box_: FftBox) -> TypedTensor<f64> {
    let [n0, n1, n2] = box_.dims();
    let mut data = Vec::with_capacity(box_.len());
    for i2 in 0..n2 {
        for i1 in 0..n1 {
            for i0 in 0..n0 {
                let [x, y, z] = [(i0, n0), (i1, n1), (i2, n2)]
                    .map(|(i, n)| 2.0 * std::f64::consts::PI * i as f64 / n as f64);
                data.push(
                    -0.3 + 0.2 * (x + 0.3).cos() + 0.15 * (y - z + 0.7).sin()
                        - 0.1 * (x + y + 2.0 * z).cos(),
                );
            }
        }
    }
    TypedTensor::from_vec_col_major([n0, n1, n2], data).unwrap()
}

/// Random real symmetric (or complex Hermitian) blocks.
fn blocks(sizes: &[usize], real: bool, seed: u64) -> Vec<Vec<Complex64>> {
    let mut rng = seed;
    sizes
        .iter()
        .map(|&n| {
            let mut block = vec![Complex64::new(0.0, 0.0); n * n];
            for col in 0..n {
                for row in 0..=col {
                    let im = if real || row == col {
                        0.0
                    } else {
                        lcg(&mut rng)
                    };
                    let value = Complex64::new(lcg(&mut rng), im);
                    block[row + n * col] = value;
                    block[col + n * row] = value.conj();
                }
            }
            block
        })
        .collect()
}

fn zero_diagonal(g_max: usize, spinor: usize) -> TypedTensor<f64> {
    TypedTensor::from_vec_col_major([g_max, spinor, 1], vec![0.0; g_max * spinor]).unwrap()
}

fn engine(threads: usize) -> CpuEngine {
    if threads == 1 {
        return CpuEngine::serial();
    }
    let pool = tenferro_cpu::Pool::builder()
        .threads(threads)
        .build()
        .unwrap();
    CpuEngine::try_new(pool).unwrap()
}

/// Coefficients of band `band` of a real orbital: `c(-G) = c(G)^*`.
fn real_orbital(g: [i32; 3], band: usize) -> Complex64 {
    let flip = g < [0, 0, 0];
    let g = if flip { g.map(|x| -x) } else { g };
    let mut seed = (band as u64 + 1) * 1_000_003;
    for x in g {
        seed = seed.wrapping_mul(31).wrapping_add((x + 64) as u64);
    }
    lcg(&mut seed);
    let value = Complex64::new(lcg(&mut seed), lcg(&mut seed));
    if g == [0, 0, 0] {
        Complex64::new(value.re, 0.0)
    } else if flip {
        value.conj()
    } else {
        value
    }
}

/// One k point in one sphere mode on one process grid.
struct Layout {
    sphere: Arc<Sphere>,
    grid: Arc<ProcessGrid>,
    g_map: Arc<GMap>,
    map: Arc<SphereBoxMap>,
    bands: BandMap,
}

impl Layout {
    fn new(
        cell: &Cell,
        k: [f64; 3],
        cutoff: f64,
        mode: GSphere,
        box_: FftBox,
        grid: Arc<ProcessGrid>,
        n_bands: usize,
    ) -> Self {
        let sphere = Arc::new(Sphere::new(k, cutoff, mode, cell).unwrap());
        let g_map = Arc::new(GMap::partition(&[(ID, Arc::clone(&sphere))], &grid).unwrap());
        let gamma = mode == GSphere::RealGamma;
        // The same band ownership in both modes.
        let bands = BandMap::block_cyclic(&[n_bands], &grid, 2, gamma).unwrap();
        Self {
            map: Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), box_).unwrap()),
            sphere,
            grid,
            g_map,
            bands,
        }
    }

    fn table(&self, cell: &Cell, species: &[Species], chunk: usize) -> ProjectorTable {
        // The table ends just above the largest |k + G|; each rank builds one.
        let b = cell.reciprocal();
        let k = self.sphere.k_frac();
        let q_max = self
            .sphere
            .g_vecs()
            .iter()
            .map(|g| {
                let q = [0, 1, 2].map(|d| {
                    (0..3)
                        .map(|a| (k[a] + f64::from(g[a])) * b[a][d])
                        .sum::<f64>()
                });
                q.iter().map(|x| x * x).sum::<f64>().sqrt()
            })
            .fold(0.0, f64::max)
            * 1.01;
        ProjectorTable::new(
            cell,
            species,
            Arc::clone(&self.grid),
            Arc::clone(&self.g_map),
            &[(ID, Arc::clone(&self.sphere))],
            chunk,
            q_max,
        )
        .unwrap()
    }

    fn zeros(&self, spinor: usize) -> WaveBlock<f64> {
        WaveBlock::zeros(
            vec![ID],
            self.sphere.mode(),
            spinor,
            Arc::clone(&self.grid),
            Arc::clone(&self.g_map),
            self.bands.clone(),
        )
        .unwrap()
    }

    /// Fill a block from `f(g, spin, global band)`; padding rows are NaN.
    fn fill(
        &self,
        spinor: usize,
        f: impl Fn([i32; 3], usize, usize) -> Complex64,
    ) -> WaveBlock<f64> {
        let local_g = self.g_map.local_slot(ID).unwrap();
        let local_bands = self.bands.local_slot(0);
        let g_max = local_g.len() + 3;
        let band_max = local_bands.len() + 1;
        let mut data = vec![Complex64::new(f64::NAN, f64::NAN); g_max * spinor * band_max];
        for (b, &band) in local_bands.iter().enumerate() {
            for spin in 0..spinor {
                for (row, &g) in local_g.iter().enumerate() {
                    data[row + g_max * (spin + spinor * b)] =
                        f(self.sphere.g_vecs()[g], spin, band);
                }
            }
        }
        WaveBlock::from_data(
            TypedTensor::from_vec_col_major([g_max, spinor, band_max, 1], data).unwrap(),
            vec![ID],
            self.sphere.mode(),
            spinor,
            Arc::clone(&self.grid),
            Arc::clone(&self.g_map),
            self.bands.clone(),
        )
        .unwrap()
    }

    /// Local values as `((g, global band), value)` of one spinor component.
    fn values(&self, block: &WaveBlock<f64>) -> Vec<(([i32; 3], usize), Complex64)> {
        let local_g = self.g_map.local_slot(ID).unwrap();
        let g_max = block.data().shape()[0];
        let mut out = Vec::new();
        for (b, &band) in self.bands.local_slot(0).iter().enumerate() {
            for (row, &g) in local_g.iter().enumerate() {
                out.push((
                    (self.sphere.g_vecs()[g], band),
                    block.data_slice()[row + g_max * b],
                ));
            }
        }
        out
    }
}

/// Dense `sum_a B_a M_a B_a^H` for one spinor size, `dim = n_g * spinor`.
fn dense_bmb(
    table: &ProjectorTable,
    m: &[Vec<Complex64>],
    n_g: usize,
    spinor: usize,
) -> Vec<Complex64> {
    let dim = n_g * spinor;
    let mut out = vec![Complex64::new(0.0, 0.0); dim * dim];
    let mut source = table.chunks();
    while let Some(chunk) = source.next_chunk().unwrap() {
        let slice = chunk.slot_slice(0).unwrap();
        let mut offset = 0;
        for (index, &n) in chunk.atom_basis().iter().enumerate() {
            let block = &m[chunk.atom_start() + index];
            let b = |row: usize, p: usize| {
                if row / n_g == p / n {
                    slice[row % n_g + chunk.g_max() * (offset + p % n)]
                } else {
                    Complex64::new(0.0, 0.0)
                }
            };
            let rows = n * spinor;
            for col in 0..dim {
                for p in 0..rows {
                    let right: Complex64 = (0..rows)
                        .map(|q| block[p + rows * q] * b(col, q).conj())
                        .sum();
                    for row in 0..dim {
                        out[row + dim * col] += b(row, p) * right;
                    }
                }
            }
            offset += n;
        }
    }
    out
}

fn close(actual: f64, expected: f64, scale: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= 1.0e-11 * scale.max(1.0),
        "{what}: {actual:e} vs {expected:e}"
    );
}

fn close_c(actual: Complex64, expected: Complex64, scale: f64, what: &str) {
    assert!(
        (actual - expected).norm() <= 1.0e-11 * scale.max(1.0),
        "{what}: {actual:?} vs {expected:?}"
    );
}

#[test]
fn s_application_matches_dense_matrix_and_is_hermitian_positive() {
    let (cell, species) = mixed_cell(5.0);
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let augmentation = AugmentationIntegrals::new(&cell, &species, Q_MAX).unwrap();
    for spinor in [1usize, 2] {
        let layout = Layout::new(
            &cell,
            [0.1, -0.2, 0.3],
            1.5,
            GSphere::Full,
            box_,
            ProcessGrid::serial(),
            3,
        );
        let n_g = layout.sphere.len();
        let dim = n_g * spinor;
        let table = layout.table(&cell, &species, 3);
        let q = augmentation.overlap_blocks(spinor).unwrap();
        // The metric acts on every augmented atom and on no other.
        assert!(q[2].iter().all(|value| value.norm() == 0.0));
        assert!(q[1].iter().any(|value| value.norm() > 1.0e-3));
        let mut dense = dense_bmb(&table, &q, n_g, spinor);
        for row in 0..dim {
            dense[row + dim * row] += 1.0;
        }
        for col in 0..dim {
            for row in 0..dim {
                close_c(
                    dense[row + dim * col],
                    dense[col + dim * row].conj(),
                    1.0,
                    "S Hermitian",
                );
            }
        }
        // A Cholesky factorization exists only for a positive matrix.
        let mut l = dense.clone();
        for j in 0..dim {
            let pivot = l[j + dim * j].re - (0..j).map(|k| l[j + dim * k].norm_sqr()).sum::<f64>();
            assert!(pivot > 1.0e-6, "S is not positive: pivot {pivot}");
            for i in j..dim {
                let sum: Complex64 = (0..j).map(|k| l[i + dim * k] * l[j + dim * k].conj()).sum();
                l[i + dim * j] = (l[i + dim * j] - sum) / pivot.sqrt();
            }
        }

        let sizes: Vec<usize> = q.iter().map(|block| block.len().isqrt()).collect();
        let d = blocks(&sizes, false, 91);
        let mut operator = PlaneWaveOperator::new(
            engine(2),
            box_,
            &cell,
            spinor,
            real_potential(box_),
            table,
            vec![(ID, Arc::clone(&layout.map))],
            d,
            1,
        )
        .unwrap();
        let psi = layout.fill(spinor, |g, spin, band| {
            real_orbital(g, 7 * spin + band) * Complex64::new(0.6, 0.8 + spin as f64)
        });
        let mut h_plain = layout.fill(spinor, |_, _, _| Complex64::new(0.0, 0.0));
        let mut h = layout.fill(spinor, |_, _, _| Complex64::new(0.0, 0.0));
        let mut s = layout.fill(spinor, |_, _, _| Complex64::new(7.0, 7.0));
        operator.apply(&psi, &mut h_plain, Some(&mut s)).unwrap();
        let g_max = psi.data().shape()[0];
        let at = |block: &WaveBlock<f64>, row: usize, band: usize| {
            block.data_slice()[row % n_g + g_max * (row / n_g + spinor * band)]
        };
        for band in 0..3 {
            for row in 0..dim {
                assert_eq!(
                    at(&s, row, band),
                    at(&psi, row, band),
                    "S = 1 without a metric"
                );
            }
        }
        operator.set_overlap(Some(&q)).unwrap();
        operator.apply(&psi, &mut h, Some(&mut s)).unwrap();
        for band in 0..3 {
            for row in 0..dim {
                assert_eq!(
                    at(&h, row, band),
                    at(&h_plain, row, band),
                    "H does not depend on S"
                );
                let expected: Complex64 = (0..dim)
                    .map(|col| dense[row + dim * col] * at(&psi, col, band))
                    .sum();
                close_c(at(&s, row, band), expected, 10.0, "S psi");
            }
        }
        let mut eng = CpuEngine::serial();
        for out in [&h, &s] {
            let matrix = block_overlap(&mut eng, &layout.sphere, &psi, out, 0).unwrap();
            for i in 0..3 {
                for j in 0..3 {
                    close_c(
                        matrix[i + 3 * j],
                        matrix[j + 3 * i].conj(),
                        100.0,
                        "Hermitian block",
                    );
                }
            }
        }
        let mut h_diag = zero_diagonal(g_max, spinor);
        let mut s_diag = zero_diagonal(g_max, spinor);
        operator
            .diagonals(&[ID], &mut h_diag, Some(&mut s_diag))
            .unwrap();
        for row in 0..dim {
            let value = s_diag.as_slice().unwrap()[row % n_g + g_max * (row / n_g)];
            close(value, dense[row + dim * row].re, 1.0, "S diagonal");
        }
        operator.set_overlap(None).unwrap();
        operator.apply(&psi, &mut h, Some(&mut s)).unwrap();
        assert_eq!(at(&s, 0, 0), at(&psi, 0, 0));
    }
}

/// Everything one run produces, keyed by G and global band.
struct Run {
    h: Vec<(([i32; 3], usize), Complex64)>,
    s: Vec<(([i32; 3], usize), Complex64)>,
    h_diag: Vec<([i32; 3], f64)>,
    s_diag: Vec<([i32; 3], f64)>,
    h_matrix: Vec<Complex64>,
    s_matrix: Vec<Complex64>,
    residual: Vec<(usize, f64)>,
    density: Vec<f64>,
    split: bool,
}

#[derive(Clone)]
struct Problem {
    cell: Cell,
    species: Vec<Species>,
    box_: FftBox,
    cutoff: f64,
    chunk: usize,
    n_bands: usize,
    d: Vec<Vec<Complex64>>,
    q: Vec<Vec<Complex64>>,
}

fn run(
    problem: &Problem,
    mode: GSphere,
    grid: Arc<ProcessGrid>,
    threads: usize,
    batch: usize,
) -> Run {
    let Problem {
        cell,
        species,
        box_,
        ..
    } = problem;
    let box_ = *box_;
    let n_bands = problem.n_bands;
    let distributed = grid.pb() > 1;
    let layout = Layout::new(cell, [0.0; 3], problem.cutoff, mode, box_, grid, n_bands);
    let mut operator = PlaneWaveOperator::new(
        engine(threads),
        box_,
        cell,
        1,
        real_potential(box_),
        layout.table(cell, species, problem.chunk),
        vec![(ID, Arc::clone(&layout.map))],
        problem.d.clone(),
        batch,
    )
    .unwrap();
    assert_eq!(operator.sphere(), mode);
    operator.set_overlap(Some(&problem.q)).unwrap();
    let psi = layout.fill(1, |g, _, band| real_orbital(g, band));
    let mut h = layout.fill(1, |_, _, _| Complex64::new(0.0, 0.0));
    let mut s = layout.fill(1, |_, _, _| Complex64::new(0.0, 0.0));
    operator.apply(&psi, &mut h, Some(&mut s)).unwrap();
    #[cfg(debug_assertions)]
    let split = operator.nonlocal_g_row_split_taken();
    #[cfg(not(debug_assertions))]
    let split = false;

    let g_max = psi.data().shape()[0];
    let mut h_diag = zero_diagonal(g_max, 1);
    let mut s_diag = zero_diagonal(g_max, 1);
    operator
        .diagonals(&[ID], &mut h_diag, Some(&mut s_diag))
        .unwrap();
    let local_g = layout.g_map.local_slot(ID).unwrap();
    let diagonal = |tensor: &TypedTensor<f64>| {
        local_g
            .iter()
            .zip(tensor.as_slice().unwrap())
            .map(|(&g, &value)| (layout.sphere.g_vecs()[g], value))
            .collect::<Vec<_>>()
    };
    let (h_diag, s_diag) = (diagonal(&h_diag), diagonal(&s_diag));

    let mut eng = engine(threads);
    let (h_matrix, s_matrix) = if distributed {
        let error = block_overlap(&mut eng, &layout.sphere, &psi, &h, 0).unwrap_err();
        assert!(matches!(error, PlanewaveError::Unsupported { .. }));
        (Vec::new(), Vec::new())
    } else {
        (
            block_overlap(&mut eng, &layout.sphere, &psi, &h, 0).unwrap(),
            block_overlap(&mut eng, &layout.sphere, &psi, &s, 0).unwrap(),
        )
    };
    let h_values = layout.values(&h);
    let mut residual = h;
    for (value, overlap) in residual.data_mut().iter_mut().zip(s.data_slice()) {
        *value -= overlap * 0.37;
    }
    let norms = block_norms_sq(&layout.sphere, &residual, 0).unwrap();
    let residual = layout
        .bands
        .local_slot(0)
        .iter()
        .copied()
        .zip(norms)
        .collect();

    let dense_box = FftBox::new(box_.dims().map(|n| n + 4)).unwrap();
    let mut plan = Density::new(
        &mut eng,
        cell.volume(),
        box_,
        dense_box,
        DenseLayout::serial(),
        Arc::clone(&layout.grid),
        vec![ID],
        Arc::clone(&layout.g_map),
        vec![(ID, Arc::clone(&layout.map))],
        batch,
    )
    .unwrap();
    let weights: Vec<f64> = (0..n_bands).map(|band| 2.0 / (1.0 + band as f64)).collect();
    let mut density = RealField::zeros(box_, 1).unwrap();
    plan.compute_coarse(&mut eng, &psi, &[weights], &mut density)
        .unwrap();
    Run {
        h: h_values,
        s: layout.values(&s),
        h_diag,
        s_diag,
        h_matrix,
        s_matrix,
        residual,
        density: density.data_slice().to_vec(),
        split,
    }
}

fn compare(reference: &Run, runs: &[Run], what: &str) {
    let scale = |values: &[(([i32; 3], usize), Complex64)]| {
        values
            .iter()
            .map(|(_, value)| value.norm())
            .fold(1.0, f64::max)
    };
    for (pick, name) in [
        ((|run: &Run| &run.h) as fn(&Run) -> &Vec<_>, "H"),
        (|run: &Run| &run.s, "S"),
    ] {
        let expected: BTreeMap<_, _> = pick(reference).iter().copied().collect();
        let scale = scale(pick(reference));
        let mut count = 0;
        for run in runs {
            for &(key, value) in pick(run) {
                close_c(
                    value,
                    expected[&key],
                    scale,
                    &format!("{what}: {name} psi at {key:?}"),
                );
                count += 1;
            }
        }
        assert!(count > 0);
    }
    for (pick, name) in [
        ((|run: &Run| &run.h_diag) as fn(&Run) -> &Vec<_>, "H"),
        (|run: &Run| &run.s_diag, "S"),
    ] {
        let expected: BTreeMap<_, _> = pick(reference).iter().copied().collect();
        for run in runs {
            for &(g, value) in pick(run) {
                close(
                    value,
                    expected[&g],
                    expected[&g].abs(),
                    &format!("{what}: {name} diagonal"),
                );
            }
        }
    }
    for run in runs {
        for (pick, name) in [
            (
                (|run: &Run| &run.h_matrix) as fn(&Run) -> &Vec<Complex64>,
                "<psi|H|psi>",
            ),
            (|run: &Run| &run.s_matrix, "<psi|S|psi>"),
        ] {
            let (actual, expected) = (pick(run), pick(reference));
            let scale = expected
                .iter()
                .map(|value| value.norm())
                .fold(1.0, f64::max);
            let n = expected.len().isqrt();
            for (index, value) in actual.iter().enumerate() {
                close_c(*value, expected[index], scale, &format!("{what}: {name}"));
                let transposed = actual[index / n + n * (index % n)];
                close_c(
                    *value,
                    transposed.conj(),
                    scale,
                    &format!("{what}: {name} Hermitian"),
                );
            }
        }
        for &(band, norm) in &run.residual {
            close(
                norm,
                reference.residual[band].1,
                norm,
                &format!("{what}: residual norm"),
            );
        }
        let scale = reference.density.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for (actual, expected) in run.density.iter().zip(&reference.density) {
            close(*actual, *expected, scale, &format!("{what}: density"));
        }
    }
}

#[test]
fn real_gamma_matches_full_sphere_on_every_grid_and_thread_count() {
    let (cell, species) = mixed_cell(5.5);
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let augmentation = AugmentationIntegrals::new(&cell, &species, Q_MAX).unwrap();
    let q = augmentation.overlap_blocks(1).unwrap();
    let sizes: Vec<usize> = q.iter().map(|block| block.len().isqrt()).collect();
    for n_bands in [1usize, 5, 6] {
        let problem = Problem {
            cell: cell.clone(),
            species: species.clone(),
            box_,
            cutoff: 1.5,
            chunk: 3,
            n_bands,
            d: blocks(&sizes, true, 17),
            q: q.clone(),
        };
        let reference = run(&problem, GSphere::Full, ProcessGrid::serial(), 1, 1);
        for (threads, batch) in [(1, 1), (1, 2), (3, 1)] {
            let gamma = run(
                &problem,
                GSphere::RealGamma,
                ProcessGrid::serial(),
                threads,
                batch,
            );
            assert_eq!(gamma.h.len(), (reference.h.len() + n_bands) / 2);
            compare(
                &reference,
                &[gamma],
                &format!("{n_bands} bands, {threads} threads"),
            );
        }
        use GSphere::{Full, RealGamma};
        let grids: &[(usize, usize, GSphere)] = match n_bands {
            1 => &[(2, 1, RealGamma)],
            5 => &[
                (1, 2, RealGamma),
                (3, 1, RealGamma),
                (2, 2, RealGamma),
                (2, 2, Full),
            ],
            _ => &[],
        };
        for &(pg, pb, mode) in grids {
            let problem = problem.clone();
            let runs =
                ProcessGrid::run_simulated(pg, pb, move |grid| Ok(run(&problem, mode, grid, 2, 1)))
                    .unwrap();
            compare(
                &reference,
                &runs,
                &format!("{n_bands} bands, {pg}x{pb}, {mode:?}"),
            );
        }
    }
}

#[test]
fn g_row_split_path_gives_the_same_h_and_s() {
    // Enough projector values for the split (4 MiB) in both modes; the half
    // sphere has half the rows and needs the larger count.
    let (small, species) = mixed_cell(5.0);
    let _ = small;
    let species = vec![species[2].clone()];
    let n_side = 4usize;
    let mut atoms = Vec::new();
    for i in 0..n_side * n_side * n_side {
        let position = [i % n_side, i / n_side % n_side, i / (n_side * n_side)]
            .map(|x| (x as f64 + 0.13 * ((i * 7 % 5) as f64 / 5.0)) / n_side as f64);
        atoms.push(Atom::new(position, 0).unwrap());
    }
    let cell = Cell::new([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]], atoms).unwrap();
    let augmentation = AugmentationIntegrals::new(&cell, &species, Q_MAX).unwrap();
    let q = augmentation.overlap_blocks(1).unwrap();
    let sizes: Vec<usize> = q.iter().map(|block| block.len().isqrt()).collect();
    let problem = Problem {
        cell,
        species,
        box_: FftBox::new([30, 30, 30]).unwrap(),
        cutoff: 14.0,
        chunk: 25,
        n_bands: 3,
        d: blocks(&sizes, true, 5),
        q,
    };
    let reference = run(&problem, GSphere::Full, ProcessGrid::serial(), 1, 1);
    assert!(!reference.split);
    for mode in [GSphere::Full, GSphere::RealGamma] {
        let split = run(&problem, mode, ProcessGrid::serial(), 4, 1);
        #[cfg(debug_assertions)]
        assert!(split.split, "{mode:?} did not take the G-row split");
        compare(&reference, &[split], &format!("G-row split, {mode:?}"));
    }
    let gamma = problem.clone();
    let runs = ProcessGrid::run_simulated(2, 1, move |grid| {
        Ok(run(&gamma, GSphere::RealGamma, grid, 4, 1))
    })
    .unwrap();
    compare(&reference, &runs, "two G ranks, RealGamma");
}

fn expanded_q(species: &Species, g: [f64; 3], transform: &AugmentationTransform) -> Vec<Complex64> {
    let gaunt = GauntTable::new(2, 2).unwrap();
    let basis: Vec<(usize, usize)> = species
        .projectors
        .iter()
        .enumerate()
        .flat_map(|(channel, item)| (0..2 * item.l + 1).map(move |mu| (channel, mu)))
        .collect();
    let mut out = Vec::new();
    for &(cj, mj) in &basis {
        for &(ci, mi) in &basis {
            let value = transform.q_value(&gaunt, ci, mi, cj, mj, g).unwrap();
            out.push(Complex64::new(value.re, value.im));
        }
    }
    out
}

#[test]
fn potential_integrals_match_the_direct_sum_and_reduce_to_q() {
    let (cell, species) = mixed_cell(5.0);
    let mut augmentation = AugmentationIntegrals::new(&cell, &species, Q_MAX).unwrap();
    assert!(!augmentation.is_empty());
    let q = augmentation.overlap_blocks(1).unwrap();
    let box_ = FftBox::new([16, 16, 16]).unwrap();
    let full = Arc::new(Sphere::density(10.0, &cell).unwrap());
    let half = Arc::new(Sphere::new([0.0; 3], 10.0, GSphere::RealGamma, &cell).unwrap());
    let mut eng = engine(2);
    let zeros = |spinor: usize, count: usize| -> Vec<Vec<Complex64>> {
        (0..count)
            .map(|index| vec![Complex64::new(0.0, 0.0); q[index % q.len()].len() * spinor * spinor])
            .collect()
    };

    // A constant potential gives c q_ij.
    let mut constant = GField::zeros(Arc::clone(&full), 1).unwrap();
    constant.data_mut()[full.g0_index().unwrap()] = Complex64::new(-0.7, 0.0);
    let mut d = zeros(1, q.len());
    augmentation
        .add_potential_integrals(&mut eng, &constant, 1, &mut d)
        .unwrap();
    for (block, overlap) in d.iter().zip(&q) {
        for (value, overlap) in block.iter().zip(overlap) {
            close_c(*value, overlap * -0.7, 1.0, "constant potential");
        }
    }

    // A potential on the dense box, on the full and the half sphere.
    let potential = real_potential(box_);
    let [n0, n1, n2] = box_.dims();
    let r =
        TypedTensor::from_vec_col_major([n0, n1, n2, 1], potential.as_slice().unwrap().to_vec())
            .unwrap();
    let on = |sphere: &Arc<Sphere>, eng: &mut CpuEngine| {
        let mut g = TypedTensor::from_vec_col_major(
            [sphere.len(), 1],
            vec![Complex64::new(0.0, 0.0); sphere.len()],
        )
        .unwrap();
        DenseFft::new(DenseLayout::serial(), Arc::clone(sphere), box_)
            .unwrap()
            .from_box(eng, &r, &mut g)
            .unwrap();
        GField::new(Arc::clone(sphere), g).unwrap()
    };
    let v_full = on(&full, &mut eng);
    let mut v_half = GField::zeros(Arc::clone(&half), 1).unwrap();
    let by_g: BTreeMap<_, _> = full.g_vecs().iter().zip(v_full.data_slice()).collect();
    for (value, g) in v_half.data_mut().iter_mut().zip(half.g_vecs()) {
        *value = *by_g[g];
    }
    let mut d_full = zeros(1, q.len());
    let mut d_half = zeros(1, q.len());
    augmentation
        .add_potential_integrals(&mut eng, &v_full, 1, &mut d_full)
        .unwrap();
    augmentation
        .add_potential_integrals(&mut eng, &v_half, 1, &mut d_half)
        .unwrap();
    let transforms: Vec<Option<AugmentationTransform>> = species
        .iter()
        .map(|item| match &item.augmentation {
            Some(Augmentation::Pairwise { q_ijl, .. }) => {
                let l: Vec<usize> = item.projectors.iter().map(|channel| channel.l).collect();
                Some(
                    AugmentationTransform::from_pair_functions(
                        &item.grid,
                        &l,
                        q_ijl,
                        Q_MAX,
                        DEFAULT_Q_SPACING,
                    )
                    .unwrap(),
                )
            }
            _ => None,
        })
        .collect();
    let b = cell.reciprocal();
    for (atom, entry) in cell.atoms().iter().enumerate() {
        let mut expected = vec![Complex64::new(0.0, 0.0); q[atom].len()];
        if let Some(transform) = &transforms[entry.species] {
            for (&g, &v) in full.g_vecs().iter().zip(v_full.data_slice()) {
                if v.norm() < 1.0e-14 {
                    continue;
                }
                let g = g.map(f64::from);
                let cart = [0, 1, 2].map(|d| g[0] * b[0][d] + g[1] * b[1][d] + g[2] * b[2][d]);
                let dot: f64 = (0..3).map(|d| g[d] * entry.position[d]).sum();
                let phase = Complex64::from_polar(1.0, -2.0 * std::f64::consts::PI * dot);
                for (sum, value) in
                    expected
                        .iter_mut()
                        .zip(expanded_q(&species[entry.species], cart, transform))
                {
                    *sum += v.conj() * value * phase;
                }
            }
        }
        for (index, value) in expected.iter().enumerate() {
            close_c(d_full[atom][index], *value, 1.0, "D^aug");
            close_c(d_half[atom][index], *value, 1.0, "D^aug on the half sphere");
            assert!(
                value.im.abs() < 1.0e-12,
                "D^aug of a real potential is real"
            );
        }
    }

    // Components: collinear blocks per spin, and v_0 + sigma.v for spinors.
    let n_g = full.len();
    let scales = [1.0, 0.5, -0.25, 2.0];
    let field = |ncomp: usize| {
        let mut out = GField::zeros(Arc::clone(&full), ncomp).unwrap();
        for (index, value) in out.data_mut().iter_mut().enumerate() {
            *value = v_full.data_slice()[index % n_g] * scales[index / n_g];
        }
        out
    };
    let mut collinear = zeros(1, 2 * q.len());
    augmentation
        .add_potential_integrals(&mut eng, &field(2), 1, &mut collinear)
        .unwrap();
    let mut spinor = zeros(2, q.len());
    augmentation
        .add_potential_integrals(&mut eng, &field(4), 2, &mut spinor)
        .unwrap();
    for atom in 0..q.len() {
        let n = q[atom].len().isqrt();
        for j in 0..n {
            for i in 0..n {
                let value = d_full[atom][i + n * j];
                close_c(collinear[atom][i + n * j], value, 1.0, "spin up");
                close_c(
                    collinear[atom + q.len()][i + n * j],
                    value * 0.5,
                    1.0,
                    "spin down",
                );
                let at = |a: usize, b: usize| spinor[atom][i + n * a + 2 * n * (j + n * b)];
                close_c(at(0, 0), value * 3.0, 1.0, "up up");
                close_c(at(1, 1), value * -1.0, 1.0, "down down");
                close_c(at(0, 1), value * Complex64::new(0.5, 0.25), 1.0, "up down");
                close_c(at(1, 0), value * Complex64::new(0.5, -0.25), 1.0, "down up");
            }
        }
    }

    let error = augmentation
        .add_potential_integrals(&mut eng, &v_full, 1, &mut d_full[1..])
        .unwrap_err();
    assert!(matches!(error, PlanewaveError::ShapeMismatch { .. }));
    let error = augmentation
        .add_potential_integrals(&mut eng, &field(4), 1, &mut d_full)
        .unwrap_err();
    assert!(matches!(
        error,
        PlanewaveError::InvalidComponentCount { ncomp: 4 }
    ));
    let nc = AugmentationIntegrals::new(
        &cell,
        &[species[0].clone(), species[0].clone(), species[0].clone()],
        Q_MAX,
    )
    .unwrap();
    assert!(nc.is_empty());
}

#[test]
fn ionic_blocks_are_diagonal_in_harmonics_and_spin() {
    let (cell, species) = mixed_cell(5.0);
    for spinor in [1usize, 2] {
        let d = ionic_d_blocks(&cell, &species, spinor).unwrap();
        for (atom, entry) in cell.atoms().iter().enumerate() {
            let item = &species[entry.species];
            let mut basis = Vec::new();
            for spin in 0..spinor {
                for (channel, projector) in item.projectors.iter().enumerate() {
                    for mu in 0..2 * projector.l + 1 {
                        basis.push((spin, channel, projector.l, mu));
                    }
                }
            }
            let n = basis.len();
            assert_eq!(d[atom].len(), n * n);
            for (j, b) in basis.iter().enumerate() {
                for (i, a) in basis.iter().enumerate() {
                    let expected = if (a.0, a.2, a.3) == (b.0, b.2, b.3) {
                        item.d_ion.get(a.1, b.1)
                    } else {
                        0.0
                    };
                    assert_eq!(d[atom][i + n * j], Complex64::new(expected, 0.0));
                }
            }
        }
    }
    assert!(matches!(
        ionic_d_blocks(&cell, &species, 3).unwrap_err(),
        PlanewaveError::InvalidData { .. }
    ));
}

#[test]
fn block_updates_spin_blocks_and_typed_errors() {
    let (cell, species) = mixed_cell(5.0);
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let sizes: Vec<usize> = ionic_d_blocks(&cell, &species, 1)
        .unwrap()
        .iter()
        .map(|block| block.len().isqrt())
        .collect();
    let build = |mode: GSphere, d: Vec<Vec<Complex64>>| {
        let layout = Layout::new(&cell, [0.0; 3], 1.5, mode, box_, ProcessGrid::serial(), 2);
        let operator = PlaneWaveOperator::new(
            CpuEngine::serial(),
            box_,
            &cell,
            1,
            real_potential(box_),
            layout.table(&cell, &species, 2),
            vec![(ID, Arc::clone(&layout.map))],
            d,
            1,
        );
        (layout, operator)
    };
    let real = blocks(&sizes, true, 3);
    let other = blocks(&sizes, true, 4);
    let complex = blocks(&sizes, false, 5);
    for mode in [GSphere::Full, GSphere::RealGamma] {
        let (layout, operator) = build(mode, real.clone());
        let mut updated = operator.unwrap();
        let mut fresh = build(mode, other.clone()).1.unwrap();
        updated.update_d_blocks(&other).unwrap();
        let psi = layout.fill(1, |g, _, band| real_orbital(g, band));
        let (mut a, mut b) = (layout.zeros(1), layout.zeros(1));
        let compact = {
            let mut block = layout.zeros(1);
            let values = layout.values(&psi);
            for (target, (_, value)) in block.data_mut().iter_mut().zip(values) {
                *target = value;
            }
            block
        };
        updated.apply(&compact, &mut a, None).unwrap();
        fresh.apply(&compact, &mut b, None).unwrap();
        assert_eq!(a.data_slice(), b.data_slice());

        assert!(matches!(
            updated.update_d_blocks(&other[1..]).unwrap_err(),
            PlanewaveError::ShapeMismatch { .. }
        ));
        assert!(matches!(
            updated.set_overlap(Some(&other[1..])).unwrap_err(),
            PlanewaveError::ShapeMismatch { .. }
        ));
        let mut bad = other.clone();
        bad[0][0].re = f64::NAN;
        assert!(matches!(
            updated.set_overlap(Some(&bad)).unwrap_err(),
            PlanewaveError::NonFinite { .. }
        ));
        // A block of the other sphere mode is refused.
        let wrong = match mode {
            GSphere::Full => GSphere::RealGamma,
            GSphere::RealGamma => GSphere::Full,
        };
        let wrong = Layout::new(&cell, [0.0; 3], 1.5, wrong, box_, ProcessGrid::serial(), 2);
        assert!(matches!(
            updated
                .apply(&wrong.zeros(1), &mut wrong.zeros(1), None)
                .unwrap_err(),
            PlanewaveError::ModeMismatch { .. }
        ));
        assert!(matches!(
            block_norms_sq(&wrong.sphere, &compact, 0).unwrap_err(),
            PlanewaveError::ModeMismatch { .. }
        ));
    }
    // Real orbitals cannot hold the image of a complex D.
    assert!(matches!(
        build(GSphere::RealGamma, complex).1.err().unwrap(),
        PlanewaveError::InvalidData { .. }
    ));
}

#[test]
fn collinear_blocks_act_on_their_own_spin() {
    let (cell, species) = mixed_cell(5.0);
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let grid = ProcessGrid::serial();
    let sphere = Arc::new(Sphere::new([0.1, 0.2, 0.0], 1.5, GSphere::Full, &cell).unwrap());
    let slots = [KsId { k: 0, spin: 0 }, KsId { k: 0, spin: 1 }];
    let scalar = real_potential(box_);
    let values = scalar.as_slice().unwrap();
    let [n0, n1, n2] = box_.dims();
    let doubled: Vec<f64> = values.iter().chain(values).copied().collect();
    let pair = TypedTensor::from_vec_col_major([n0, n1, n2, 2], doubled).unwrap();
    let sizes: Vec<usize> = ionic_d_blocks(&cell, &species, 1)
        .unwrap()
        .iter()
        .map(|block| block.len().isqrt())
        .collect();
    let (up, down) = (blocks(&sizes, false, 8), blocks(&sizes, false, 9));
    let apply = |slots: &[KsId], potential: TypedTensor<f64>, d: Vec<Vec<Complex64>>| {
        let entries: Vec<_> = slots.iter().map(|&id| (id, Arc::clone(&sphere))).collect();
        let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
        let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), box_).unwrap());
        let table = ProjectorTable::new(
            &cell,
            &species,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            &entries,
            2,
            Q_MAX,
        )
        .unwrap();
        let mut operator = PlaneWaveOperator::new(
            CpuEngine::serial(),
            box_,
            &cell,
            1,
            potential,
            table,
            slots.iter().map(|&id| (id, Arc::clone(&map))).collect(),
            d,
            1,
        )
        .unwrap();
        let bands = BandMap::block_cyclic(&vec![2; slots.len()], &grid, 1, false).unwrap();
        let zeros = || {
            WaveBlock::<f64>::zeros(
                slots.to_vec(),
                GSphere::Full,
                1,
                Arc::clone(&grid),
                Arc::clone(&g_map),
                bands.clone(),
            )
            .unwrap()
        };
        let (mut psi, mut h) = (zeros(), zeros());
        let n = 2 * sphere.len();
        for (index, value) in psi.data_mut().iter_mut().enumerate() {
            *value = real_orbital([index as i32 % n as i32, 1, 2], 0);
        }
        operator.apply(&psi, &mut h, None).unwrap();
        let mut diag = TypedTensor::from_vec_col_major(
            [sphere.len(), 1, slots.len()],
            vec![0.0; sphere.len() * slots.len()],
        )
        .unwrap();
        operator.diagonals(slots, &mut diag, None).unwrap();
        (h.data_slice().to_vec(), diag.as_slice().unwrap().to_vec())
    };
    let both = apply(&slots, pair, up.iter().chain(&down).cloned().collect());
    for (spin, d) in [up, down].into_iter().enumerate() {
        let one = apply(&slots[..1], real_potential(box_), d);
        let half = one.0.len();
        for (actual, expected) in both.0[half * spin..].iter().zip(&one.0) {
            close_c(*actual, *expected, 10.0, "collinear H psi");
        }
        let half = one.1.len();
        for (actual, expected) in both.1[half * spin..].iter().zip(&one.1) {
            close(*actual, *expected, 10.0, "collinear H diagonal");
        }
    }
}
