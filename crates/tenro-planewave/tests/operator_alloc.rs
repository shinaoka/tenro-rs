//! Steady-state allocation count of the block H operator (step 2a.4, #98).
//! This target owns the process allocator, so it stays a separate test binary.
#![allow(unsafe_code)] // A counting global allocator must be declared `unsafe impl`.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell as ThreadCell;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use common::random_complex;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex64, TypedTensor};
use tenro_atomdata::bessel::extended_q_max;
use tenro_atomdata::synthetic;
use tenro_crystal::{Atom, Cell};
use tenro_planewave::atoms::ProjectorTable;
use tenro_planewave::eigen::SharedEngine;
use tenro_planewave::{
    AugmentationIntegrals, BandMap, BlockOperator, DenseLayout, Density, FftBox, GField, GMap,
    GSphere, KsId, PlaneWaveOperator, ProcessGrid, RealField, Sphere, SphereBoxMap, WaveBlock,
    ionic_d_blocks,
};

struct CountingAllocator;

// Per-thread / team-scoped allocation counting: only threads tagged with the
// active measurement epoch are counted, so allocations on unrelated threads
// (libtest's watchdog thread, concurrent tests, or background threads) never
// pollute a measurement, while allocations on both the calling thread and every
// worker of the measured `CpuEngine` team are observed deterministically.
static NEXT_EPOCH: AtomicU64 = AtomicU64::new(1);
static ACTIVE_EPOCH: AtomicU64 = AtomicU64::new(0);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static MEASURE_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static THREAD_EPOCH: ThreadCell<u64> = const { ThreadCell::new(0) };
}

fn note_allocation() {
    let active = ACTIVE_EPOCH.load(Ordering::Relaxed);
    if active == 0 {
        return;
    }
    // `try_with` keeps the hook from panicking during thread teardown.
    let _ = THREAD_EPOCH.try_with(|epoch| {
        if epoch.get() == active {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
    });
}

// SAFETY: forwards every method to the system allocator unchanged; the counter
// only observes calls on threads tagged with the active measurement epoch.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            note_allocation();
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            note_allocation();
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

struct DisarmGuard;

impl Drop for DisarmGuard {
    fn drop(&mut self) {
        ACTIVE_EPOCH.store(0, Ordering::Release);
    }
}

fn measure(operation: impl FnOnce()) -> usize {
    let _lock = MEASURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let epoch = NEXT_EPOCH.fetch_add(1, Ordering::Relaxed);
    THREAD_EPOCH.with(|cell| cell.set(epoch));
    ALLOCATIONS.store(0, Ordering::Relaxed);
    ACTIVE_EPOCH.store(epoch, Ordering::Release);
    let _disarm = DisarmGuard;
    operation();
    drop(_disarm);
    THREAD_EPOCH.with(|cell| cell.set(0));
    ALLOCATIONS.load(Ordering::Acquire)
}

fn measure_with_engine(engine: &SharedEngine, operation: impl FnOnce()) -> usize {
    let _lock = MEASURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let epoch = NEXT_EPOCH.fetch_add(1, Ordering::Relaxed);
    THREAD_EPOCH.with(|cell| cell.set(epoch));
    engine
        .borrow_mut()
        .with_exec(|exec| {
            let _ = exec.token().broadcast(|_| {
                THREAD_EPOCH.with(|cell| cell.set(epoch));
            });
        })
        .expect("tag team threads");
    ALLOCATIONS.store(0, Ordering::Relaxed);
    ACTIVE_EPOCH.store(epoch, Ordering::Release);
    let _disarm = DisarmGuard;
    operation();
    drop(_disarm);
    THREAD_EPOCH.with(|cell| cell.set(0));
    ALLOCATIONS.load(Ordering::Acquire)
}

fn potential(box_: FftBox) -> TypedTensor<f64> {
    let [n0, n1, n2] = box_.dims();
    let mut data = vec![0.0f64; box_.len()];
    for i2 in 0..n2 {
        for i1 in 0..n1 {
            for i0 in 0..n0 {
                let phase = 2.0
                    * std::f64::consts::PI
                    * (i0 as f64 / n0 as f64 + 0.5 * i1 as f64 / n1 as f64);
                data[i0 + n0 * (i1 + n1 * i2)] = 0.4 + 0.2 * phase.cos();
            }
        }
    }
    TypedTensor::from_vec_col_major([n0, n1, n2], data).unwrap()
}

fn hermitian(n: usize, seed: u64) -> Vec<Complex64> {
    let mut rng = seed;
    let mut raw = vec![Complex64::new(0.0, 0.0); n * n];
    for value in &mut raw {
        *value = random_complex(&mut rng);
    }
    let mut d = vec![Complex64::new(0.0, 0.0); n * n];
    for col in 0..n {
        for row in 0..n {
            d[row + n * col] = (raw[row + n * col] + raw[col + n * row].conj()) * 0.5;
        }
    }
    d
}

fn species_18_projectors() -> tenro_atomdata::Species {
    let mut species = synthetic::norm_conserving().unwrap();
    let s = species.projectors[0].clone();
    let p = species.projectors[1].clone();
    let mut d = p.clone();
    d.l = 2;
    species.projectors = vec![s.clone(), s, p.clone(), p, d.clone(), d];
    species
}

#[test]
fn operator_apply_and_diagonals_do_not_allocate_after_warmup() {
    let species = synthetic::norm_conserving().unwrap();
    let cell = Cell::new(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        vec![
            Atom::new([0.0, 0.0, 0.0], 0).unwrap(),
            Atom::new([0.25, 0.25, 0.25], 0).unwrap(),
        ],
    )
    .unwrap();
    let coarse = FftBox::new([8, 8, 8]).unwrap();
    let grid = ProcessGrid::serial();
    let slots = vec![KsId { k: 0, spin: 0 }, KsId { k: 1, spin: 0 }];
    let spheres = [
        Arc::new(Sphere::new([0.0, 0.0, 0.0], 1.2, GSphere::Full, &cell).unwrap()),
        Arc::new(Sphere::new([0.1, -0.2, 0.15], 1.2, GSphere::Full, &cell).unwrap()),
    ];
    let entries = vec![
        (slots[0], Arc::clone(&spheres[0])),
        (slots[1], Arc::clone(&spheres[1])),
    ];
    let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
    let maps = vec![
        (
            slots[0],
            Arc::new(SphereBoxMap::coarse(Arc::clone(&spheres[0]), coarse).unwrap()),
        ),
        (
            slots[1],
            Arc::new(SphereBoxMap::coarse(Arc::clone(&spheres[1]), coarse).unwrap()),
        ),
    ];
    let table = ProjectorTable::new(
        &cell,
        std::slice::from_ref(&species),
        Arc::clone(&grid),
        Arc::clone(&g_map),
        &entries,
        1,
        4.0,
    )
    .unwrap();
    let basis: usize = species
        .projectors
        .iter()
        .map(|channel| 2 * channel.l + 1)
        .sum();
    let d_blocks = vec![hermitian(basis, 11), hermitian(basis, 22)];
    let band_map = BandMap::block_cyclic(&[2, 2], &grid, 1, false).unwrap();
    let mut operator = PlaneWaveOperator::new(
        CpuEngine::serial(),
        coarse,
        &cell,
        1,
        potential(coarse),
        table,
        maps,
        d_blocks,
        1,
    )
    .unwrap();

    let mut psi = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map.clone(),
    )
    .unwrap();
    let mut rng = 33u64;
    for (slot, id) in slots.iter().enumerate() {
        let n_g = g_map.local_slot(*id).unwrap().len();
        let g_max = psi.data().shape()[0];
        for band in 0..2 {
            for row in 0..n_g {
                psi.data_mut()[row + g_max * (band + 2 * slot)] = random_complex(&mut rng);
            }
        }
    }
    let mut h = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map,
    )
    .unwrap();
    let g_max_buf = psi.data().shape()[0] + 1;
    let mut diag = TypedTensor::from_vec_col_major(
        [g_max_buf, 1, slots.len()],
        vec![0.0f64; g_max_buf * slots.len()],
    )
    .unwrap();

    for _ in 0..2 {
        operator.apply(&psi, &mut h, None).unwrap();
        operator.diagonals(&slots, &mut diag, None).unwrap();
    }
    assert_eq!(
        measure(|| operator.apply(&psi, &mut h, None).unwrap()),
        0,
        "operator apply allocated after warm-up"
    );
    assert_eq!(
        measure(|| operator.diagonals(&slots, &mut diag, None).unwrap()),
        0,
        "operator diagonals allocated after warm-up"
    );
    let other = potential(coarse);
    operator.update_potential(&other).unwrap();
    operator.update_potential(&other).unwrap();
    assert_eq!(
        measure(|| operator.update_potential(&other).unwrap()),
        0,
        "operator update_potential allocated after warm-up"
    );
}

#[test]
fn operator_apply_eight_threads_does_not_allocate_after_warmup() {
    // 18 projectors/atom, 4 atoms, 416 bands: all three per-atom nonlocal
    // contractions (B^H psi, D P, B X) exceed tcontract's FaerLimit::c64
    // (1 << 17 = 131,072), which previously caused per-atom PackedPlan rebuilds
    // and TeamSet barrier reallocations at 8 threads (issue #98).
    let species = species_18_projectors();
    let basis: usize = species
        .projectors
        .iter()
        .map(|channel| 2 * channel.l + 1)
        .sum();
    assert_eq!(basis, 18);

    let n_atoms = 4usize;
    let n_bands = 416usize;
    let threads = 8usize;
    let a = 9.0;
    let cell = Cell::new(
        [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        vec![
            Atom::new([0.0, 0.0, 0.0], 0).unwrap(),
            Atom::new([0.25, 0.25, 0.25], 0).unwrap(),
            Atom::new([0.5, 0.1, 0.6], 0).unwrap(),
            Atom::new([0.75, 0.6, 0.3], 0).unwrap(),
        ],
    )
    .unwrap();
    let coarse = FftBox::new([12, 12, 12]).unwrap();
    let grid = ProcessGrid::serial();
    let slot = KsId { k: 0, spin: 0 };
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let n_g = sphere.len();
    assert!(
        basis * basis * n_bands > (1 << 17) && basis * n_g * n_bands > (1 << 17),
        "test shape must exceed tcontract FaerLimit::c64 (n_g={n_g}, basis={basis}, n_bands={n_bands})"
    );
    let entries = vec![(slot, Arc::clone(&sphere))];
    let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
    let maps = vec![(
        slot,
        Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), coarse).unwrap()),
    )];
    let table = ProjectorTable::new(
        &cell,
        std::slice::from_ref(&species),
        Arc::clone(&grid),
        Arc::clone(&g_map),
        &entries,
        n_atoms,
        6.0,
    )
    .unwrap();
    let d_blocks: Vec<Vec<Complex64>> = (0..n_atoms)
        .map(|atom| hermitian(basis, 101 + atom as u64))
        .collect();
    let band_map = BandMap::block_cyclic(&[n_bands], &grid, 1, false).unwrap();

    let pool = tenferro_cpu::Pool::builder()
        .threads(threads)
        .build()
        .unwrap();
    let engine = CpuEngine::try_new(pool).unwrap();
    assert_eq!(engine.num_threads(), threads);
    let mut operator_8t = PlaneWaveOperator::new(
        engine,
        coarse,
        &cell,
        1,
        potential(coarse),
        table.clone(),
        maps.clone(),
        d_blocks.clone(),
        1,
    )
    .unwrap();
    let shared_engine = operator_8t.engine();

    let mut psi = WaveBlock::<f64>::zeros(
        vec![slot],
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map.clone(),
    )
    .unwrap();
    let mut rng = 0x5eed_cafeu64;
    for value in psi.data_mut() {
        *value = random_complex(&mut rng);
    }
    let mut h_8t = WaveBlock::<f64>::zeros(
        vec![slot],
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map.clone(),
    )
    .unwrap();

    for _ in 0..2 {
        operator_8t.apply(&psi, &mut h_8t, None).unwrap();
    }

    // Confirm the team-scoped counter observes allocations on both the calling
    // thread and a pool worker thread.
    assert!(
        measure_with_engine(&shared_engine, || {
            let v = vec![0u8; 32];
            black_box(&v);
        }) >= 1,
        "team counter missed allocation on calling thread"
    );
    assert!(
        measure_with_engine(&shared_engine, || {
            shared_engine
                .borrow_mut()
                .with_exec(|exec| {
                    let _ = exec.token().broadcast(|worker| {
                        if worker == 1 {
                            let v = vec![0u8; 32];
                            black_box(&v);
                        }
                    });
                })
                .unwrap();
        }) >= 1,
        "team counter missed allocation on pool worker thread"
    );

    // Spawn an unrelated allocator thread to prove per-thread/team counting is
    // deterministic even when another thread allocates concurrently.
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let noise = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            let v = vec![0u8; 64];
            black_box(&v);
        }
    });

    let untimed_allocs = measure_with_engine(&shared_engine, || {
        operator_8t.apply(&psi, &mut h_8t, None).unwrap();
    });
    assert_eq!(
        untimed_allocs, 0,
        "8-thread operator apply allocated after warm-up"
    );

    operator_8t.enable_stage_timing();
    let timed_allocs = measure_with_engine(&shared_engine, || {
        operator_8t.apply(&psi, &mut h_8t, None).unwrap();
    });
    assert_eq!(
        timed_allocs, 0,
        "8-thread timed operator apply allocated after warm-up"
    );
    let timings = operator_8t.take_stage_timings().unwrap();
    assert!(timings.nonlocal_ns > 0);
    assert!(timings.nonlocal_projection_ns > 0);
    assert!(timings.nonlocal_d_ns > 0);
    assert!(timings.nonlocal_back_projection_ns > 0);

    stop.store(true, Ordering::Relaxed);
    noise.join().unwrap();

    // Check determinism across repeated 8-thread calls (bitwise identical) and
    // numerical agreement with the 1-thread operator.
    let mut h_8t_repeat = WaveBlock::<f64>::zeros(
        vec![slot],
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map.clone(),
    )
    .unwrap();
    operator_8t.apply(&psi, &mut h_8t_repeat, None).unwrap();
    assert_eq!(
        h_8t.data_slice(),
        h_8t_repeat.data_slice(),
        "repeated 8-thread apply calls must be bitwise identical"
    );

    let mut operator_1t = PlaneWaveOperator::new(
        CpuEngine::serial(),
        coarse,
        &cell,
        1,
        potential(coarse),
        table,
        maps,
        d_blocks,
        1,
    )
    .unwrap();
    let mut h_1t = WaveBlock::<f64>::zeros(
        vec![slot],
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map,
    )
    .unwrap();
    operator_1t.apply(&psi, &mut h_1t, None).unwrap();
    assert_eq!(
        h_8t.data_slice(),
        h_1t.data_slice(),
        "8-thread H must match 1-thread H bitwise"
    );
}

#[test]
fn operator_apply_g_row_split_small_bands_does_not_allocate_at_8_and_12_threads() {
    // Issue #105: 16 atoms x 18 projectors, n_g large enough that the projector
    // table exceeds the G-row split table-size floor (4 MiB).  With 8 bands
    // at 8 and 12 threads, the nonlocal stage must use the G-row split path and
    // stay allocation-free after warm-up.
    let species = species_18_projectors();
    let basis: usize = species
        .projectors
        .iter()
        .map(|channel| 2 * channel.l + 1)
        .sum();
    assert_eq!(basis, 18);

    let n_atoms = 16usize;
    let n_bands = 8usize;
    let a = 9.0;
    let mut atoms = Vec::with_capacity(n_atoms);
    for n2 in 0..2 {
        for n1 in 0..2 {
            for n0 in 0..2 {
                for b in [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]] {
                    atoms.push(
                        Atom::new(
                            [
                                (n0 as f64 + b[0]) / 2.0,
                                (n1 as f64 + b[1]) / 2.0,
                                (n2 as f64 + b[2]) / 2.0,
                            ],
                            0,
                        )
                        .unwrap(),
                    );
                }
            }
        }
    }
    let cell = Cell::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]], atoms).unwrap();
    let coarse = FftBox::new([36, 36, 36]).unwrap();
    let grid = ProcessGrid::serial();
    let slot = KsId { k: 0, spin: 0 };
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 17.0, GSphere::Full, &cell).unwrap());
    let n_g = sphere.len();
    let table_bytes = n_g * n_atoms * basis * std::mem::size_of::<Complex64>();
    assert!(
        table_bytes >= (4 << 20),
        "test shape must exceed the G-row split threshold (n_g={n_g}, table_bytes={table_bytes})"
    );
    let entries = vec![(slot, Arc::clone(&sphere))];
    let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
    let maps = vec![(
        slot,
        Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), coarse).unwrap()),
    )];
    let reciprocal = *cell.reciprocal();
    let max_q = sphere
        .g_vecs()
        .iter()
        .map(|&g| {
            let q = [f64::from(g[0]), f64::from(g[1]), f64::from(g[2])];
            let q_cart = [
                q[0] * reciprocal[0][0] + q[1] * reciprocal[1][0] + q[2] * reciprocal[2][0],
                q[0] * reciprocal[0][1] + q[1] * reciprocal[1][1] + q[2] * reciprocal[2][1],
                q[0] * reciprocal[0][2] + q[1] * reciprocal[1][2] + q[2] * reciprocal[2][2],
            ];
            (q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2]).sqrt()
        })
        .fold(0.0f64, f64::max);
    let table = ProjectorTable::new(
        &cell,
        std::slice::from_ref(&species),
        Arc::clone(&grid),
        Arc::clone(&g_map),
        &entries,
        n_atoms,
        extended_q_max(max_q),
    )
    .unwrap();
    let d_blocks: Vec<Vec<Complex64>> = (0..n_atoms)
        .map(|atom| hermitian(basis, 301 + atom as u64))
        .collect();
    let band_map = BandMap::block_cyclic(&[n_bands], &grid, 1, false).unwrap();

    let mut psi = WaveBlock::<f64>::zeros(
        vec![slot],
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map.clone(),
    )
    .unwrap();
    let mut rng = 0x1050_5eedu64;
    for value in psi.data_mut() {
        *value = random_complex(&mut rng);
    }

    let mut serial_operator = PlaneWaveOperator::new(
        CpuEngine::serial(),
        coarse,
        &cell,
        1,
        potential(coarse),
        table.clone(),
        maps.clone(),
        d_blocks.clone(),
        1,
    )
    .unwrap();
    let mut h_serial = WaveBlock::<f64>::zeros(
        vec![slot],
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map.clone(),
    )
    .unwrap();
    serial_operator.apply(&psi, &mut h_serial, None).unwrap();

    for threads in [8usize, 12] {
        let pool = tenferro_cpu::Pool::builder()
            .threads(threads)
            .build()
            .unwrap();
        let engine = CpuEngine::try_new(pool).unwrap();
        assert_eq!(engine.num_threads(), threads);
        let mut operator = PlaneWaveOperator::new(
            engine,
            coarse,
            &cell,
            1,
            potential(coarse),
            table.clone(),
            maps.clone(),
            d_blocks.clone(),
            1,
        )
        .unwrap();
        let shared_engine = operator.engine();
        let mut h = WaveBlock::<f64>::zeros(
            vec![slot],
            GSphere::Full,
            1,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map.clone(),
        )
        .unwrap();
        for _ in 0..2 {
            operator.apply(&psi, &mut h, None).unwrap();
        }
        let untimed_allocs = measure_with_engine(&shared_engine, || {
            operator.apply(&psi, &mut h, None).unwrap();
        });
        assert_eq!(
            untimed_allocs, 0,
            "{threads}-thread G-row split apply allocated after warm-up"
        );
        #[cfg(debug_assertions)]
        assert!(
            operator.nonlocal_g_row_split_taken(),
            "{threads}-thread G-row split path was not taken"
        );
        operator.enable_stage_timing();
        let timed_allocs = measure_with_engine(&shared_engine, || {
            operator.apply(&psi, &mut h, None).unwrap();
        });
        assert_eq!(
            timed_allocs, 0,
            "{threads}-thread timed G-row split apply allocated after warm-up"
        );
        let timings = operator.take_stage_timings().unwrap();
        assert!(timings.nonlocal_ns > 0);
        assert!(timings.nonlocal_projection_ns > 0);
        assert!(timings.nonlocal_d_ns > 0);
        assert!(timings.nonlocal_back_projection_ns > 0);

        let mut h_repeat = WaveBlock::<f64>::zeros(
            vec![slot],
            GSphere::Full,
            1,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map.clone(),
        )
        .unwrap();
        operator.apply(&psi, &mut h_repeat, None).unwrap();
        assert_eq!(
            h.data_slice(),
            h_repeat.data_slice(),
            "repeated {threads}-thread G-row split apply calls must be bitwise identical"
        );

        let scale = h_serial
            .data_slice()
            .iter()
            .map(|value| value.norm())
            .fold(1.0f64, f64::max);
        let max_err = h
            .data_slice()
            .iter()
            .zip(h_serial.data_slice())
            .map(|(actual, expected)| (*actual - *expected).norm())
            .fold(0.0f64, f64::max);
        assert!(
            max_err <= 1.0e-12 * scale,
            "{threads}-thread G-row split mismatch: max_err={max_err:e}, scale={scale:e}"
        );
    }
}

#[test]
fn operator_apply_uneven_projector_chunks_does_not_allocate_after_warmup() {
    // Chunks of 3, 3 and 1 atoms with 4 and 18 projectors per atom: the
    // leading dimension of the chunk `P` and `X` blocks (the chunk's projector
    // count) changes between chunks while the per-atom GEMM shapes repeat.
    let mut small = synthetic::norm_conserving().unwrap();
    small.projectors.truncate(2);
    let species = [small, species_18_projectors()];
    let basis_of = |index: usize| -> usize {
        species[index]
            .projectors
            .iter()
            .map(|channel| 2 * channel.l + 1)
            .sum()
    };
    let atoms = [
        ([0.0, 0.0, 0.0], 0usize),
        ([0.25, 0.25, 0.25], 1),
        ([0.5, 0.1, 0.6], 1),
        ([0.75, 0.6, 0.3], 0),
        ([0.1, 0.7, 0.45], 1),
        ([0.6, 0.4, 0.9], 0),
        ([0.35, 0.85, 0.15], 1),
    ];
    let cell = Cell::new(
        [[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]],
        atoms
            .iter()
            .map(|&(position, index)| Atom::new(position, index).unwrap())
            .collect(),
    )
    .unwrap();
    let coarse = FftBox::new([12, 12, 12]).unwrap();
    let grid = ProcessGrid::serial();
    let slot = KsId { k: 0, spin: 0 };
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let entries = vec![(slot, Arc::clone(&sphere))];
    let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
    let maps = vec![(
        slot,
        Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), coarse).unwrap()),
    )];
    let table = ProjectorTable::new(
        &cell,
        &species,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        &entries,
        3,
        6.0,
    )
    .unwrap();
    let d_blocks: Vec<Vec<Complex64>> = atoms
        .iter()
        .enumerate()
        .map(|(atom, &(_, index))| hermitian(basis_of(index), 301 + atom as u64))
        .collect();
    let band_map = BandMap::block_cyclic(&[30], &grid, 1, false).unwrap();
    let zeros = || {
        WaveBlock::<f64>::zeros(
            vec![slot],
            GSphere::Full,
            1,
            Arc::clone(&grid),
            Arc::clone(&g_map),
            band_map.clone(),
        )
        .unwrap()
    };
    let mut psi = zeros();
    let mut rng = 0x0102_2027u64;
    for value in psi.data_mut() {
        *value = random_complex(&mut rng);
    }
    for threads in [1usize, 4] {
        let engine = if threads == 1 {
            CpuEngine::serial()
        } else {
            let pool = tenferro_cpu::Pool::builder()
                .threads(threads)
                .build()
                .unwrap();
            CpuEngine::try_new(pool).unwrap()
        };
        let mut operator = PlaneWaveOperator::new(
            engine,
            coarse,
            &cell,
            1,
            potential(coarse),
            table.clone(),
            maps.clone(),
            d_blocks.clone(),
            1,
        )
        .unwrap();
        let shared_engine = operator.engine();
        let mut h = zeros();
        for _ in 0..2 {
            operator.apply(&psi, &mut h, None).unwrap();
        }
        let allocations = if threads == 1 {
            measure(|| operator.apply(&psi, &mut h, None).unwrap())
        } else {
            measure_with_engine(&shared_engine, || {
                operator.apply(&psi, &mut h, None).unwrap()
            })
        };
        assert_eq!(
            allocations, 0,
            "{threads}-thread apply with uneven projector chunks allocated after warm-up"
        );
    }
}

#[test]
fn h_and_s_in_both_sphere_modes_do_not_allocate_after_warmup() {
    // H and S with an overlap metric, on full and half spheres, in the
    // band-parallel and the G-row split path; also both diagonals, the D update,
    // the density and the augmentation integrals of an SCF step.
    let species = [species_18_projectors(), synthetic::ultrasoft().unwrap()];
    let basis_of = |index: usize| -> usize {
        species[index]
            .projectors
            .iter()
            .map(|channel| 2 * channel.l + 1)
            .sum()
    };
    let symmetric = |n: usize, seed: u64| -> Vec<Complex64> {
        hermitian(n, seed)
            .iter()
            .map(|value| Complex64::new(value.re, 0.0))
            .collect()
    };
    let slot = KsId { k: 0, spin: 0 };
    let grid = ProcessGrid::serial();
    // (atoms, cutoff, box, bands, threads, G-row split)
    for (n_atoms, cutoff, n, n_bands, threads, split) in [
        (4usize, 2.0, 12usize, 5usize, 1usize, false),
        (4, 2.0, 12, 7, 4, false),
        (20, 15.0, 30, 3, 4, true),
    ] {
        let atoms: Vec<usize> = (0..n_atoms)
            .map(|atom| usize::from(atom % 4 == 3))
            .collect();
        let cell = Cell::new(
            [[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]],
            atoms
                .iter()
                .enumerate()
                .map(|(atom, &index)| {
                    let x = atom as f64 / n_atoms as f64;
                    Atom::new([x, (3.0 * x).fract(), (5.0 * x).fract()], index).unwrap()
                })
                .collect(),
        )
        .unwrap();
        let coarse = FftBox::new([n, n, n]).unwrap();
        let d: Vec<Vec<Complex64>> = atoms
            .iter()
            .enumerate()
            .map(|(atom, &index)| symmetric(basis_of(index), 501 + atom as u64))
            .collect();
        let q: Vec<Vec<Complex64>> = atoms
            .iter()
            .enumerate()
            .map(|(atom, &index)| symmetric(basis_of(index), 601 + atom as u64))
            .collect();
        for mode in [GSphere::Full, GSphere::RealGamma] {
            let sphere = Arc::new(Sphere::new([0.0; 3], cutoff, mode, &cell).unwrap());
            let entries = vec![(slot, Arc::clone(&sphere))];
            let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
            let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), coarse).unwrap());
            let table = ProjectorTable::new(
                &cell,
                &species,
                Arc::clone(&grid),
                Arc::clone(&g_map),
                &entries,
                3,
                6.0,
            )
            .unwrap();
            let engine = if threads == 1 {
                CpuEngine::serial()
            } else {
                let pool = tenferro_cpu::Pool::builder()
                    .threads(threads)
                    .build()
                    .unwrap();
                CpuEngine::try_new(pool).unwrap()
            };
            let mut operator = PlaneWaveOperator::new(
                engine,
                coarse,
                &cell,
                1,
                potential(coarse),
                table,
                vec![(slot, Arc::clone(&map))],
                d.clone(),
                1,
            )
            .unwrap();
            operator.set_overlap(Some(&q)).unwrap();
            let shared = operator.engine();
            let bands =
                BandMap::block_cyclic(&[n_bands], &grid, 2, mode == GSphere::RealGamma).unwrap();
            let zeros = || {
                WaveBlock::<f64>::zeros(
                    vec![slot],
                    mode,
                    1,
                    Arc::clone(&grid),
                    Arc::clone(&g_map),
                    bands.clone(),
                )
                .unwrap()
            };
            let (mut psi, mut h, mut s) = (zeros(), zeros(), zeros());
            let mut rng = 0x2b02u64;
            for value in psi.data_mut() {
                *value = random_complex(&mut rng);
            }
            if mode == GSphere::RealGamma {
                // The G = 0 coefficient of a real orbital is real.
                let g0 = sphere.g0_index().unwrap();
                for band in psi.data_mut().chunks_exact_mut(sphere.len()) {
                    band[g0].im = 0.0;
                }
            }
            let diagonal = || {
                TypedTensor::from_vec_col_major([sphere.len(), 1, 1], vec![0.0f64; sphere.len()])
                    .unwrap()
            };
            let (mut h_diag, mut s_diag) = (diagonal(), diagonal());
            let mut plan = Density::new(
                &mut shared.borrow_mut(),
                cell.volume(),
                coarse,
                coarse,
                DenseLayout::serial(),
                Arc::clone(&grid),
                vec![slot],
                Arc::clone(&g_map),
                vec![(slot, map)],
                1,
            )
            .unwrap();
            let mut rho = RealField::zeros(coarse, 1).unwrap();
            let weights = vec![vec![1.0; n_bands]];
            let what = format!("{mode:?}, {threads} threads, split {split}");
            for round in 0..3 {
                let measured = measure_with_engine(&shared, || {
                    operator.apply(&psi, &mut h, Some(&mut s)).unwrap();
                });
                assert!(round < 2 || measured == 0, "H and S ({what}): {measured}");
                #[cfg(debug_assertions)]
                assert_eq!(operator.nonlocal_g_row_split_taken(), split, "{what}");
                let measured = measure_with_engine(&shared, || {
                    operator.update_d_blocks(&d).unwrap();
                    operator
                        .diagonals(&[slot], &mut h_diag, Some(&mut s_diag))
                        .unwrap();
                });
                assert!(
                    round < 2 || measured == 0,
                    "D update, diagonals ({what}): {measured}"
                );
                let measured = measure_with_engine(&shared, || {
                    plan.compute_coarse(&mut shared.borrow_mut(), &psi, &weights, &mut rho)
                        .unwrap();
                });
                assert!(round < 2 || measured == 0, "density ({what}): {measured}");
            }
        }
    }

    let species = [synthetic::ultrasoft().unwrap()];
    let cell = Cell::new(
        [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        vec![Atom::new([0.1, 0.2, 0.3], 0).unwrap()],
    )
    .unwrap();
    let sphere = Arc::new(Sphere::density(8.0, &cell).unwrap());
    let mut field = GField::zeros(Arc::clone(&sphere), 1).unwrap();
    field.data_mut()[sphere.g0_index().unwrap()] = Complex64::new(0.3, 0.0);
    let mut augmentation = AugmentationIntegrals::new(&cell, &species, 4.1).unwrap();
    let mut d = ionic_d_blocks(&cell, &species, 1).unwrap();
    let mut engine = CpuEngine::serial();
    for round in 0..3 {
        let measured = measure(|| {
            augmentation
                .add_potential_integrals(&mut engine, &field, 1, &mut d)
                .unwrap();
        });
        assert!(
            round < 2 || measured == 0,
            "augmentation integrals: {measured}"
        );
    }
}
