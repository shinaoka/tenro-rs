//! Steady-state allocation count of the FFTs and the box map.
//! This target owns the process allocator, so it stays a separate test binary.
#![allow(unsafe_code)] // A counting global allocator must be declared `unsafe impl`.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell as ThreadCell;
use std::sync::Arc;

use common::{cubic_cell, hermite_g_field};
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex64, TypedTensor};
use tenro_planewave::{
    BandMap, BoxMap, DenseFft, DenseLayout, FftBox, GField, GMap, GSphere, KsId, ProcessGrid,
    RealField, Sphere, SphereBoxMap, WaveBlock, WavefunctionFft,
};

struct CountingAllocator;

// Per-thread counters: another thread in the process (the test harness
// watchdog, a pool worker, or a concurrently running test) may allocate while
// a measurement is armed. A measurement arms the calling thread and every
// thread of the measured engine's team; unrelated threads stay unarmed.
thread_local! {
    static ARMED: ThreadCell<bool> = const { ThreadCell::new(false) };
    static ALLOCATIONS: ThreadCell<usize> = const { ThreadCell::new(0) };
}

fn note_allocation() {
    // `try_with` keeps the hook from panicking during thread teardown.
    let _ = ARMED.try_with(|armed| {
        if armed.get() {
            let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        }
    });
}

// SAFETY: forwards every method to the system allocator unchanged; the counter
// only observes calls on armed threads while armed.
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

const MAX_TEAM: usize = 64;

fn arm_here() {
    ALLOCATIONS.with(|count| count.set(0));
    ARMED.with(|armed| armed.set(true));
}

fn disarm_here() -> usize {
    ARMED.with(|armed| armed.set(false));
    ALLOCATIONS.with(|count| count.get())
}

/// Arm and reset the counters on every thread of `engine`'s team: the calling
/// thread and each pool worker. Unrelated threads stay unarmed.
fn arm_team(engine: &mut CpuEngine) {
    let n = engine.num_threads();
    assert!(n <= MAX_TEAM, "team width {n} exceeds {MAX_TEAM}");
    if n > 1 {
        let shares = [1usize; MAX_TEAM];
        let mut slots = [(); MAX_TEAM];
        engine
            .with_exec(|exec| {
                exec.token()
                    .fork_sized_slots(&shares[..n], &mut slots[..n], |task, _, _| {
                        if task > 0 {
                            arm_here();
                        }
                    })
            })
            .expect("with_exec")
            .expect("fork_sized_slots");
    }
    // Task 0 runs on the calling thread; arm it after the fork wrapper returns
    // so the wrapper's own bookkeeping is not counted.
    arm_here();
}

fn disarm_team(engine: &mut CpuEngine) -> usize {
    let calling = disarm_here();
    let n = engine.num_threads();
    assert!(n <= MAX_TEAM, "team width {n} exceeds {MAX_TEAM}");
    if n == 1 {
        return calling;
    }
    let shares = [1usize; MAX_TEAM];
    let mut slots = [0usize; MAX_TEAM];
    engine
        .with_exec(|exec| {
            exec.token()
                .fork_sized_slots(&shares[..n], &mut slots[..n], |task, slot, _| {
                    if task > 0 {
                        *slot = disarm_here();
                    }
                })
        })
        .expect("with_exec")
        .expect("fork_sized_slots");
    calling + slots[1..n].iter().sum::<usize>()
}

fn measure(engine: &mut CpuEngine, operation: impl FnOnce(&mut CpuEngine)) -> usize {
    arm_team(engine);
    operation(engine);
    disarm_team(engine)
}

#[test]
fn fft_and_box_map_do_not_allocate_after_warmup() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let grid = ProcessGrid::serial();
    let slots = vec![KsId { k: 0, spin: 0 }];
    let id0 = slots[0];
    let g_map = Arc::new(GMap::partition(&[(id0, Arc::clone(&sphere))], &grid).unwrap());
    let band_map = BandMap::block_cyclic(&[2usize], &grid, 1, false).unwrap();
    let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), box_).unwrap());
    let mut psi = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map,
    )
    .unwrap();
    let n_g = sphere.len();
    let mut rng = 5u64;
    for b in 0..2 {
        for g in 0..n_g {
            let idx = g + n_g * b;
            psi.data_mut()[idx] = Complex64::new(common::lcg(&mut rng), common::lcg(&mut rng));
        }
    }
    let mut out = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        BandMap::block_cyclic(&[2usize], &grid, 1, false).unwrap(),
    )
    .unwrap();
    let mut engine = CpuEngine::serial();
    let mut fft = WavefunctionFft::new(
        &mut engine,
        box_,
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        vec![(slots[0], map)],
        1,
    )
    .unwrap();
    let v = TypedTensor::from_vec_col_major([8, 8, 8], vec![1.0f64; box_.len()]).unwrap();
    for _ in 0..2 {
        fft.apply_local(&mut engine, &v, &psi, &mut out).unwrap();
    }
    assert_eq!(
        measure(&mut engine, |engine| fft
            .apply_local(engine, &v, &psi, &mut out)
            .unwrap()),
        0,
        "apply_local allocated after warm-up"
    );

    let weights = vec![vec![1.0f64, 0.5]];
    let mut rho = TypedTensor::from_vec_col_major([8, 8, 8, 1], vec![0.0f64; box_.len()]).unwrap();
    for _ in 0..2 {
        fft.accumulate_density(&mut engine, &psi, &weights, &mut rho)
            .unwrap();
    }
    assert_eq!(
        measure(&mut engine, |engine| fft
            .accumulate_density(engine, &psi, &weights, &mut rho)
            .unwrap()),
        0,
        "accumulate_density allocated after warm-up"
    );

    let dense_sphere = Arc::new(Sphere::density(2.0, &cell).unwrap());
    let mut dense_fft =
        DenseFft::new(DenseLayout::serial(), Arc::clone(&dense_sphere), box_).unwrap();
    let g_field = GField::new(
        Arc::clone(&dense_sphere),
        hermite_g_field(&dense_sphere, 1, 7),
    )
    .unwrap();
    let mut r_field = RealField::zeros(box_, 1).unwrap();
    for _ in 0..2 {
        tenro_planewave::g_to_real(&mut dense_fft, &mut engine, &g_field, &mut r_field).unwrap();
    }
    assert_eq!(
        measure(&mut engine, |engine| tenro_planewave::g_to_real(
            &mut dense_fft,
            engine,
            &g_field,
            &mut r_field
        )
        .unwrap()),
        0,
        "DenseFft to_box allocated after warm-up"
    );
    let mut g_back = GField::zeros(Arc::clone(&dense_sphere), 1).unwrap();
    for _ in 0..2 {
        tenro_planewave::real_to_g(&mut dense_fft, &mut engine, &r_field, &mut g_back).unwrap();
    }
    assert_eq!(
        measure(&mut engine, |engine| tenro_planewave::real_to_g(
            &mut dense_fft,
            engine,
            &r_field,
            &mut g_back
        )
        .unwrap()),
        0,
        "DenseFft from_box allocated after warm-up"
    );

    let dense_box = FftBox::new([12, 12, 12]).unwrap();
    let mut box_map =
        BoxMap::new(box_, dense_box, DenseLayout::serial(), Arc::clone(&grid)).unwrap();
    let coarse_field = RealField::zeros(box_, 1).unwrap();
    let mut dense_field = RealField::zeros(dense_box, 1).unwrap();
    for _ in 0..2 {
        box_map
            .coarse_to_dense(&mut engine, &coarse_field, &mut dense_field)
            .unwrap();
    }
    assert_eq!(
        measure(&mut engine, |engine| box_map
            .coarse_to_dense(engine, &coarse_field, &mut dense_field)
            .unwrap()),
        0,
        "BoxMap coarse_to_dense allocated after warm-up"
    );
    let mut coarse_back = RealField::zeros(box_, 1).unwrap();
    for _ in 0..2 {
        box_map
            .dense_to_coarse(&mut engine, &dense_field, &mut coarse_back)
            .unwrap();
    }
    assert_eq!(
        measure(&mut engine, |engine| box_map
            .dense_to_coarse(engine, &dense_field, &mut coarse_back)
            .unwrap()),
        0,
        "BoxMap dense_to_coarse allocated after warm-up"
    );

    // Multi-thread engine with batch_size > 1.
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.1, -0.2, 0.05], 1.5, GSphere::Full, &cell).unwrap());
    let box_ = FftBox::new([10, 8, 12]).unwrap();
    let grid = ProcessGrid::serial();
    let slots = vec![KsId { k: 0, spin: 0 }];
    let id0 = slots[0];
    let g_map = Arc::new(GMap::partition(&[(id0, Arc::clone(&sphere))], &grid).unwrap());
    let band_map = BandMap::block_cyclic(&[4usize], &grid, 1, false).unwrap();
    let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), box_).unwrap());
    let mut psi = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map.clone(),
    )
    .unwrap();
    let n_g = sphere.len();
    let mut rng = 77u64;
    for b in 0..4 {
        for g in 0..n_g {
            psi.data_mut()[g + n_g * b] =
                Complex64::new(common::lcg(&mut rng), common::lcg(&mut rng));
        }
    }
    let mut out = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map,
    )
    .unwrap();
    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    let mut engine = CpuEngine::try_new(pool).unwrap();
    assert_eq!(engine.num_threads(), 2);
    let mut fft = WavefunctionFft::new(
        &mut engine,
        box_,
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        vec![(id0, map)],
        2,
    )
    .unwrap();
    let [n0, n1, n2] = box_.dims();
    let v = TypedTensor::from_vec_col_major([n0, n1, n2], vec![1.25f64; box_.len()]).unwrap();
    for _ in 0..2 {
        fft.apply_local(&mut engine, &v, &psi, &mut out).unwrap();
    }
    assert_eq!(
        measure(&mut engine, |engine| fft
            .apply_local(engine, &v, &psi, &mut out)
            .unwrap()),
        0,
        "multithread apply_local allocated after warm-up"
    );
    let weights = vec![vec![1.0f64, 0.5, 0.25, -0.25]];
    let mut rho =
        TypedTensor::from_vec_col_major([n0, n1, n2, 1], vec![0.0f64; box_.len()]).unwrap();
    for _ in 0..2 {
        fft.accumulate_density(&mut engine, &psi, &weights, &mut rho)
            .unwrap();
    }
    assert_eq!(
        measure(&mut engine, |engine| fft
            .accumulate_density(engine, &psi, &weights, &mut rho)
            .unwrap()),
        0,
        "multithread accumulate_density allocated after warm-up"
    );
}

#[test]
fn apply_local_ignores_allocations_on_other_threads() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let grid = ProcessGrid::serial();
    let slots = vec![KsId { k: 0, spin: 0 }];
    let id0 = slots[0];
    let g_map = Arc::new(GMap::partition(&[(id0, Arc::clone(&sphere))], &grid).unwrap());
    let band_map = BandMap::block_cyclic(&[2usize], &grid, 1, false).unwrap();
    let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), box_).unwrap());
    let mut psi = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map.clone(),
    )
    .unwrap();
    let n_g = sphere.len();
    let mut rng = 5u64;
    for b in 0..2 {
        for g in 0..n_g {
            psi.data_mut()[g + n_g * b] =
                Complex64::new(common::lcg(&mut rng), common::lcg(&mut rng));
        }
    }
    let mut out = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map,
    )
    .unwrap();
    let mut engine = CpuEngine::serial();
    let mut fft = WavefunctionFft::new(
        &mut engine,
        box_,
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        vec![(id0, map)],
        1,
    )
    .unwrap();
    let v = TypedTensor::from_vec_col_major([8, 8, 8], vec![1.0f64; box_.len()]).unwrap();
    for _ in 0..2 {
        fft.apply_local(&mut engine, &v, &psi, &mut out).unwrap();
    }

    // Another thread allocating continuously must not be counted by the
    // measuring thread's apply_local.
    let stop = Arc::new(AtomicBool::new(false));
    let started = Arc::new(AtomicBool::new(false));
    let worker = {
        let stop = Arc::clone(&stop);
        let started = Arc::clone(&started);
        std::thread::spawn(move || {
            let mut iters = 0usize;
            while !stop.load(Ordering::Relaxed) {
                let mut scratch = Vec::with_capacity(4096);
                scratch.push(1u8);
                std::hint::black_box(&scratch);
                iters += 1;
                started.store(true, Ordering::Relaxed);
            }
            iters
        })
    };
    while !started.load(Ordering::Relaxed) {
        std::hint::spin_loop();
    }
    for _ in 0..64 {
        assert_eq!(
            measure(&mut engine, |engine| fft
                .apply_local(engine, &v, &psi, &mut out)
                .unwrap()),
            0,
            "apply_local counted another thread's allocation"
        );
    }
    stop.store(true, Ordering::Relaxed);
    assert!(worker.join().unwrap() > 0);
}

#[test]
fn pooled_worker_allocations_are_counted_and_other_threads_ignored() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    let mut engine = CpuEngine::try_new(pool).unwrap();
    assert_eq!(engine.num_threads(), 2);

    let run_fork = |engine: &mut CpuEngine, inject: bool| {
        engine
            .with_exec(|exec| {
                let shares = [1usize, 1];
                let mut slots = [(); 2];
                exec.token()
                    .fork_sized_slots(&shares, &mut slots, |task, _, _| {
                        if inject && task == 1 {
                            let mut scratch = Vec::with_capacity(64);
                            scratch.push(1u8);
                            std::hint::black_box(&scratch);
                        }
                    })
            })
            .unwrap()
            .unwrap();
    };
    // Warm up the team's dispatch path before measuring.
    run_fork(&mut engine, false);

    // An unrelated background thread allocating continuously must stay
    // ignored, while a single allocation on pool worker task 1 is caught.
    let stop = Arc::new(AtomicBool::new(false));
    let started = Arc::new(AtomicBool::new(false));
    let background = {
        let stop = Arc::clone(&stop);
        let started = Arc::clone(&started);
        std::thread::spawn(move || {
            let mut iters = 0usize;
            while !stop.load(Ordering::Relaxed) {
                let mut scratch = Vec::with_capacity(4096);
                scratch.push(1u8);
                std::hint::black_box(&scratch);
                iters += 1;
                started.store(true, Ordering::Relaxed);
            }
            iters
        })
    };
    while !started.load(Ordering::Relaxed) {
        std::hint::spin_loop();
    }

    let quiet = measure(&mut engine, |engine| run_fork(engine, false));
    assert_eq!(quiet, 0, "counted an unrelated background allocation");

    let injected = measure(&mut engine, |engine| run_fork(engine, true));
    assert_eq!(injected, 1, "pooled worker allocation was not counted");

    stop.store(true, Ordering::Relaxed);
    assert!(background.join().unwrap() > 0);
}
