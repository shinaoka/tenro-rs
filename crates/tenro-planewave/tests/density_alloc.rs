//! Steady-state allocation count of the smooth valence density.
//! This target owns the process allocator, so it stays a separate test binary.
#![allow(unsafe_code)] // A counting global allocator must be declared `unsafe impl`.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell as ThreadCell;
use std::sync::Arc;

use common::{cubic_cell, lcg};
use tenferro_cpu::CpuEngine;
use tenferro_tensor::Complex64;
use tenro_planewave::{
    BandMap, DenseLayout, Density, FftBox, GMap, GSphere, KsId, ProcessGrid, RealField, Sphere,
    SphereBoxMap, WaveBlock,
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
fn density_does_not_allocate_after_warmup() {
    let cell = cubic_cell(4.0);
    let sphere = Arc::new(Sphere::new([0.0, 0.0, 0.0], 2.0, GSphere::Full, &cell).unwrap());
    let coarse = FftBox::new([8, 8, 8]).unwrap();
    let dense = FftBox::new([12, 12, 12]).unwrap();
    let grid = ProcessGrid::serial();
    let slots = vec![KsId { k: 0, spin: 0 }];
    let id = slots[0];
    let g_map = Arc::new(GMap::partition(&[(id, Arc::clone(&sphere))], &grid).unwrap());
    let band_map = BandMap::block_cyclic(&[2usize], &grid, 1, false).unwrap();
    let n_g = sphere.len();
    let mut psi = WaveBlock::<f64>::zeros(
        slots.clone(),
        GSphere::Full,
        1,
        Arc::clone(&grid),
        Arc::clone(&g_map),
        band_map,
    )
    .unwrap();
    let mut rng = 91u64;
    for band in 0..2 {
        for g in 0..n_g {
            psi.data_mut()[g + n_g * band] = Complex64::new(lcg(&mut rng), lcg(&mut rng));
        }
    }
    let map = Arc::new(SphereBoxMap::coarse(Arc::clone(&sphere), coarse).unwrap());
    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    let mut engine = CpuEngine::try_new(pool).unwrap();
    let mut density = Density::new(
        &mut engine,
        cell.volume(),
        coarse,
        dense,
        DenseLayout::serial(),
        Arc::clone(&grid),
        slots.clone(),
        Arc::clone(&g_map),
        vec![(id, map)],
        1,
    )
    .unwrap();
    let weights = vec![vec![1.0f64, 0.5]];
    let mut coarse_field = RealField::zeros(coarse, 1).unwrap();
    let mut dense_field = RealField::zeros(dense, 1).unwrap();
    for _ in 0..2 {
        density
            .compute_coarse(&mut engine, &psi, &weights, &mut coarse_field)
            .unwrap();
        density
            .compute_dense(&mut engine, &psi, &weights, &mut dense_field)
            .unwrap();
    }
    assert_eq!(
        measure(&mut engine, |engine| density
            .compute_coarse(engine, &psi, &weights, &mut coarse_field)
            .unwrap()),
        0,
        "Density::compute_coarse allocated after warm-up"
    );
    assert_eq!(
        measure(&mut engine, |engine| density
            .compute_dense(engine, &psi, &weights, &mut dense_field)
            .unwrap()),
        0,
        "Density::compute_dense allocated after warm-up"
    );
}
