//! Steady-state allocation count of the block H operator (step 2a.4).
//! This target owns the process allocator, so it stays a separate test binary.
#![allow(unsafe_code)] // A counting global allocator must be declared `unsafe impl`.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell as ThreadCell;
use std::sync::Arc;

use common::random_complex;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Complex64, TypedTensor};
use tenro_atomdata::synthetic;
use tenro_crystal::{Atom, Cell};
use tenro_planewave::atoms::ProjectorTable;
use tenro_planewave::{
    BandMap, BlockOperator, FftBox, GMap, GSphere, KsId, PlaneWaveOperator, ProcessGrid, Sphere,
    SphereBoxMap, WaveBlock,
};

struct CountingAllocator;

// Per-thread counters: another thread in the process (the test harness
// watchdog, a pool worker, or a concurrently running test) may allocate while
// a measurement is armed; only the measuring thread's allocations count.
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
// only observes calls on the measuring thread while armed.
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

fn measure(operation: impl FnOnce()) -> usize {
    ALLOCATIONS.with(|count| count.set(0));
    ARMED.with(|armed| armed.set(true));
    operation();
    ARMED.with(|armed| armed.set(false));
    ALLOCATIONS.with(|count| count.get())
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
