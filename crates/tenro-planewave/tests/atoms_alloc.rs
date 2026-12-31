//! Steady-state allocation count of the atoms hot paths.
//! This target owns the process allocator, so it stays a separate test binary.
#![allow(unsafe_code)] // A counting global allocator must be declared `unsafe impl`.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell as ThreadCell;
use std::sync::Arc;

use tenferro_tensor::Complex64;
use tenro_atomdata::synthetic;
use tenro_crystal::{Atom, Cell};
use tenro_planewave::atoms::{ProjectorChunkSource, ProjectorTable, StructureFactors, VlocSum};
use tenro_planewave::{GField, GMap, GSphere, KsId, ProcessGrid, Sphere};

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

fn cell() -> Cell {
    Cell::new(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        vec![
            Atom::new([0.0, 0.0, 0.0], 0).unwrap(),
            Atom::new([0.25, 0.25, 0.25], 0).unwrap(),
        ],
    )
    .unwrap()
}

fn chunk_sum(
    source: &mut dyn ProjectorChunkSource,
) -> Result<f64, tenro_planewave::PlanewaveError> {
    let mut sum = 0.0;
    while let Some(chunk) = source.next_chunk()? {
        for slot in 0..chunk.n_slots() {
            let valid = chunk.valid_rows(slot)?;
            let slice = chunk.slot_slice(slot)?;
            let g_max = chunk.g_max();
            for row in 0..valid {
                for projector in 0..chunk.n_projectors() {
                    let value = slice[row + g_max * projector];
                    sum += value.re + value.im;
                }
            }
        }
    }
    Ok(sum)
}

#[test]
fn atoms_hot_paths_do_not_allocate_after_warmup() {
    let species = synthetic::norm_conserving().unwrap();
    let cell = cell();
    let grid = ProcessGrid::serial();
    let slots = [KsId { k: 0, spin: 0 }, KsId { k: 1, spin: 0 }];
    let sphere0 = Arc::new(Sphere::new([0.0, 0.0, 0.0], 1.0, GSphere::Full, &cell).unwrap());
    let sphere1 = Arc::new(Sphere::new([0.1, -0.2, 0.3], 1.0, GSphere::Full, &cell).unwrap());
    let entries = vec![
        (slots[0], Arc::clone(&sphere0)),
        (slots[1], Arc::clone(&sphere1)),
    ];
    let g_map = Arc::new(GMap::partition(&entries, &grid).unwrap());
    let table = ProjectorTable::new(
        &cell,
        std::slice::from_ref(&species),
        Arc::clone(&grid),
        g_map,
        &entries,
        1,
        2.0,
    )
    .unwrap();

    let expected = {
        let mut source = table.chunks();
        chunk_sum(&mut source).unwrap()
    };
    for _ in 0..2 {
        let mut source = table.chunks();
        let _ = chunk_sum(&mut source).unwrap();
    }
    assert_eq!(
        measure(|| {
            let mut source = table.chunks();
            let value = chunk_sum(&mut source).unwrap();
            assert_eq!(value, expected);
        }),
        0,
        "projector chunk iteration allocated after warm-up"
    );

    let dense_sphere = Arc::new(Sphere::density(1.0, &cell).unwrap());
    let vloc = VlocSum::new(&cell, std::slice::from_ref(&species), 2.0).unwrap();
    let mut field = GField::zeros(Arc::clone(&dense_sphere), 1).unwrap();
    for _ in 0..2 {
        vloc.evaluate_into(&dense_sphere, &mut field).unwrap();
    }
    let expected_field = field.data_slice().to_vec();
    assert_eq!(
        measure(|| {
            vloc.evaluate_into(&dense_sphere, &mut field).unwrap();
            assert_eq!(field.data_slice(), expected_field.as_slice());
        }),
        0,
        "V_loc sum allocated after warm-up"
    );

    let factors = StructureFactors::from_cell(&cell);
    let mut phases = vec![Complex64::new(0.0, 0.0); cell.atoms().len()];
    for _ in 0..2 {
        factors.phases_into([0.1, 0.2, 0.3], &mut phases).unwrap();
    }
    assert_eq!(
        measure(|| {
            factors.phases_into([0.1, 0.2, 0.3], &mut phases).unwrap();
        }),
        0,
        "structure-factor phases allocated after warm-up"
    );
}
