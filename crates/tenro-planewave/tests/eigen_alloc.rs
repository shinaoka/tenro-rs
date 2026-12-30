//! Steady-state allocation count of the Davidson loop on one rank with dense
//! test operators. This target owns the process allocator, so it stays a
//! separate test binary.
#![allow(unsafe_code)] // A counting global allocator must be declared `unsafe impl`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use tenferro_cpu::CpuEngine;
use tenferro_tensor::Complex64;
use tenro_planewave::eigen::{
    DavidsonOptions, DavidsonSolver, DenseMetric, DenseOperator, GSphere, KsId, WaveBlock,
};

struct CountingAllocator;

static ARMED: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards every method to the system allocator unchanged; the counter
// only observes calls while armed.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && ARMED.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() && ARMED.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn measure(operation: impl FnOnce()) -> usize {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    ARMED.store(true, Ordering::Relaxed);
    operation();
    ARMED.store(false, Ordering::Relaxed);
    ALLOCATIONS.load(Ordering::Relaxed)
}

fn diagonal_complex(n: usize, values: &[f64]) -> Vec<Complex64> {
    let mut data = vec![Complex64::new(0.0, 0.0); n * n];
    for (i, &value) in values.iter().enumerate() {
        data[i + n * i] = Complex64::new(value, 0.0);
    }
    data
}

fn run_case(has_overlap: bool, max_subspace: Option<usize>, n: usize) -> usize {
    let h_values: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let h = diagonal_complex(n, &h_values);
    let s = if has_overlap {
        Some(diagonal_complex(
            n,
            &h_values.iter().map(|v| v + 1.0).collect::<Vec<_>>(),
        ))
    } else {
        None
    };
    let slots = vec![KsId { k: 0, spin: 0 }];
    let mut start = WaveBlock::<f64>::new(slots.clone(), vec![n], 1, 2, GSphere::Full);
    start.n_band[0] = 2;
    for band in 0..2 {
        let col = start.column_mut(0, band);
        for (g, value) in col.iter_mut().enumerate() {
            let re = ((g + 1 + 3 * band) as f64 * 0.37).sin();
            let im = ((g + 2 + 5 * band) as f64 * 0.53).cos();
            *value = Complex64::new(re, im);
        }
    }
    let mut options = DavidsonOptions::new(2);
    options.tol_wanted = 1e-10;
    options.max_iter = 50;
    options.max_subspace = max_subspace;
    options.has_overlap = has_overlap;
    let engine = Rc::new(RefCell::new(CpuEngine::serial()));
    let metric = DenseMetric::<f64>::new(Rc::clone(&engine));
    let mut op = DenseOperator::new(slots, vec![n], 1, vec![h], s.map(|m| vec![m])).unwrap();
    let mut solver = DavidsonSolver::new(options, engine, &start).unwrap();
    // Warm up the solver, metric and tenferro plan caches.
    solver.solve(&metric, &mut op, &start).unwrap();
    assert!(solver.result().all_converged);
    measure(|| {
        solver.solve(&metric, &mut op, &start).unwrap();
    })
}

#[test]
fn davidson_has_no_allocation_after_warmup() {
    let without_overlap = run_case(false, None, 4);
    let with_overlap = run_case(true, None, 4);
    let with_restart = run_case(false, Some(4), 6);
    let with_both = run_case(true, Some(4), 6);
    println!(
        "steady-state allocations: S=1 {without_overlap}, S!=1 {with_overlap}, restart {with_restart}, both {with_both}"
    );
    assert_eq!(without_overlap, 0, "S=1 solver allocated after warm-up");
    assert_eq!(with_overlap, 0, "S!=1 solver allocated after warm-up");
    assert_eq!(with_restart, 0, "restart solver allocated after warm-up");
    assert_eq!(with_both, 0, "S!=1 restart solver allocated after warm-up");
}
