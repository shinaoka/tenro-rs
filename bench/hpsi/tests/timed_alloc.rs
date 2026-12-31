//! Steady-state allocation count of the timed H/S application with and without
//! a worker pool (step 0.12). This target owns the process allocator, so it
//! stays a separate test binary.
#![allow(unsafe_code)] // A counting global allocator must be declared `unsafe impl`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell as ThreadCell;

use tenro_bench_fft::{SerialComm, SkipMode, WaveBlockG};
use tenro_bench_hpsi::{
    FftVariant, Geometry, Potential, Projectors, SphereMode, TimedConfig, TimedHpsiPlan,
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

#[test]
fn timed_apply_hs_has_no_allocation_after_warmup() {
    let geometry = Geometry::new(
        [32, 32, 32],
        7.0,
        SphereMode::RealGamma,
        1,
        16,
        [0.0, 0.0, 0.0],
    )
    .unwrap();
    let potential = Potential::<f64>::synthetic(&geometry, 11);
    let projectors = Projectors::<f64>::synthetic(&geometry, 16, 4, 8, 14).unwrap();
    let stored = tenro_bench_fft::GSphere::from_g_vecs(
        geometry.box_dims(),
        geometry.sphere().radius(),
        geometry.stored_g_vecs().to_vec(),
    )
    .unwrap();
    for variant in [FftVariant::A, FftVariant::C] {
        for n_threads in [1usize, 2, 4] {
            let cfg = TimedConfig {
                variant,
                n_threads,
                batch_size: 1,
                skip_mode: SkipMode::FirstTwoAxes,
                backend: tenro_bench_fft::FftBackendKind::RustFft,
                nranks: 1,
                rank: 0,
            };
            let mut plan =
                TimedHpsiPlan::new(geometry.clone(), potential.clone(), projectors.clone(), cfg)
                    .unwrap();
            let layout = plan.layout().clone();
            let psi = WaveBlockG::synthetic_real_gamma(&stored, &layout, 17);
            let mut h = WaveBlockG::zeros(&layout);
            let mut s = WaveBlockG::zeros(&layout);
            for _ in 0..2 {
                plan.apply_hs(&SerialComm, &psi, &mut h, Some(&mut s))
                    .unwrap();
            }
            let with_s = measure(|| {
                plan.apply_hs(&SerialComm, &psi, &mut h, Some(&mut s))
                    .unwrap();
            });
            let h_only = measure(|| {
                plan.apply_hs(&SerialComm, &psi, &mut h, None).unwrap();
            });
            assert_eq!(
                with_s, 0,
                "apply_hs with S allocated for variant {variant:?} with {n_threads} threads"
            );
            assert_eq!(
                h_only, 0,
                "apply_hs H-only allocated for variant {variant:?} with {n_threads} threads"
            );
        }
    }
}
