//! Steady-state allocation count of variant (c) with and without a worker
//! pool. This target owns the process allocator, so it stays a separate test
//! binary.
#![allow(unsafe_code)] // A counting global allocator must be declared `unsafe impl`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell as ThreadCell;

use tenro_bench_fft::{
    FftBackendKind, GDistributedLayout, GSphere, SerialComm, ThreadingMode, VariantCConfig,
    VariantCPlan, WaveBlockG, WavefunctionMode, synthetic_potential,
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
fn variant_c_apply_has_no_allocation_after_warmup() {
    let box_dims = [8, 8, 8];
    let full = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let half = full.real_gamma_half().unwrap();
    let v_real = synthetic_potential(box_dims, 713);

    for (sphere, mode, n_bands) in [
        (&full, WavefunctionMode::Full, 4usize),
        (&half, WavefunctionMode::RealGamma, 8usize),
    ] {
        let layout = GDistributedLayout::new(sphere, n_bands, 1, 0).unwrap();
        let psi = match mode {
            WavefunctionMode::Full => WaveBlockG::synthetic(sphere, &layout, 713),
            WavefunctionMode::RealGamma => WaveBlockG::synthetic_real_gamma(sphere, &layout, 713),
        };
        let mut out = WaveBlockG::zeros(&layout);
        for threading in [ThreadingMode::OverBands, ThreadingMode::InsideFft] {
            for n_threads in [1usize, 4] {
                let cfg = VariantCConfig {
                    threading,
                    n_threads,
                    batch_size: 1,
                    backend: FftBackendKind::RustFft,
                    mode,
                };
                let mut plan =
                    VariantCPlan::new(sphere.clone(), layout.clone(), &v_real, cfg).unwrap();
                assert_eq!(plan.effective_threading(), threading);
                for _ in 0..2 {
                    plan.apply_timed(&SerialComm, &psi, &mut out).unwrap();
                }
                let allocations = measure(|| {
                    plan.apply_timed(&SerialComm, &psi, &mut out).unwrap();
                });
                assert_eq!(
                    allocations, 0,
                    "variant c apply allocated after warm-up for mode={mode:?} threading={threading:?} with {n_threads} threads"
                );
            }
        }
    }
}
