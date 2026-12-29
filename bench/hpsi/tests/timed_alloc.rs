//! Steady-state allocation count of the timed H/S application with and without
//! a worker pool (step 0.12). This target owns the process allocator, so it
//! stays a separate test binary.
#![allow(unsafe_code)] // A counting global allocator must be declared `unsafe impl`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use tenro_bench_fft::{SerialComm, SkipMode, WaveBlockG};
use tenro_bench_hpsi::{
    FftVariant, Geometry, Potential, Projectors, SphereMode, TimedConfig, TimedHpsiPlan,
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
