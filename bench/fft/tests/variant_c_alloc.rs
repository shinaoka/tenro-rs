//! Steady-state allocation count of variant (c) with and without a worker
//! pool. This target owns the process allocator, so it stays a separate test
//! binary.
#![allow(unsafe_code)] // A counting global allocator must be declared `unsafe impl`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell as ThreadCell;

use tenferro_cpu::CpuEngine;
use tenro_bench_fft::{
    FftBackendKind, GDistributedLayout, GSphere, SerialComm, ThreadingMode, VariantCConfig,
    VariantCPlan, WaveBlockG, WavefunctionMode, synthetic_potential,
};

struct CountingAllocator;

// Per-thread counters: another thread in the process (the test harness
// watchdog, a pool worker, or a concurrently running test) may allocate while
// a measurement is armed. A measurement arms the calling thread and every
// thread of the measured plan's engine team; unrelated threads stay unarmed.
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

fn arm_opt(engine: Option<&mut CpuEngine>) {
    match engine {
        Some(engine) => arm_team(engine),
        None => arm_here(),
    }
}

fn disarm_opt(engine: Option<&mut CpuEngine>) -> usize {
    match engine {
        Some(engine) => disarm_team(engine),
        None => disarm_here(),
    }
}

fn measure_plan<P>(
    plan: &mut P,
    arm: impl FnOnce(&mut P),
    operation: impl FnOnce(&mut P),
    collect: impl FnOnce(&mut P) -> usize,
) -> usize {
    arm(plan);
    operation(plan);
    collect(plan)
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
                let allocations = measure_plan(
                    &mut plan,
                    |plan| arm_opt(plan.shared_engine_mut()),
                    |plan| {
                        plan.apply_timed(&SerialComm, &psi, &mut out).unwrap();
                    },
                    |plan| disarm_opt(plan.shared_engine_mut()),
                );
                assert_eq!(
                    allocations, 0,
                    "variant c apply allocated after warm-up for mode={mode:?} threading={threading:?} with {n_threads} threads"
                );
            }
        }
    }
}
