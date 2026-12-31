//! Steady-state allocation count of the dense-grid potential kernels.
//! This target owns the process allocator, so it stays a separate test binary.
#![allow(unsafe_code)] // A counting global allocator must be declared `unsafe impl`.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell as ThreadCell;
use std::sync::Arc;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::Complex64;
use tenro_atomdata::synthetic;
use tenro_crystal::Cell;
use tenro_planewave::{
    DenseFft, DenseLayout, FftBox, GField, Potential, PotentialFields, ProcessGrid, RealField,
    Sphere, XcFunctional, g_to_real, vloc_sum,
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

fn mode_density(sphere: &Arc<Sphere>, box_: FftBox) -> RealField {
    let mut g = GField::zeros(Arc::clone(sphere), 1).unwrap();
    {
        let index = |miller: [i32; 3]| sphere.g_vecs().iter().position(|&g| g == miller).unwrap();
        let data = g.data_mut();
        data[index([0, 0, 0])] = Complex64::new(0.5, 0.0);
        let c = Complex64::new(0.03, 0.01);
        data[index([1, 0, 0])] = c;
        data[index([-1, 0, 0])] = Complex64::new(c.re, -c.im);
    }
    let mut field = RealField::zeros(box_, 1).unwrap();
    let mut fft = DenseFft::new(DenseLayout::serial(), Arc::clone(sphere), box_).unwrap();
    let mut engine = CpuEngine::serial();
    g_to_real(&mut fft, &mut engine, &g, &mut field).unwrap();
    field
}

#[test]
fn potential_kernels_do_not_allocate_after_warmup() {
    let cell = Cell::new(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        Vec::new(),
    )
    .unwrap();
    let species = synthetic::norm_conserving().unwrap();
    let sphere = Arc::new(Sphere::density(1.5, &cell).unwrap());
    let box_ = FftBox::new([8, 8, 8]).unwrap();
    let density = mode_density(&sphere, box_);
    let vloc = vloc_sum(&cell, &[species], &sphere).unwrap();
    let mut potential = Potential::new(
        &cell,
        Arc::clone(&sphere),
        box_,
        box_,
        DenseLayout::serial(),
        ProcessGrid::serial(),
        XcFunctional::LdaPw,
    )
    .unwrap();
    let mut fields = PotentialFields::new(box_, box_).unwrap();
    let mut engine = CpuEngine::serial();
    for _ in 0..2 {
        potential
            .compute_into(&mut engine, &density, &vloc, &mut fields)
            .unwrap();
    }
    let mut v_local = RealField::zeros(box_, 1).unwrap();
    let mut v_hartree = RealField::zeros(box_, 1).unwrap();
    let mut v_xc = RealField::zeros(box_, 1).unwrap();
    let mut v_eff = RealField::zeros(box_, 1).unwrap();
    let mut v_eff_coarse = RealField::zeros(box_, 1).unwrap();
    let mut eps = RealField::zeros(box_, 1).unwrap();
    assert_eq!(
        measure(|| {
            potential
                .hartree_into(&mut engine, &density, &mut v_hartree)
                .unwrap();
        }),
        0,
        "hartree_into allocated after warm-up"
    );
    assert_eq!(
        measure(|| potential
            .local_into(&mut engine, &vloc, &mut v_local)
            .unwrap()),
        0,
        "local_into allocated after warm-up"
    );
    assert_eq!(
        measure(|| potential
            .assemble_into(
                &mut engine,
                &v_local,
                &v_hartree,
                &v_xc,
                &mut v_eff,
                &mut v_eff_coarse,
            )
            .unwrap()),
        0,
        "assemble_into allocated after warm-up"
    );
    let xc_alloc = measure(|| {
        potential.xc_into(&density, &mut v_xc, &mut eps).unwrap();
    });
    let compute_alloc = measure(|| {
        potential
            .compute_into(&mut engine, &density, &vloc, &mut fields)
            .unwrap();
    });
    // xcx 0.3.1 returns owned result vectors (two per Functional::eval, so
    // four for exchange + correlation); its public API has no output-buffer
    // variant. Every tenro kernel above allocated zero.
    assert_eq!(xc_alloc, 4, "xcx eval allocations changed");
    assert_eq!(compute_alloc, 4, "compute_into allocations changed");
}
