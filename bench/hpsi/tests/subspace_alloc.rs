//! Steady-state allocation count of the subspace loop at changing sizes and
//! with a lost rank (step 0.12). This target owns the process allocator, so it
//! stays a separate test binary.
#![allow(unsafe_code)] // A counting global allocator must be declared `unsafe impl`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell as ThreadCell;

use num_complex::Complex64;
use tenro_bench_hpsi::{SubspaceConfig, SubspacePlan};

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

fn sample_matrix(n: usize, seed: u64) -> Vec<Complex64> {
    let mut data = vec![Complex64::new(0.0, 0.0); n * n];
    for col in 0..n {
        for row in 0..n {
            data[row + n * col] =
                tenro_bench_fft::synthetic_coeff([row as i32, col as i32, 0], 0, seed);
        }
    }
    data
}

fn hermitian(n: usize, seed: u64) -> Vec<Complex64> {
    let raw = sample_matrix(n, seed);
    let mut h = vec![Complex64::new(0.0, 0.0); n * n];
    for col in 0..n {
        for row in 0..n {
            h[row + n * col] = (raw[row + n * col] + raw[col + n * row].conj()) * 0.5;
        }
    }
    h
}

fn spd(n: usize, seed: u64) -> Vec<Complex64> {
    let a = sample_matrix(n, seed);
    let mut s = vec![Complex64::new(0.0, 0.0); n * n];
    for col in 0..n {
        for row in 0..n {
            let mut sum = Complex64::new(0.0, 0.0);
            for k in 0..n {
                sum += a[row + n * k] * a[col + n * k].conj();
            }
            s[row + n * col] =
                sum / (n as f64) + Complex64::new(if row == col { 2.0 } else { 0.0 }, 0.0);
        }
    }
    s
}

fn matmul(
    a: &[Complex64],
    b: &[Complex64],
    rows: usize,
    mid: usize,
    cols: usize,
) -> Vec<Complex64> {
    let mut out = vec![Complex64::new(0.0, 0.0); rows * cols];
    for col in 0..cols {
        for row in 0..rows {
            let mut sum = Complex64::new(0.0, 0.0);
            for k in 0..mid {
                sum += a[row + rows * k] * b[k + mid * col];
            }
            out[row + rows * col] = sum;
        }
    }
    out
}

struct Case {
    x: Vec<Complex64>,
    hx: Vec<Complex64>,
    sx: Vec<Complex64>,
    out: Vec<Complex64>,
    m: usize,
    expected_kept: usize,
}

#[test]
fn subspace_loop_has_no_allocation_after_warmup() {
    let n_g = 12;
    let max_cols = 6;
    let h = hermitian(n_g, 11);
    let s = spd(n_g, 22);
    let x_full = sample_matrix(n_g, 33);
    let mut cases = Vec::new();
    for m in [3usize, 6, 4, 5, 2] {
        let mut x = vec![Complex64::new(0.0, 0.0); n_g * m];
        for col in 0..m {
            for row in 0..n_g {
                x[row + n_g * col] = x_full[row + n_g * col];
            }
        }
        let hx = matmul(&h, &x, n_g, n_g, m);
        let sx = matmul(&s, &x, n_g, n_g, m);
        cases.push(Case {
            x,
            hx,
            sx,
            out: vec![Complex64::new(0.0, 0.0); n_g * m],
            m,
            expected_kept: m,
        });
    }
    // Lost rank: last column is a linear combination of the first two.
    let m = 4usize;
    let mut x_lost = vec![Complex64::new(0.0, 0.0); n_g * m];
    for row in 0..n_g {
        x_lost[row] = x_full[row];
        x_lost[row + n_g] = x_full[row + n_g];
        x_lost[row + 2 * n_g] = x_full[row + 2 * n_g];
        x_lost[row + 3 * n_g] = x_full[row] + x_full[row + n_g];
    }
    let hx_lost = matmul(&h, &x_lost, n_g, n_g, m);
    let sx_lost = matmul(&s, &x_lost, n_g, n_g, m);
    cases.push(Case {
        x: x_lost,
        hx: hx_lost,
        sx: sx_lost,
        out: vec![Complex64::new(0.0, 0.0); n_g * m],
        m,
        expected_kept: 3,
    });

    let mut plan = SubspacePlan::new(n_g, max_cols, SubspaceConfig::default()).unwrap();
    // Warm up only at the maximum size; SubspacePlan::new warms the other sizes.
    let max_case = cases.iter_mut().find(|case| case.m == max_cols).unwrap();
    plan.step(
        &max_case.x,
        &max_case.hx,
        &max_case.sx,
        &mut max_case.out,
        max_case.m,
    )
    .unwrap();
    let mut counts = Vec::new();
    for _ in 0..4 {
        for case in &mut cases {
            let count = measure(|| {
                let step = plan
                    .step(&case.x, &case.hx, &case.sx, &mut case.out, case.m)
                    .unwrap();
                assert_eq!(step.n_kept, case.expected_kept);
            });
            counts.push(count);
        }
    }
    println!("steady-state allocations over changing sizes and lost rank: {counts:?}");
    let worst = counts.iter().copied().max().unwrap_or(0);
    assert_eq!(
        worst, 0,
        "subspace loop allocated after warm-up: {counts:?}"
    );
}
