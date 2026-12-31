//! Real MPI integration test for variant (b), run under `mpirun -np N` in CI.
#![allow(unsafe_code)] // A counting global allocator must be declared `unsafe impl`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell as ThreadCell;
use std::collections::BTreeMap;

use mpi::Count;
use mpi::collective::{CommunicatorCollectives, SystemOperation};
use mpi::datatype::{Partition, PartitionMut};
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenro_bench_fft::{
    Comm, FftBackendKind, FftBenchError, GDistributedLayout, GSphere, MpiComm, SkipMode,
    ThreadingMode, VariantBConfig, VariantBPlan, WaveBlockG, WavefunctionMode,
    reference::apply_v_loc_dense, synthetic_coeff, synthetic_potential,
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

const MAX_STACK_RANKS: usize = 64;

/// MPI communicator wrapper whose `all_to_all_v` converts counts on the stack,
/// so allocation counting observes only the plan's own apply path.
struct NoAllocMpiComm<'a, C: mpi::traits::Communicator> {
    world: &'a C,
    rank: usize,
    size: usize,
}

impl<'a, C: mpi::traits::Communicator> NoAllocMpiComm<'a, C> {
    fn new(world: &'a C) -> Result<Self, FftBenchError> {
        let size = usize::try_from(world.size())
            .map_err(|_| FftBenchError::Mpi("negative MPI size".into()))?;
        let rank = usize::try_from(world.rank())
            .map_err(|_| FftBenchError::Mpi("negative MPI rank".into()))?;
        Ok(Self { world, rank, size })
    }
}

impl<C: mpi::traits::Communicator> Comm for NoAllocMpiComm<'_, C> {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.size
    }

    fn barrier(&self) -> Result<(), FftBenchError> {
        self.world.barrier();
        Ok(())
    }

    fn all_to_all_v(
        &self,
        send: &[Complex64],
        send_counts: &[usize],
        send_displs: &[usize],
        recv: &mut [Complex64],
        recv_counts: &[usize],
        recv_displs: &[usize],
    ) -> Result<(), FftBenchError> {
        if self.size > MAX_STACK_RANKS {
            return Err(FftBenchError::Mpi(format!(
                "NoAllocMpiComm supports at most {MAX_STACK_RANKS} ranks"
            )));
        }
        let mut sc: [Count; MAX_STACK_RANKS] = [0; MAX_STACK_RANKS];
        let mut sd: [Count; MAX_STACK_RANKS] = [0; MAX_STACK_RANKS];
        let mut rc: [Count; MAX_STACK_RANKS] = [0; MAX_STACK_RANKS];
        let mut rd: [Count; MAX_STACK_RANKS] = [0; MAX_STACK_RANKS];
        let convert =
            |src: &[usize], dst: &mut [Count], label: &str| -> Result<(), FftBenchError> {
                for (out, &value) in dst.iter_mut().zip(src.iter()) {
                    *out = Count::try_from(value).map_err(|_| {
                        FftBenchError::Mpi(format!("{label} value {value} exceeds MPI Count"))
                    })?;
                }
                Ok(())
            };
        convert(send_counts, &mut sc, "send_count")?;
        convert(send_displs, &mut sd, "send_displ")?;
        convert(recv_counts, &mut rc, "recv_count")?;
        convert(recv_displs, &mut rd, "recv_displ")?;
        let send_part = Partition::new(send, &sc[..self.size], &sd[..self.size]);
        let mut recv_part = PartitionMut::new(recv, &rc[..self.size], &rd[..self.size]);
        self.world
            .all_to_all_varcount_into(&send_part, &mut recv_part);
        Ok(())
    }

    fn all_reduce_max_f64(&self, value: f64) -> Result<f64, FftBenchError> {
        let mut out = 0.0_f64;
        self.world
            .all_reduce_into(&value, &mut out, SystemOperation::max());
        Ok(out)
    }
}

fn build_global_psi(sphere: &GSphere, n_bands: usize, seed: u64) -> Vec<Complex64> {
    let n_g = sphere.n_g();
    let mut psi = vec![Complex64::new(0.0, 0.0); n_g * n_bands];
    for band in 0..n_bands {
        for (g_idx, &g) in sphere.g_vecs().iter().enumerate() {
            psi[band * n_g + g_idx] = synthetic_coeff(g, band, seed);
        }
    }
    psi
}

fn total_audit<C: mpi::traits::Communicator>(world: &C, audit: [[usize; 3]; 2]) -> [[usize; 3]; 2] {
    let mut out = [[0usize; 3]; 2];
    for (dir_out, dir_audit) in out.iter_mut().zip(audit.iter()) {
        let local = dir_audit.map(|v| v as u64);
        let mut sum = [0u64; 3];
        world.all_reduce_into(&local, &mut sum, SystemOperation::sum());
        for (slot, value) in dir_out.iter_mut().zip(sum.iter()) {
            *slot = *value as usize;
        }
    }
    out
}

fn check_local_output(
    layout: &GDistributedLayout,
    out: &WaveBlockG,
    ref_global: &[Complex64],
    sphere_n_g: usize,
    context: &str,
) {
    for band in 0..layout.n_bands() {
        for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
            let got = out.band_slice(band)[lg];
            let want = ref_global[band * sphere_n_g + g_idx];
            assert!(
                (got - want).norm() < 1e-12,
                "{context} rank={} band={band}: got {got:?} want {want:?}",
                layout.rank()
            );
        }
    }
}

#[test]
fn mpi_variant_b_matches_dense_reference_full_and_gamma() {
    let (universe, _provided) = mpi::initialize_with_threading(mpi::Threading::Funneled)
        .expect("MPI initialization failed");
    let world = universe.world();
    let comm = MpiComm::new(&world).expect("wrap MPI communicator");
    let nranks = comm.size();
    let rank = comm.rank();

    let box_dims = [8, 8, 8];
    let full = GSphere::new(box_dims, GSphere::standard_radius(box_dims)).unwrap();
    let v_real = synthetic_potential(box_dims, 503);
    let per_axis_full = full.line_counts(SkipMode::None).active_per_axis;

    // Full sphere cases.
    for n_bands in [1usize, 3, 5] {
        let psi_global = build_global_psi(&full, n_bands, 503);
        let ref_global = apply_v_loc_dense(&full, &v_real, &psi_global, n_bands).unwrap();
        let layout = GDistributedLayout::new(&full, n_bands, nranks, rank).unwrap();
        let psi = WaveBlockG::synthetic(&full, &layout, 503);
        let mut out = WaveBlockG::zeros(&layout);
        for batch_size in [1usize, 2, usize::MAX] {
            for n_threads in [1usize, 2] {
                let mut outputs = Vec::new();
                for threading in [ThreadingMode::OverBands, ThreadingMode::InsideFft] {
                    let cfg = VariantBConfig {
                        threading,
                        n_threads,
                        batch_size,
                        backend: FftBackendKind::RustFft,
                        mode: WavefunctionMode::Full,
                    };
                    let mut plan =
                        VariantBPlan::new(&world, full.clone(), layout.clone(), &v_real, cfg)
                            .unwrap();
                    assert_eq!(plan.effective_threading(), threading);
                    let (_, audit) = plan
                        .apply_timed_with_line_audit(&comm, &psi, &mut out)
                        .unwrap();
                    let expected = [
                        per_axis_full[0] * n_bands,
                        per_axis_full[1] * n_bands,
                        per_axis_full[2] * n_bands,
                    ];
                    let sum = total_audit(&world, audit);
                    assert_eq!(
                        sum[0], expected,
                        "variant b full n_bands={n_bands} batch={batch_size} threading={threading:?}: fwd audit sum"
                    );
                    assert_eq!(
                        sum[1], expected,
                        "variant b full n_bands={n_bands} batch={batch_size} threading={threading:?}: bwd audit sum"
                    );
                    check_local_output(
                        &layout,
                        &out,
                        &ref_global,
                        full.n_g(),
                        &format!(
                            "variant b full n_bands={n_bands} batch={batch_size} threads={n_threads} threading={threading:?}"
                        ),
                    );
                    outputs.push(out.as_slice().to_vec());
                }
                let max_diff = outputs[0]
                    .iter()
                    .zip(outputs[1].iter())
                    .map(|(a, b)| (*a - *b).norm())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_diff < 1e-12,
                    "variant b full over-bands vs inside-fft mismatch n_bands={n_bands} batch={batch_size} threads={n_threads}: {max_diff:.3e}"
                );
            }
        }
    }

    // Real-Γ half-sphere cases with packed band pairs and an odd last band.
    let half = full.real_gamma_half().unwrap();
    let mut full_index = BTreeMap::new();
    for (idx, &g) in full.g_vecs().iter().enumerate() {
        full_index.insert(g, idx);
    }
    for n_bands in [1usize, 2, 3, 5] {
        let lanes = n_bands.div_ceil(2);
        let layout = GDistributedLayout::new(&half, n_bands, nranks, rank).unwrap();
        let psi = WaveBlockG::synthetic_real_gamma(&half, &layout, 503);
        let mut out = WaveBlockG::zeros(&layout);

        let n_g_full = full.n_g();
        let mut psi_full = vec![Complex64::new(0.0, 0.0); n_g_full * n_bands];
        for band in 0..n_bands {
            for &g in half.g_vecs() {
                let mut c = synthetic_coeff(g, band, 503);
                if g == [0, 0, 0] {
                    c.im = 0.0;
                }
                let ip = full_index[&g];
                psi_full[band * n_g_full + ip] = c;
                if g != [0, 0, 0] {
                    let im = full_index[&[-g[0], -g[1], -g[2]]];
                    psi_full[band * n_g_full + im] = c.conj();
                }
            }
        }
        let ref_global = apply_v_loc_dense(&full, &v_real, &psi_full, n_bands).unwrap();

        for batch_size in [1usize, 2, usize::MAX] {
            let mut outputs = Vec::new();
            for threading in [ThreadingMode::OverBands, ThreadingMode::InsideFft] {
                let cfg = VariantBConfig {
                    threading,
                    n_threads: 2,
                    batch_size,
                    backend: FftBackendKind::RustFft,
                    mode: WavefunctionMode::RealGamma,
                };
                let mut plan =
                    VariantBPlan::new(&world, half.clone(), layout.clone(), &v_real, cfg).unwrap();
                assert_eq!(plan.effective_threading(), threading);
                let (_, audit) = plan
                    .apply_timed_with_line_audit(&comm, &psi, &mut out)
                    .unwrap();
                let expected = [
                    per_axis_full[0] * lanes,
                    per_axis_full[1] * lanes,
                    per_axis_full[2] * lanes,
                ];
                let sum = total_audit(&world, audit);
                assert_eq!(
                    sum[0], expected,
                    "variant b gamma n_bands={n_bands} batch={batch_size} threading={threading:?}: fwd audit sum"
                );
                assert_eq!(
                    sum[1], expected,
                    "variant b gamma n_bands={n_bands} batch={batch_size} threading={threading:?}: bwd audit sum"
                );

                for band in 0..n_bands {
                    for (lg, &g_idx) in layout.local_g_indices().iter().enumerate() {
                        let g = half.g_vecs()[g_idx];
                        let got = out.band_slice(band)[lg];
                        let want = ref_global[band * n_g_full + full_index[&g]];
                        assert!(
                            (got - want).norm() < 1e-12,
                            "variant b gamma n_bands={n_bands} batch={batch_size} threading={threading:?} band={band} g={g:?}: got {got:?} want {want:?}"
                        );
                    }
                }
                outputs.push(out.as_slice().to_vec());
            }
            let max_diff = outputs[0]
                .iter()
                .zip(outputs[1].iter())
                .map(|(a, b)| (*a - *b).norm())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1e-12,
                "variant b gamma over-bands vs inside-fft mismatch n_bands={n_bands} batch={batch_size}: {max_diff:.3e}"
            );
        }
    }

    // Auto resolves from lanes >= threads across all ranks, in both modes.
    for (mode, sphere, cases) in [
        (
            WavefunctionMode::Full,
            &full,
            &[
                (3usize, 3usize, 2usize, ThreadingMode::OverBands),
                (2usize, 2usize, 2usize, ThreadingMode::OverBands),
                (1usize, 1usize, 2usize, ThreadingMode::InsideFft),
            ][..],
        ),
        (
            WavefunctionMode::RealGamma,
            &half,
            &[
                (4usize, 2usize, 2usize, ThreadingMode::OverBands),
                (3usize, 2usize, 2usize, ThreadingMode::OverBands),
                (3usize, 2usize, 3usize, ThreadingMode::InsideFft),
            ][..],
        ),
    ] {
        for &(n_bands, lanes, n_threads, expected) in cases {
            let layout = GDistributedLayout::new(sphere, n_bands, nranks, rank).unwrap();
            let cfg = VariantBConfig {
                threading: ThreadingMode::Auto,
                n_threads,
                batch_size: usize::MAX,
                backend: FftBackendKind::RustFft,
                mode,
            };
            let plan = VariantBPlan::new(&world, sphere.clone(), layout, &v_real, cfg).unwrap();
            assert_eq!(
                plan.effective_threading(),
                expected,
                "auto mode={mode:?} n_bands={n_bands} lanes={lanes} threads={n_threads}"
            );
        }
    }

    // Over-bands must reserve and expose its worker team and allocate nothing
    // after warm-up at 1 and 4 threads.
    let layout = GDistributedLayout::new(&full, 4, nranks, rank).unwrap();
    let psi = WaveBlockG::synthetic(&full, &layout, 701);
    let mut out = WaveBlockG::zeros(&layout);
    let no_alloc_comm = NoAllocMpiComm::new(&world).unwrap();
    for n_threads in [1usize, 4] {
        let cfg = VariantBConfig {
            threading: ThreadingMode::OverBands,
            n_threads,
            batch_size: 1,
            backend: FftBackendKind::RustFft,
            mode: WavefunctionMode::Full,
        };
        let mut plan =
            VariantBPlan::new(&world, full.clone(), layout.clone(), &v_real, cfg).unwrap();
        assert_eq!(plan.effective_threading(), ThreadingMode::OverBands);
        if n_threads > 1 {
            assert_eq!(
                plan.shared_engine_mut().map(|engine| engine.num_threads()),
                Some(n_threads),
                "variant b over-bands shared engine width at {n_threads} threads"
            );
        }
        for _ in 0..2 {
            plan.apply_timed_with_line_audit(&no_alloc_comm, &psi, &mut out)
                .unwrap();
        }
        let allocations = measure_plan(
            &mut plan,
            |plan| arm_opt(plan.shared_engine_mut()),
            |plan| {
                plan.apply_timed_with_line_audit(&no_alloc_comm, &psi, &mut out)
                    .unwrap();
            },
            |plan| disarm_opt(plan.shared_engine_mut()),
        );
        assert_eq!(
            allocations, 0,
            "variant b over-bands apply allocated after warm-up at {n_threads} threads"
        );
    }
    // Parallel pack/unpack and local transpose unpack must match the serial
    // over-bands path bit for bit.
    for (sphere, mode) in [
        (&full, WavefunctionMode::Full),
        (&half, WavefunctionMode::RealGamma),
    ] {
        for n_bands in [4usize, 5] {
            let layout = GDistributedLayout::new(sphere, n_bands, nranks, rank).unwrap();
            let psi = match mode {
                WavefunctionMode::Full => WaveBlockG::synthetic(sphere, &layout, 509),
                WavefunctionMode::RealGamma => {
                    WaveBlockG::synthetic_real_gamma(sphere, &layout, 509)
                }
            };
            let mut serial_out = WaveBlockG::zeros(&layout);
            let mut parallel_out = WaveBlockG::zeros(&layout);
            let make_cfg = |n_threads| VariantBConfig {
                threading: ThreadingMode::OverBands,
                n_threads,
                batch_size: 1,
                backend: FftBackendKind::RustFft,
                mode,
            };
            let mut serial_plan =
                VariantBPlan::new(&world, sphere.clone(), layout.clone(), &v_real, make_cfg(1))
                    .unwrap();
            let mut parallel_plan =
                VariantBPlan::new(&world, sphere.clone(), layout.clone(), &v_real, make_cfg(4))
                    .unwrap();
            serial_plan
                .apply_timed(&comm, &psi, &mut serial_out)
                .unwrap();
            parallel_plan
                .apply_timed(&comm, &psi, &mut parallel_out)
                .unwrap();
            assert_eq!(serial_out.as_slice().len(), parallel_out.as_slice().len());
            for (index, (serial, parallel)) in serial_out
                .as_slice()
                .iter()
                .zip(parallel_out.as_slice())
                .enumerate()
            {
                assert_eq!(
                    serial.re.to_bits(),
                    parallel.re.to_bits(),
                    "mode={mode:?} n_bands={n_bands} index={index}: real part differs between serial and parallel over-bands"
                );
                assert_eq!(
                    serial.im.to_bits(),
                    parallel.im.to_bits(),
                    "mode={mode:?} n_bands={n_bands} index={index}: imag part differs between serial and parallel over-bands"
                );
            }
        }
    }
}
