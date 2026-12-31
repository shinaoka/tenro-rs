//! One-core benchmark separating empty-column skipping from FFT backend
//! (RustFFT vs FFTW) for the H-application 3D FFTs on the 27^3 stage-2 gate
//! box (`stage2-gate-nc-lda`, 537 plane waves) and the 132^3 size-M box
//! (128-atom diamond Si supercell, 103,379 plane waves; issue #97).
//!
//! Runs on one thread (`CpuEngine::serial()`, no thread pool inside the
//! transform). Measures median ms per single 3D forward (`G -> r`, unscaled
//! `ifft`) and backward (`r -> G`, `1/N`-scaled `fft`) transform, checks the
//! skipped-column and FFTW outputs against the full-box RustFFT reference, and
//! prints exact active column/line counts and fractions.
//!
//! Usage:
//! ```sh
//! taskset -c 0 cargo run --release -p tenro-planewave --example bench_fft_h -- \
//!     --warmup 3 --iters 20
//! taskset -c 0 cargo run --release -p tenro-planewave --features fftw \
//!     --example bench_fft_h -- --warmup 3 --iters 20
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftOptions, FftnOptions};
use tenferro_tensor::{Complex64, TensorViewMut, TensorWrite, TypedTensorViewMut};
use tenro_crystal::{Atom, Cell};
use tenro_planewave::{FftBox, GSphere, Sphere, SphereBoxMap};

const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;
const SI_LATTICE_ANGSTROM: f64 = 5.43;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaseSelection {
    All,
    Box27,
    Box132,
}

#[cfg(feature = "fftw")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FftwPlanningSelection {
    Estimate,
    Measure,
    Both,
}

#[derive(Clone, Debug)]
struct CaseSpec {
    name: &'static str,
    dims: [usize; 3],
    expected_n_g: usize,
    sphere: Arc<Sphere>,
    map: SphereBoxMap,
}

#[derive(Clone, Debug)]
struct Stick {
    box_stick_offset: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LineCounts {
    full_axis0: usize,
    full_axis1: usize,
    full_axis2: usize,
    active_axis0: usize,
    active_axis1: usize,
    active_axis2: usize,
}

impl LineCounts {
    fn axis0_fraction(&self) -> f64 {
        self.active_axis0 as f64 / self.full_axis0 as f64
    }

    fn axis1_fraction(&self) -> f64 {
        self.active_axis1 as f64 / self.full_axis1 as f64
    }

    fn axis2_fraction(&self) -> f64 {
        self.active_axis2 as f64 / self.full_axis2 as f64
    }

    fn total_fraction(&self) -> f64 {
        let active = self.active_axis0 + self.active_axis1 + self.active_axis2;
        let full = self.full_axis0 + self.full_axis1 + self.full_axis2;
        active as f64 / full as f64
    }
}

/// Precomputed active-stick (axis 0) and active-slab (axis 1) plan for one
/// sphere embedded in a column-major 3D FFT box `[n0, n1, n2]`.
#[derive(Clone, Debug)]
struct SkippedPlan {
    dims: [usize; 3],
    box_len: usize,
    box_indices: Vec<usize>,
    stick_i0_indices: Vec<usize>,
    sticks: Vec<Stick>,
    active_i2_ranges: Vec<Range<usize>>,
    counts: LineCounts,
}

impl SkippedPlan {
    fn from_map(map: &SphereBoxMap) -> Self {
        let coarse = map.box_();
        let dims = coarse.dims();
        let [n0, n1, n2] = dims;
        let box_len = coarse.len();
        let g_vecs = map.sphere().g_vecs();

        let mut by_stick: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
        let mut active_i2_set = BTreeSet::new();
        for (g_idx, &g) in g_vecs.iter().enumerate() {
            let [i0, i1, i2] = coarse.wrap_axes(g);
            active_i2_set.insert(i2);
            by_stick.entry((i2, i1)).or_default().push((g_idx, i0));
        }

        let mut sticks = Vec::with_capacity(by_stick.len());
        let mut stick_i0_indices = vec![0usize; g_vecs.len()];
        let mut box_indices = vec![0usize; g_vecs.len()];
        for ((i2, i1), entries) in by_stick {
            let stick_idx = sticks.len();
            let box_stick_offset = (i1 + n1 * i2) * n0;
            sticks.push(Stick { box_stick_offset });
            for (g_idx, i0) in entries {
                stick_i0_indices[g_idx] = stick_idx * n0 + i0;
                box_indices[g_idx] = box_stick_offset + i0;
                debug_assert_eq!(box_indices[g_idx], map.box_index(g_idx));
            }
        }

        let active_i2: Vec<usize> = active_i2_set.into_iter().collect();
        let active_i2_ranges = contiguous_ranges(&active_i2);
        let counts = LineCounts {
            full_axis0: n1 * n2,
            full_axis1: n0 * n2,
            full_axis2: n0 * n1,
            active_axis0: sticks.len(),
            active_axis1: n0 * active_i2.len(),
            active_axis2: n0 * n1,
        };

        Self {
            dims,
            box_len,
            box_indices,
            stick_i0_indices,
            sticks,
            active_i2_ranges,
            counts,
        }
    }

    fn sticks_buf_len(&self) -> usize {
        self.dims[0] * self.sticks.len()
    }
}

fn contiguous_ranges(sorted: &[usize]) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut iter = sorted.iter().copied();
    let Some(mut start) = iter.next() else {
        return ranges;
    };
    let mut prev = start;
    for value in iter {
        if value == prev + 1 {
            prev = value;
        } else {
            ranges.push(start..prev + 1);
            start = value;
            prev = value;
        }
    }
    ranges.push(start..prev + 1);
    ranges
}

fn build_diamond_si_cell(supercell_edge: usize) -> Result<Cell, Box<dyn std::error::Error>> {
    let a_bohr = SI_LATTICE_ANGSTROM / BOHR_TO_ANGSTROM;
    let half = 0.5 * a_bohr;
    let scale = supercell_edge as f64;
    let lattice = [
        [0.0, scale * half, scale * half],
        [scale * half, 0.0, scale * half],
        [scale * half, scale * half, 0.0],
    ];
    let inv = 1.0 / scale;
    let mut atoms = Vec::with_capacity(2 * supercell_edge * supercell_edge * supercell_edge);
    for k in 0..supercell_edge {
        for j in 0..supercell_edge {
            for i in 0..supercell_edge {
                let base = [i as f64 * inv, j as f64 * inv, k as f64 * inv];
                atoms.push(Atom::new(base, 0)?);
                atoms.push(Atom::new(
                    [
                        base[0] + 0.25 * inv,
                        base[1] + 0.25 * inv,
                        base[2] + 0.25 * inv,
                    ],
                    0,
                )?);
            }
        }
    }
    Ok(Cell::new(lattice, atoms)?)
}

fn build_case_27() -> Result<CaseSpec, Box<dyn std::error::Error>> {
    let cell = build_diamond_si_cell(1)?;
    let gk_cutoff = 5.0_f64;
    let cutoff_ha = 0.5 * gk_cutoff * gk_cutoff;
    let dims = [27, 27, 27];
    let coarse = FftBox::new(dims)?;
    let sphere = Arc::new(Sphere::new(
        [0.0, 0.0, 0.0],
        cutoff_ha,
        GSphere::Full,
        &cell,
    )?);
    if sphere.len() != 537 {
        return Err(format!(
            "stage2-gate-nc-lda (27^3) expected 537 plane waves, got {}",
            sphere.len()
        )
        .into());
    }
    let map = SphereBoxMap::coarse(Arc::clone(&sphere), coarse)?;
    Ok(CaseSpec {
        name: "stage2-gate-nc-lda (27^3)",
        dims,
        expected_n_g: 537,
        sphere,
        map,
    })
}

fn build_case_132() -> Result<CaseSpec, Box<dyn std::error::Error>> {
    let cell = build_diamond_si_cell(4)?;
    let cutoff_ha = 25.0_f64; // 50 Ry, gk_cutoff = sqrt(50) bohr^-1 (tenro-rs#93)
    let dims = [132, 132, 132];
    let coarse = FftBox::new(dims)?;
    let sphere = Arc::new(Sphere::new(
        [0.0, 0.0, 0.0],
        cutoff_ha,
        GSphere::Full,
        &cell,
    )?);
    if sphere.len() != 103_379 {
        return Err(format!(
            "size-M (132^3) expected 103379 plane waves, got {}",
            sphere.len()
        )
        .into());
    }
    let map = SphereBoxMap::coarse(Arc::clone(&sphere), coarse)?;
    Ok(CaseSpec {
        name: "size-M 128-atom Si (132^3)",
        dims,
        expected_n_g: 103_379,
        sphere,
        map,
    })
}

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = (*seed >> 11) as f64 / ((1u64 << 53) as f64);
    bits * 2.0 - 1.0
}

fn synthetic_psi(n_g: usize, mut seed: u64) -> Vec<Complex64> {
    (0..n_g)
        .map(|_| Complex64::new(lcg(&mut seed), lcg(&mut seed)))
        .collect()
}

fn synthetic_potential(box_len: usize, mut seed: u64) -> Vec<f64> {
    (0..box_len).map(|_| lcg(&mut seed)).collect()
}

fn col_major_strides_3d(dims: [usize; 3]) -> [isize; 3] {
    [1, dims[0] as isize, (dims[0] * dims[1]) as isize]
}

fn full_forward(
    executor: &mut FftExecutor,
    engine: &mut CpuEngine,
    plan: &SkippedPlan,
    opts_3d: &FftnOptions,
    psi_g: &[Complex64],
    box_buf: &mut [Complex64],
) -> Result<(), tenferro_tensor::Error> {
    box_buf.fill(Complex64::new(0.0, 0.0));
    for (&box_idx, &val) in plan.box_indices.iter().zip(psi_g.iter()) {
        box_buf[box_idx] = val;
    }
    let strides = col_major_strides_3d(plan.dims);
    let view = TypedTensorViewMut::<Complex64>::from_slice(plan.dims, strides, 0, box_buf)?;
    executor.ifftn_in_place(
        TensorWrite::from_view(TensorViewMut::C64(view)),
        opts_3d,
        engine,
    )
}

fn full_backward(
    executor: &mut FftExecutor,
    engine: &mut CpuEngine,
    plan: &SkippedPlan,
    opts_3d: &FftnOptions,
    box_buf: &mut [Complex64],
    out_g: &mut [Complex64],
) -> Result<(), tenferro_tensor::Error> {
    let strides = col_major_strides_3d(plan.dims);
    let view = TypedTensorViewMut::<Complex64>::from_slice(plan.dims, strides, 0, box_buf)?;
    executor.fftn_in_place(
        TensorWrite::from_view(TensorViewMut::C64(view)),
        opts_3d,
        engine,
    )?;
    for (dst, &box_idx) in out_g.iter_mut().zip(plan.box_indices.iter()) {
        *dst = box_buf[box_idx];
    }
    Ok(())
}

fn skipped_forward(
    executor: &mut FftExecutor,
    engine: &mut CpuEngine,
    plan: &SkippedPlan,
    psi_g: &[Complex64],
    sticks_buf: &mut [Complex64],
    box_buf: &mut [Complex64],
) -> Result<(), tenferro_tensor::Error> {
    let [n0, n1, n2] = plan.dims;
    let n_sticks = plan.sticks.len();

    // 1. Scatter sphere into compact active axis-0 sticks and run 1D IFFT along axis 0.
    sticks_buf.fill(Complex64::new(0.0, 0.0));
    for (&stick_idx, &val) in plan.stick_i0_indices.iter().zip(psi_g.iter()) {
        sticks_buf[stick_idx] = val;
    }
    let ifft0 = FftOptions::default().axis(0).norm(FftNorm::Forward);
    {
        let view = TypedTensorViewMut::<Complex64>::from_slice(
            [n0, n_sticks],
            [1, n0 as isize],
            0,
            sticks_buf,
        )?;
        executor.ifft_in_place(
            TensorWrite::from_view(TensorViewMut::C64(view)),
            &ifft0,
            engine,
        )?;
    }

    // 2. Zero-fill box and scatter transformed active sticks into their (i1, i2) columns.
    box_buf.fill(Complex64::new(0.0, 0.0));
    for (s_idx, stick) in plan.sticks.iter().enumerate() {
        let src = s_idx * n0;
        let dst = stick.box_stick_offset;
        box_buf[dst..dst + n0].copy_from_slice(&sticks_buf[src..src + n0]);
    }

    // 3. 1D IFFT along axis 1 on active i2 slab ranges only.
    let ifft1 = FftOptions::default().axis(1).norm(FftNorm::Forward);
    let slab_strides = col_major_strides_3d(plan.dims);
    let plane_len = n0 * n1;
    for range in &plan.active_i2_ranges {
        let slab_len = range.end - range.start;
        let slab = &mut box_buf[range.start * plane_len..range.end * plane_len];
        let view =
            TypedTensorViewMut::<Complex64>::from_slice([n0, n1, slab_len], slab_strides, 0, slab)?;
        executor.ifft_in_place(
            TensorWrite::from_view(TensorViewMut::C64(view)),
            &ifft1,
            engine,
        )?;
    }

    // 4. 1D IFFT along axis 2 over all (r0, r1) lines.
    let ifft2 = FftOptions::default().axis(2).norm(FftNorm::Forward);
    let view = TypedTensorViewMut::<Complex64>::from_slice(
        [n0, n1, n2],
        col_major_strides_3d(plan.dims),
        0,
        box_buf,
    )?;
    executor.ifft_in_place(
        TensorWrite::from_view(TensorViewMut::C64(view)),
        &ifft2,
        engine,
    )
}

fn skipped_backward(
    executor: &mut FftExecutor,
    engine: &mut CpuEngine,
    plan: &SkippedPlan,
    box_buf: &mut [Complex64],
    sticks_buf: &mut [Complex64],
    out_g: &mut [Complex64],
) -> Result<(), tenferro_tensor::Error> {
    let [n0, n1, n2] = plan.dims;
    let n_sticks = plan.sticks.len();
    let plane_len = n0 * n1;
    let inv_n = 1.0 / (plan.box_len as f64);

    // 1. 1D FFT along axis 2 over all (r0, r1) lines (unscaled).
    let fft2 = FftOptions::default().axis(2).norm(FftNorm::Backward);
    {
        let view = TypedTensorViewMut::<Complex64>::from_slice(
            [n0, n1, n2],
            col_major_strides_3d(plan.dims),
            0,
            box_buf,
        )?;
        executor.fft_in_place(
            TensorWrite::from_view(TensorViewMut::C64(view)),
            &fft2,
            engine,
        )?;
    }

    // 2. 1D FFT along axis 1 on active i2 slab ranges only (unscaled).
    let fft1 = FftOptions::default().axis(1).norm(FftNorm::Backward);
    let slab_strides = col_major_strides_3d(plan.dims);
    for range in &plan.active_i2_ranges {
        let slab_len = range.end - range.start;
        let slab = &mut box_buf[range.start * plane_len..range.end * plane_len];
        let view =
            TypedTensorViewMut::<Complex64>::from_slice([n0, n1, slab_len], slab_strides, 0, slab)?;
        executor.fft_in_place(
            TensorWrite::from_view(TensorViewMut::C64(view)),
            &fft1,
            engine,
        )?;
    }

    // 3. Gather active sticks from box and run 1D FFT along axis 0 (unscaled).
    for (s_idx, stick) in plan.sticks.iter().enumerate() {
        let src = stick.box_stick_offset;
        let dst = s_idx * n0;
        sticks_buf[dst..dst + n0].copy_from_slice(&box_buf[src..src + n0]);
    }
    let fft0 = FftOptions::default().axis(0).norm(FftNorm::Backward);
    {
        let view = TypedTensorViewMut::<Complex64>::from_slice(
            [n0, n_sticks],
            [1, n0 as isize],
            0,
            sticks_buf,
        )?;
        executor.fft_in_place(
            TensorWrite::from_view(TensorViewMut::C64(view)),
            &fft0,
            engine,
        )?;
    }

    // 4. Gather sphere coefficients and apply the 1/N normalization once.
    for (dst, &stick_idx) in out_g.iter_mut().zip(plan.stick_i0_indices.iter()) {
        *dst = sticks_buf[stick_idx] * inv_n;
    }
    Ok(())
}

fn max_abs_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (*x - *y).norm())
        .fold(0.0_f64, f64::max)
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    }
}

#[derive(Clone, Debug)]
struct TimingRow {
    variant: String,
    fwd_median_ms: f64,
    fwd_min_ms: f64,
    fwd_max_ms: f64,
    bwd_median_ms: f64,
    bwd_min_ms: f64,
    bwd_max_ms: f64,
    fwd_max_diff: f64,
    bwd_max_diff: f64,
}

struct VariantOutcome {
    row: TimingRow,
    fwd_out: Vec<Complex64>,
    bwd_out: Vec<Complex64>,
}

#[allow(clippy::too_many_arguments)]
fn time_variant(
    variant: &str,
    skipped: bool,
    engine: &mut CpuEngine,
    plan: &SkippedPlan,
    psi_g: &[Complex64],
    phi_box_in: &[Complex64],
    ref_fwd_box: Option<&[Complex64]>,
    ref_bwd_g: Option<&[Complex64]>,
    warmup: usize,
    iters: usize,
) -> Result<VariantOutcome, Box<dyn std::error::Error>> {
    let mut executor = FftExecutor::default();
    let opts_3d = FftnOptions::default()
        .axes(vec![0, 1, 2])
        .norm(FftNorm::Forward);
    let mut box_buf = vec![Complex64::new(0.0, 0.0); plan.box_len];
    let mut sticks_buf = if skipped {
        vec![Complex64::new(0.0, 0.0); plan.sticks_buf_len()]
    } else {
        Vec::new()
    };
    let mut out_g = vec![Complex64::new(0.0, 0.0); psi_g.len()];

    // Warmup both directions so FFT plans and thread-local caches are populated.
    for _ in 0..warmup {
        if skipped {
            skipped_forward(
                &mut executor,
                engine,
                plan,
                psi_g,
                &mut sticks_buf,
                &mut box_buf,
            )?;
            box_buf.copy_from_slice(phi_box_in);
            skipped_backward(
                &mut executor,
                engine,
                plan,
                &mut box_buf,
                &mut sticks_buf,
                &mut out_g,
            )?;
        } else {
            full_forward(&mut executor, engine, plan, &opts_3d, psi_g, &mut box_buf)?;
            box_buf.copy_from_slice(phi_box_in);
            full_backward(
                &mut executor,
                engine,
                plan,
                &opts_3d,
                &mut box_buf,
                &mut out_g,
            )?;
        }
    }

    // Time forward transforms.
    let mut fwd_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        if skipped {
            skipped_forward(
                &mut executor,
                engine,
                plan,
                psi_g,
                &mut sticks_buf,
                &mut box_buf,
            )?;
        } else {
            full_forward(&mut executor, engine, plan, &opts_3d, psi_g, &mut box_buf)?;
        }
        fwd_samples.push(start.elapsed().as_secs_f64() * 1.0e3);
    }
    let fwd_out = box_buf.clone();

    // Time backward transforms (copy the real-space input outside the timer).
    let mut bwd_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        box_buf.copy_from_slice(phi_box_in);
        let start = Instant::now();
        if skipped {
            skipped_backward(
                &mut executor,
                engine,
                plan,
                &mut box_buf,
                &mut sticks_buf,
                &mut out_g,
            )?;
        } else {
            full_backward(
                &mut executor,
                engine,
                plan,
                &opts_3d,
                &mut box_buf,
                &mut out_g,
            )?;
        }
        bwd_samples.push(start.elapsed().as_secs_f64() * 1.0e3);
    }
    let bwd_out = out_g.clone();

    let fwd_max_diff = ref_fwd_box.map_or(0.0, |reference| max_abs_diff(&fwd_out, reference));
    let bwd_max_diff = ref_bwd_g.map_or(0.0, |reference| max_abs_diff(&bwd_out, reference));
    let tol = 1.0e-11;
    if fwd_max_diff > tol || bwd_max_diff > tol {
        return Err(format!(
            "{variant}: mismatch vs full-box RustFFT reference (fwd_max_diff={fwd_max_diff:.3e}, bwd_max_diff={bwd_max_diff:.3e})"
        )
        .into());
    }

    let fwd_median_ms = median(&mut fwd_samples);
    let fwd_min_ms = fwd_samples[0];
    let fwd_max_ms = fwd_samples[fwd_samples.len() - 1];
    let bwd_median_ms = median(&mut bwd_samples);
    let bwd_min_ms = bwd_samples[0];
    let bwd_max_ms = bwd_samples[bwd_samples.len() - 1];

    Ok(VariantOutcome {
        row: TimingRow {
            variant: variant.to_owned(),
            fwd_median_ms,
            fwd_min_ms,
            fwd_max_ms,
            bwd_median_ms,
            bwd_min_ms,
            bwd_max_ms,
            fwd_max_diff,
            bwd_max_diff,
        },
        fwd_out,
        bwd_out,
    })
}

fn rustfft_version_from_lock() -> String {
    let lock_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.lock");
    let Ok(text) = fs::read_to_string(lock_path) else {
        return "unknown".to_owned();
    };
    let mut in_rustfft = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed == "[[package]]" {
            in_rustfft = false;
        } else if trimmed == "name = \"rustfft\"" {
            in_rustfft = true;
        } else if in_rustfft && let Some(rest) = trimmed.strip_prefix("version = ") {
            return rest.trim_matches('"').to_owned();
        }
    }
    "unknown".to_owned()
}

#[cfg(feature = "fftw")]
fn read_pc_version(pc_path: &Path) -> Option<String> {
    let text = fs::read_to_string(pc_path).ok()?;
    for line in text.lines() {
        if let Some(rest) = line.trim().strip_prefix("Version:") {
            let version = rest.trim();
            if !version.is_empty() {
                return Some(version.to_owned());
            }
        }
    }
    None
}

#[cfg(feature = "fftw")]
fn detect_fftw_version(fftw_dir: Option<&Path>) -> String {
    if let Some(dir) = fftw_dir
        && let Some(version) = read_pc_version(&dir.join("pkgconfig/fftw3.pc"))
    {
        return version;
    }
    if let Some(ld_paths) = env::var_os("LD_LIBRARY_PATH") {
        for dir in env::split_paths(&ld_paths) {
            if let Some(version) = read_pc_version(&dir.join("pkgconfig/fftw3.pc")) {
                return version;
            }
        }
    }
    if let Ok(output) = Command::new("pkg-config")
        .args(["--modversion", "fftw3"])
        .output()
        && output.status.success()
    {
        let text = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        if !text.is_empty() {
            return text;
        }
    }
    if let Ok(output) = Command::new("fftw-wisdom").arg("--version").output()
        && output.status.success()
        && let Some(first) = String::from_utf8_lossy(&output.stdout).lines().next()
    {
        return first.trim().to_owned();
    }
    "unknown".to_owned()
}

fn hostname() -> String {
    Command::new("hostname")
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_owned())
}

fn cpu_model() -> String {
    let Ok(text) = fs::read_to_string("/proc/cpuinfo") else {
        return "unknown".to_owned();
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("model name")
            && let Some((_, value)) = rest.split_once(':')
        {
            return value.trim().to_owned();
        }
    }
    "unknown".to_owned()
}

fn cpu_affinity() -> String {
    let Ok(text) = fs::read_to_string("/proc/self/status") else {
        return "unknown".to_owned();
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("Cpus_allowed_list:") {
            return rest.trim().to_owned();
        }
    }
    "unknown".to_owned()
}

fn git_head() -> String {
    Command::new("git")
        .arg("-C")
        .arg(env!("CARGO_MANIFEST_DIR"))
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        .filter(|head| !head.is_empty())
        .unwrap_or_else(|| "unknown".to_owned())
}

fn parse_usize(
    args: &mut impl Iterator<Item = String>,
    flag: &str,
) -> Result<usize, Box<dyn std::error::Error>> {
    let text = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
    Ok(text
        .parse::<usize>()
        .map_err(|_| format!("{flag} expects a non-negative integer, got {text:?}"))?)
}

fn run_case(
    case: &CaseSpec,
    warmup: usize,
    iters: usize,
    #[allow(unused_variables)] fftw_dir: Option<&Path>,
    #[cfg(feature = "fftw")] fftw_planning: FftwPlanningSelection,
) -> Result<(), Box<dyn std::error::Error>> {
    let plan = SkippedPlan::from_map(&case.map);
    assert_eq!(case.sphere.len(), case.expected_n_g);

    let psi_g = synthetic_psi(case.sphere.len(), 0x5eed_9701);
    let potential = synthetic_potential(plan.box_len, 0x5eed_9702);

    // Precompute real-space input phi(r) = V(r) * psi(r) for backward transforms.
    let mut serial_engine = CpuEngine::serial();
    let (full_rust_row, ref_fwd_box, ref_bwd_g) = {
        let mut init_exec = FftExecutor::default();
        let opts_3d = FftnOptions::default()
            .axes(vec![0, 1, 2])
            .norm(FftNorm::Forward);
        let mut psi_r = vec![Complex64::new(0.0, 0.0); plan.box_len];
        full_forward(
            &mut init_exec,
            &mut serial_engine,
            &plan,
            &opts_3d,
            &psi_g,
            &mut psi_r,
        )?;
        let phi_box_in: Vec<Complex64> = psi_r
            .iter()
            .zip(potential.iter())
            .map(|(&z, &v)| z * v)
            .collect();

        let full_out = time_variant(
            "full_rustfft",
            false,
            &mut serial_engine,
            &plan,
            &psi_g,
            &phi_box_in,
            None,
            None,
            warmup,
            iters,
        )?;
        let ref_fwd = full_out.fwd_out;
        let ref_bwd = full_out.bwd_out;
        let skip_out = time_variant(
            "skipped_rustfft",
            true,
            &mut serial_engine,
            &plan,
            &psi_g,
            &phi_box_in,
            Some(&ref_fwd),
            Some(&ref_bwd),
            warmup,
            iters,
        )?;

        #[cfg_attr(not(feature = "fftw"), allow(unused_mut))]
        let mut rows = vec![full_out.row, skip_out.row];

        #[cfg(feature = "fftw")]
        {
            use std::num::NonZeroUsize;
            use tenferro_fft::{Fftw, FftwPlanning};

            let plannings: &[(&str, FftwPlanning)] = match fftw_planning {
                FftwPlanningSelection::Estimate => &[("fftw_estimate", FftwPlanning::Estimate)],
                FftwPlanningSelection::Measure => &[("fftw_measure", FftwPlanning::Measure)],
                FftwPlanningSelection::Both => &[
                    ("fftw_estimate", FftwPlanning::Estimate),
                    ("fftw_measure", FftwPlanning::Measure),
                ],
            };
            for &(label, planning) in plannings {
                let loaded = match fftw_dir {
                    Some(dir) => Fftw::load_from(dir, planning, NonZeroUsize::MIN),
                    None => Fftw::load(planning, NonZeroUsize::MIN),
                };
                match loaded {
                    Ok(fftw) => {
                        let mut fftw_engine = CpuEngine::serial();
                        fftw.install(&mut fftw_engine);
                        let row_full = time_variant(
                            &format!("full_{label}"),
                            false,
                            &mut fftw_engine,
                            &plan,
                            &psi_g,
                            &phi_box_in,
                            Some(&ref_fwd),
                            Some(&ref_bwd),
                            warmup,
                            iters,
                        )?
                        .row;
                        let row_skip = time_variant(
                            &format!("skipped_{label}"),
                            true,
                            &mut fftw_engine,
                            &plan,
                            &psi_g,
                            &phi_box_in,
                            Some(&ref_fwd),
                            Some(&ref_bwd),
                            warmup,
                            iters,
                        )?
                        .row;
                        rows.push(row_full);
                        rows.push(row_skip);
                    }
                    Err(err) => {
                        eprintln!(
                            "warning: could not load FFTW ({label}): {err}\n  hint: set --fftw-dir PATH or LD_LIBRARY_PATH to a directory with libfftw3.so.3 and libfftw3f.so.3"
                        );
                        break;
                    }
                }
            }
        }

        let counts = plan.counts;
        println!("\n=== {} ===", case.name);
        println!(
            "box {:?}, n_g = {}, active_i2_ranges = {:?}",
            case.dims,
            case.sphere.len(),
            plan.active_i2_ranges
        );
        println!(
            "lines_per_dir: axis0 = {}/{} ({:.2}%), axis1 = {}/{} ({:.2}%), axis2 = {}/{} ({:.2}%), total = {:.2}%",
            counts.active_axis0,
            counts.full_axis0,
            counts.axis0_fraction() * 100.0,
            counts.active_axis1,
            counts.full_axis1,
            counts.axis1_fraction() * 100.0,
            counts.active_axis2,
            counts.full_axis2,
            counts.axis2_fraction() * 100.0,
            counts.total_fraction() * 100.0,
        );
        println!(
            "{:<22} {:>11} {:>11} {:>11} {:>9} {:>9} {:>11} {:>11}",
            "variant",
            "fwd_med_ms",
            "bwd_med_ms",
            "sum_med_ms",
            "fwd_x",
            "bwd_x",
            "fwd_diff",
            "bwd_diff"
        );
        let base_fwd = rows[0].fwd_median_ms;
        let base_bwd = rows[0].bwd_median_ms;
        for row in &rows {
            let sum_ms = row.fwd_median_ms + row.bwd_median_ms;
            let fwd_speedup = base_fwd / row.fwd_median_ms;
            let bwd_speedup = base_bwd / row.bwd_median_ms;
            println!(
                "{:<22} {:>11.4} {:>11.4} {:>11.4} {:>8.2}x {:>8.2}x {:>11.2e} {:>11.2e}",
                row.variant,
                row.fwd_median_ms,
                row.bwd_median_ms,
                sum_ms,
                fwd_speedup,
                bwd_speedup,
                row.fwd_max_diff,
                row.bwd_max_diff,
            );
            println!(
                "  range_ms: fwd [{:.4}, {:.4}], bwd [{:.4}, {:.4}]",
                row.fwd_min_ms, row.fwd_max_ms, row.bwd_min_ms, row.bwd_max_ms
            );
        }

        (rows[0].clone(), ref_fwd, ref_bwd)
    };
    let _ = (full_rust_row, ref_fwd_box, ref_bwd_g);
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut warmup = 3usize;
    let mut iters = 15usize;
    let mut cases = CaseSelection::All;
    let mut fftw_dir: Option<PathBuf> = env::var_os("TENRO_FFTW_DIR").map(PathBuf::from);
    #[cfg(feature = "fftw")]
    let mut fftw_planning = FftwPlanningSelection::Both;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--warmup" => warmup = parse_usize(&mut args, "--warmup")?,
            "--iters" => iters = parse_usize(&mut args, "--iters")?,
            "--cases" => {
                let value = args.next().ok_or("--cases needs a value (all|27|132)")?;
                cases = match value.as_str() {
                    "all" => CaseSelection::All,
                    "27" => CaseSelection::Box27,
                    "132" => CaseSelection::Box132,
                    other => {
                        return Err(format!(
                            "unknown --cases value {other:?}; expected all, 27, or 132"
                        )
                        .into());
                    }
                };
            }
            "--fftw-dir" => {
                let value = args.next().ok_or("--fftw-dir needs a directory path")?;
                fftw_dir = Some(PathBuf::from(value));
            }
            #[cfg(feature = "fftw")]
            "--fftw-planning" => {
                let value = args
                    .next()
                    .ok_or("--fftw-planning needs a value (estimate|measure|both)")?;
                fftw_planning = match value.as_str() {
                    "estimate" => FftwPlanningSelection::Estimate,
                    "measure" => FftwPlanningSelection::Measure,
                    "both" => FftwPlanningSelection::Both,
                    other => {
                        return Err(format!(
                            "unknown --fftw-planning value {other:?}; expected estimate, measure, or both"
                        )
                        .into());
                    }
                };
            }
            other => {
                return Err(format!(
                    "unknown argument {other:?}; usage: bench_fft_h [--warmup N] [--iters N] [--cases all|27|132] [--fftw-dir DIR] [--fftw-planning estimate|measure|both]"
                )
                .into());
            }
        }
    }
    if iters == 0 {
        return Err("--iters must be at least 1".into());
    }

    println!("benchmark bench_fft_h (issue #97)");
    println!("host {}", hostname());
    println!("cpu {}", cpu_model());
    println!("cpus_allowed {}", cpu_affinity());
    println!("threads 1 (CpuEngine::serial)");
    println!("warmup {warmup}");
    println!("iters {iters}");
    println!("git_head {}", git_head());
    println!("rustfft_version {}", rustfft_version_from_lock());
    #[cfg(feature = "fftw")]
    {
        println!("fftw_feature enabled");
        println!("fftw_version {}", detect_fftw_version(fftw_dir.as_deref()));
        if let Some(dir) = &fftw_dir {
            println!("fftw_dir {}", dir.display());
        }
    }
    #[cfg(not(feature = "fftw"))]
    {
        let _ = &fftw_dir;
        println!(
            "fftw_feature disabled (rebuild with `--features fftw` to benchmark FFTW through tenferro-fft/fftw)"
        );
    }

    let selected: Vec<CaseSpec> = match cases {
        CaseSelection::All => vec![build_case_27()?, build_case_132()?],
        CaseSelection::Box27 => vec![build_case_27()?],
        CaseSelection::Box132 => vec![build_case_132()?],
    };

    for case in &selected {
        #[cfg(feature = "fftw")]
        run_case(case, warmup, iters, fftw_dir.as_deref(), fftw_planning)?;
        #[cfg(not(feature = "fftw"))]
        run_case(case, warmup, iters, fftw_dir.as_deref())?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skipped_matches_full_on_stage2_27_box() {
        let case = build_case_27().expect("build 27^3 stage2-gate-nc-lda case");
        assert_eq!(case.sphere.len(), 537);
        let plan = SkippedPlan::from_map(&case.map);
        assert_eq!(plan.counts.full_axis0, 27 * 27);
        assert_eq!(plan.counts.full_axis1, 27 * 27);
        assert_eq!(plan.counts.full_axis2, 27 * 27);
        assert!(plan.counts.active_axis0 < plan.counts.full_axis0);
        assert!(plan.counts.active_axis1 < plan.counts.full_axis1);
        assert_eq!(plan.counts.active_axis2, plan.counts.full_axis2);

        let psi_g = synthetic_psi(case.sphere.len(), 0x1234_5678);
        let potential = synthetic_potential(plan.box_len, 0x8765_4321);
        let opts_3d = FftnOptions::default()
            .axes(vec![0, 1, 2])
            .norm(FftNorm::Forward);
        let mut engine = CpuEngine::serial();
        let mut exec_full = FftExecutor::default();
        let mut exec_skip = FftExecutor::default();

        let mut box_full = vec![Complex64::new(0.0, 0.0); plan.box_len];
        let mut box_skip = vec![Complex64::new(0.0, 0.0); plan.box_len];
        let mut sticks_buf = vec![Complex64::new(0.0, 0.0); plan.sticks_buf_len()];

        full_forward(
            &mut exec_full,
            &mut engine,
            &plan,
            &opts_3d,
            &psi_g,
            &mut box_full,
        )
        .expect("full forward");
        skipped_forward(
            &mut exec_skip,
            &mut engine,
            &plan,
            &psi_g,
            &mut sticks_buf,
            &mut box_skip,
        )
        .expect("skipped forward");

        let fwd_err = max_abs_diff(&box_full, &box_skip);
        assert!(fwd_err < 1.0e-12, "forward mismatch: {fwd_err:.3e}");

        for (z_full, &v) in box_full.iter_mut().zip(potential.iter()) {
            *z_full *= v;
        }
        box_skip.copy_from_slice(&box_full);

        let mut out_full = vec![Complex64::new(0.0, 0.0); psi_g.len()];
        let mut out_skip = vec![Complex64::new(0.0, 0.0); psi_g.len()];
        full_backward(
            &mut exec_full,
            &mut engine,
            &plan,
            &opts_3d,
            &mut box_full,
            &mut out_full,
        )
        .expect("full backward");
        skipped_backward(
            &mut exec_skip,
            &mut engine,
            &plan,
            &mut box_skip,
            &mut sticks_buf,
            &mut out_skip,
        )
        .expect("skipped backward");

        let bwd_err = max_abs_diff(&out_full, &out_skip);
        assert!(bwd_err < 1.0e-12, "backward mismatch: {bwd_err:.3e}");
    }

    #[test]
    fn size_m_132_box_plane_wave_count_and_plan() {
        let case = build_case_132().expect("build 132^3 size-M case");
        assert_eq!(case.sphere.len(), 103_379);
        let plan = SkippedPlan::from_map(&case.map);
        assert_eq!(plan.dims, [132, 132, 132]);
        assert!(plan.counts.axis0_fraction() < 0.25);
        assert!(plan.counts.axis1_fraction() < 0.60);
        assert_eq!(plan.counts.axis2_fraction(), 1.0);
        assert!(plan.counts.total_fraction() < 0.65);
    }

    #[test]
    fn contiguous_ranges_splits_wrapped_slab_indices() {
        assert_eq!(contiguous_ranges(&[]), Vec::<Range<usize>>::new());
        assert_eq!(
            contiguous_ranges(&[0, 1, 2, 24, 25, 26]),
            vec![0..3, 24..27]
        );
        assert_eq!(contiguous_ranges(&[5]), vec![5..6]);
    }
}
