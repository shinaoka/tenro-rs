#![allow(dead_code)]

pub mod reference;

use std::collections::BTreeMap;
use std::sync::Arc;

use tenferro_tensor::{Complex64, TypedTensor};
use tenro_crystal::Cell;

pub fn cubic_cell(a: f64) -> Cell {
    Cell::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]], Vec::new()).unwrap()
}

pub fn skewed_cell() -> Cell {
    Cell::new(
        [[4.0, 0.0, 0.0], [1.1, 4.3, 0.0], [0.4, 0.9, 3.8]],
        Vec::new(),
    )
    .unwrap()
}

pub fn q_norm2(cell: &Cell, k_frac: [f64; 3], g: [i32; 3]) -> f64 {
    let b = cell.reciprocal();
    let mut q = [0.0f64; 3];
    for axis in 0..3 {
        let coeff = k_frac[axis] + f64::from(g[axis]);
        for d in 0..3 {
            q[d] += coeff * b[axis][d];
        }
    }
    q[0] * q[0] + q[1] * q[1] + q[2] * q[2]
}

pub fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = (*seed >> 11) as f64 / ((1u64 << 53) as f64);
    bits * 2.0 - 1.0
}

pub fn random_complex(seed: &mut u64) -> Complex64 {
    Complex64::new(lcg(seed), lcg(seed))
}

pub fn hermite_g_field(
    sphere: &Arc<tenro_planewave::Sphere>,
    ncomp: usize,
    seed: u64,
) -> TypedTensor<Complex64> {
    let mut map: BTreeMap<[i32; 3], usize> = BTreeMap::new();
    for (idx, &g) in sphere.g_vecs().iter().enumerate() {
        map.insert(g, idx);
    }
    let mut rng = seed;
    let mut data = vec![Complex64::new(0.0, 0.0); sphere.len() * ncomp];
    for (idx, &g) in sphere.g_vecs().iter().enumerate() {
        if g == [0, 0, 0] {
            for comp in 0..ncomp {
                data[idx + sphere.len() * comp] = Complex64::new(lcg(&mut rng), 0.0);
            }
        } else if let Some(&partner) = map.get(&[-g[0], -g[1], -g[2]]) {
            if idx < partner {
                for comp in 0..ncomp {
                    let value = random_complex(&mut rng);
                    data[idx + sphere.len() * comp] = value;
                    data[partner + sphere.len() * comp] = value.conj();
                }
            }
        } else {
            // Sphere missing a partner should not happen for Full; leave zero.
            for comp in 0..ncomp {
                data[idx + sphere.len() * comp] = Complex64::new(lcg(&mut rng), 0.0);
            }
        }
    }
    TypedTensor::from_vec_col_major([sphere.len(), ncomp], data).unwrap()
}
