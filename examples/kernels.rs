// © 2026 Tony dev web. SPDX-License-Identifier: MIT
//! Throughput of the dense kernels on data that fits in cache: `cargo run --release --example kernels`.

use std::time::Instant;

use moteur_jepa::math::{axpy_f16, dot, linear};

fn main() {
    let a: Vec<f32> = (0..384).map(|i| (i as f32 * 0.37).sin()).collect();
    let b: Vec<f32> = (0..384).map(|i| (i as f32 * 0.11).cos()).collect();
    let n = 2_000_000;
    let t = Instant::now();
    let mut s = 0.0;
    for _ in 0..n {
        s += dot(std::hint::black_box(&a), std::hint::black_box(&b));
    }
    let dt = t.elapsed().as_secs_f64();
    println!("dot 384: {:.1} ns, {:.1} GFLOP/s ({s:.0})", dt / n as f64 * 1e9, 2.0 * 384.0 * n as f64 / dt / 1e9);

    // The two encoder layers of a 128 → 384 → 256 model.
    let (e, c, z) = (128, 384, 256);
    let w1: Vec<f32> = (0..e * c).map(|i| (i as f32 * 0.001).sin() * 0.1).collect();
    let w2: Vec<f32> = (0..c * z).map(|i| (i as f32 * 0.002).cos() * 0.1).collect();
    let (b1, b2) = (vec![0.0; c], vec![0.0; z]);
    let x: Vec<f32> = (0..e).map(|i| (i as f32).sin()).collect();
    let (mut h, mut out) = (vec![0.0; c], vec![0.0; z]);
    let reps = 50_000;
    let t = Instant::now();
    for _ in 0..reps {
        linear(&w1, &b1, std::hint::black_box(&x), &mut h);
        linear(&w2, &b2, &h, &mut out);
        std::hint::black_box(&out);
    }
    let per_text = t.elapsed().as_secs_f64() / reps as f64;
    println!("dense layers 128→384→256: {:.1} µs per text, {:.1} GFLOP/s", per_text * 1e6, 2.0 * (e * c + c * z) as f64 / per_text / 1e9);

    // Pooling: 95 rows of 128 halves.
    let rows: Vec<u8> = (0..95 * e).flat_map(|i| moteur_jepa::half::f32_to_f16((i as f32 * 0.01).sin()).to_le_bytes()).collect();
    let mut acc = vec![0.0f32; e];
    let t = Instant::now();
    for _ in 0..reps {
        for r in rows.chunks_exact(e * 2) {
            axpy_f16(&mut acc, 0.1, std::hint::black_box(r));
        }
    }
    let per_text = t.elapsed().as_secs_f64() / reps as f64;
    println!("pooling 95 F16 rows of 128: {:.1} µs per text ({})", per_text * 1e6, acc[0]);
}
