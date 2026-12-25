//! Smoke benchmarks for the core crate.
//!
//! `double_in_place` proves the `criterion` harness is wired up.
//! `gene_mean_var` times the per-gene statistics kernel (the HVG and PCA
//! scaling input) on a synthetic count matrix, so a change to its arithmetic
//! has a before/after number on the same input.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use polariseq_core::double_in_place;
use polariseq_core::matrix::CsrMatrix;
use polariseq_core::preprocess::gene_mean_var;

fn bench_double_in_place(c: &mut Criterion) {
    let mut group = c.benchmark_group("double_in_place");
    for &n in &[1_000usize, 100_000, 1_000_000] {
        group.bench_function(n.to_string(), |b| {
            b.iter_batched(
                || vec![1.0_f64; n],
                |mut v| {
                    double_in_place(black_box(&mut v));
                    v
                },
                criterion::BatchSize::LargeInput,
            )
        });
    }
    group.finish();
}

/// 200 000 cells × 2 000 genes at about 5 % density, count-like values,
/// built from a fixed linear congruential stream so every run sees the
/// same bytes.
fn synthetic_counts() -> CsrMatrix {
    let (nrows, ncols) = (200_000_usize, 2_000_usize);
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 33
    };
    let mut indptr = Vec::with_capacity(nrows + 1);
    let mut indices = Vec::new();
    let mut data = Vec::new();
    indptr.push(0_u32);
    for _ in 0..nrows {
        for j in 0..ncols {
            if next() % 20 == 0 {
                indices.push(u32::try_from(j).expect("ncols fits u32"));
                data.push(f32::from(u16::try_from(1 + next() % 50).expect("small")));
            }
        }
        indptr.push(u32::try_from(indices.len()).expect("nnz fits u32"));
    }
    CsrMatrix {
        indptr,
        indices,
        data,
        nrows,
        ncols,
    }
}

fn bench_gene_mean_var(c: &mut Criterion) {
    let m = synthetic_counts();
    let mut group = c.benchmark_group("gene_mean_var");
    group.sample_size(20);
    for expm1 in [false, true] {
        group.bench_function(if expm1 { "expm1" } else { "raw" }, |b| {
            b.iter(|| gene_mean_var(black_box(&m), expm1));
        });
    }
    group.finish();
}

criterion_group!(benches, bench_double_in_place, bench_gene_mean_var);
criterion_main!(benches);
