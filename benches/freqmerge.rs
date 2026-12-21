// Frequencies::merge shapes, for judging a "walk the smaller table" swap.
//
// qsv folds chunk tables in file order into an accumulator that starts as the
// first chunk (frequency.rs merge_ftables, stats.rs chunk merge), so `self` is
// usually the larger side. The swap only triggers when `self` is smaller.
// Run once per library version (criterion --save-baseline / --baseline).
//
// RESULT (2026-12-21, aarch64, 1M keys): swap kept. Fold shapes unchanged
// (swap never triggers; deltas were noise). small_into_1M 21.3 -> 7.6 ms
// (0 / 1k keys) and 28.7 -> 13.0 ms (100k); the 7.6 ms floor is dropping the
// 1M-key table inside the timed routine, so the merge itself goes to ~0.
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use stats::{Commute, Frequencies};
use std::hint::black_box;

const N: usize = 1_000_000;
const PARTS: usize = 16;

fn lcg(seed: u64) -> impl FnMut() -> u64 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        s >> 16
    }
}

fn table(keys: impl Iterator<Item = Vec<u8>>) -> Frequencies<Vec<u8>> {
    let mut f: Frequencies<Vec<u8>> = Frequencies::new();
    for k in keys {
        f.add_borrowed(&k);
    }
    f
}

/// 16 chunk tables, as qsv builds per-chunk.
fn partials(high_card: bool) -> Vec<Frequencies<Vec<u8>>> {
    let mut next = lcg(0xABCD_1234);
    let per = N / PARTS;
    (0..PARTS)
        .map(|p| {
            table((0..per).map(|i| {
                if high_card {
                    format!("{:08}", p * per + i).into_bytes()
                } else {
                    format!("category_{:04}", next() % 5000).into_bytes()
                }
            }))
        })
        .collect()
}

fn fold(parts: Vec<Frequencies<Vec<u8>>>) -> usize {
    let mut it = parts.into_iter();
    let mut acc = it.next().unwrap();
    for p in it {
        acc.merge(p);
    }
    acc.len()
}

fn bench(c: &mut Criterion) {
    let mut g = c.benchmark_group("freqmerge");
    g.sample_size(20);

    // qsv's shape: in-order fold, self >= other on every merge
    for (label, hc) in [("fold_low_card_5000", false), ("fold_high_card", true)] {
        let parts = partials(hc);
        g.bench_function(label, |b| {
            b.iter_batched(
                || parts.clone(),
                |p| black_box(fold(p)),
                criterion::BatchSize::LargeInput,
            );
        });
    }

    // where a swap triggers: a small self absorbing a 1M-key table
    let big = table((0..N).map(|i| format!("{i:08}").into_bytes()));
    for small_len in [0usize, 1_000, 100_000] {
        let small = table((0..small_len).map(|i| format!("{:08}", i * 7).into_bytes()));
        g.bench_with_input(
            BenchmarkId::new("small_into_1M", small_len),
            &(small, big.clone()),
            |b, (s, l)| {
                b.iter_batched(
                    || (s.clone(), l.clone()),
                    |(mut s, l)| {
                        s.merge(l);
                        black_box(s.len())
                    },
                    criterion::BatchSize::LargeInput,
                );
            },
        );
    }
    g.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
