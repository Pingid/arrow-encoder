use arrow_encoder::arrow::array::ArrayRef;
use std::hint::black_box;
use std::time::{Duration, Instant};

mod variant;
pub use variant::*;

pub const N: usize = 2_000_000;

/// A timed result: best-of-N wall time plus derived per-cell and per-row rates.
pub struct Bench {
    pub best: Duration,
    pub ns: f64,
    pub mrows: f64,
}

impl Bench {
    /// Warm up, then time `f` (`n` rows of `cells_per_row` cells) best-of-6.
    pub fn run(n: usize, cells_per_row: usize, mut f: impl FnMut() -> ArrayRef) -> Self {
        for _ in 0..2 {
            black_box(f());
        }
        let mut best = Duration::MAX;
        for _ in 0..6 {
            let t = Instant::now();
            let o = f();
            best = best.min(t.elapsed());
            black_box(o);
        }
        let ns = best.as_nanos() as f64 / (n * cells_per_row) as f64;
        let mrows = n as f64 / best.as_secs_f64() / 1e6;
        Self { best, ns, mrows }
    }
}

impl std::fmt::Display for Bench {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:>9.2?}  {:>6.3} ns/cell  {:>7.1} Mrow/s",
            self.best, self.ns, self.mrows
        )
    }
}
