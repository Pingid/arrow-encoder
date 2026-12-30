use arrow_encoder::arrow::array::ArrayRef;
use arrow_encoder::arrow::datatypes::{DataType, Field, Fields};

use super::Bench;

pub mod columnar;
pub mod commit;
pub mod downcast;
pub mod dyndispatch;
pub mod fnptr;
pub mod resolved;
pub mod staged_downcast;
pub mod staged_dyndispatch;
pub mod staged_visitor;
pub mod staticdispatch;
pub mod visitor;

// --------------------------------- core ----------------------------------

/// A workload's row type: its column count, display name, and how to generate
/// `n` rows (generation is never timed).
pub trait RowKind: Sized {
    const FIELDS: usize;
    const NAME: &'static str;
    fn generate(n: usize) -> Vec<Self>;
}

/// One dispatch experiment over a single [`RowKind`]. Add one by writing a unit
/// struct and `impl Exp` — usually a single [`exp!`] line — then registering it
/// in [`experiments`]. No central enum to keep in sync.
pub trait Exp {
    type Row: RowKind;

    /// Label shown in the terminal output.
    fn name(&self) -> &'static str {
        "unknown"
    }

    /// Groups the result and picks its comparison baseline in the summary.
    fn category(&self) -> Option<Category> {
        None
    }

    /// Runs the experiment on the given rows, returning one finished column.
    fn run(&self, rows: &[Self::Row]) -> ArrayRef;
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Category {
    /// Isolated commit-stage: a value is already in hand, just appended.
    Commit,
    /// A full two-phase encoder: stage every column, then commit the row.
    StageCommit,
}

impl Category {
    pub fn label(self) -> &'static str {
        match self {
            Category::Commit => "commit",
            Category::StageCommit => "stage->commit",
        }
    }
}

/// Display label for a category slot; `None` means a direct-append encoder.
pub fn category_label(c: Option<Category>) -> &'static str {
    match c {
        Some(c) => c.label(),
        None => "direct",
    }
}

/// A type-erased runnable experiment: its metadata plus a closure that
/// generates rows (untimed) and benches [`Exp::run`] on them.
pub struct Job {
    pub name: &'static str,
    pub row: &'static str,
    pub fields: usize,
    pub category: Option<Category>,
    run: Box<dyn Fn(usize) -> Bench>,
}

impl Job {
    pub fn of<E: Exp + 'static>(exp: E) -> Self {
        Self {
            name: exp.name(),
            row: <E::Row as RowKind>::NAME,
            fields: <E::Row as RowKind>::FIELDS,
            category: exp.category(),
            run: Box::new(move |n| {
                let rows = <E::Row as RowKind>::generate(n);
                Bench::run(n, <E::Row as RowKind>::FIELDS, || exp.run(&rows))
            }),
        }
    }

    pub fn bench(&self, n: usize) -> Bench {
        (self.run)(n)
    }
}

/// Generate a unit struct + `Exp` impl that delegates to a free `run` fn.
/// Invoke inside a `variant/*.rs` module (which has `use super::*` in scope).
macro_rules! exp {
    ($name:ident, $label:literal, $row:ty, $cat:expr, $run:ident) => {
        pub struct $name;
        impl Exp for $name {
            type Row = $row;
            fn name(&self) -> &'static str {
                $label
            }
            fn category(&self) -> Option<Category> {
                $cat
            }
            fn run(&self, rows: &[$row]) -> ArrayRef {
                $run(rows)
            }
        }
    };
}
pub(crate) use exp;

/// The registry: every experiment that runs. Append new ones here.
pub fn experiments() -> Vec<Job> {
    vec![
        // numeric: Int64 / Float64 / Boolean / Int32
        Job::of(staticdispatch::Numeric),
        Job::of(columnar::Numeric),
        Job::of(visitor::Numeric),
        Job::of(dyndispatch::Numeric),
        Job::of(fnptr::Numeric),
        Job::of(staged_visitor::Numeric),
        Job::of(staged_dyndispatch::Numeric),
        Job::of(staged_downcast::Numeric),
        Job::of(downcast::Numeric),
        Job::of(resolved::Numeric),
        // mixed: Int64 / Utf8 / nullable Int32
        Job::of(staticdispatch::Mixed),
        Job::of(columnar::Mixed),
        Job::of(visitor::Mixed),
        Job::of(dyndispatch::Mixed),
        Job::of(fnptr::Mixed),
        Job::of(staged_visitor::Mixed),
        Job::of(staged_dyndispatch::Mixed),
        Job::of(staged_downcast::Mixed),
        Job::of(downcast::Mixed),
        Job::of(resolved::Mixed),
        // nested: List<Int64> / Struct{Int64,Float64}
        Job::of(staticdispatch::Nested),
        Job::of(columnar::Nested),
        Job::of(visitor::Nested),
        Job::of(dyndispatch::Nested),
        Job::of(fnptr::Nested),
        Job::of(staged_visitor::Nested),
        Job::of(staged_dyndispatch::Nested),
        Job::of(staged_downcast::Nested),
        Job::of(downcast::Nested),
        Job::of(resolved::Nested),
        // commit: append a value already staged, one column
        Job::of(commit::Concrete),
        Job::of(commit::Enum4),
        Job::of(commit::Enum35),
        Job::of(commit::Downcast),
    ]
}

// ------------------------------- row kinds -------------------------------

#[derive(Clone, Copy)]
pub struct Row {
    pub a: i64,
    pub b: f64,
    pub c: bool,
    pub d: i32,
}

impl RowKind for Row {
    const FIELDS: usize = 4;
    const NAME: &'static str = "numeric";
    fn generate(n: usize) -> Vec<Self> {
        (0..n)
            .map(|i| Row {
                a: i as i64,
                b: i as f64 * 1.5,
                c: i % 2 == 0,
                d: (i as i32).wrapping_mul(3),
            })
            .collect()
    }
}

pub struct MixedRow {
    pub a: i64,
    pub s: String,
    pub d: Option<i32>,
}

impl RowKind for MixedRow {
    const FIELDS: usize = 3;
    const NAME: &'static str = "mixed";
    fn generate(n: usize) -> Vec<Self> {
        let pool: Vec<String> = (0..128).map(|i| format!("val-{i:03}")).collect();
        (0..n)
            .map(|i| MixedRow {
                a: i as i64,
                s: pool[i % pool.len()].clone(),
                d: if i % 4 == 0 { None } else { Some(i as i32) },
            })
            .collect()
    }
}

/// One `List<Int64>` (length 4) and one `Struct { a: Int64, b: Float64 }`.
pub struct NestedRow {
    pub list: [i64; 4],
    pub sa: i64,
    pub sb: f64,
}

impl RowKind for NestedRow {
    const FIELDS: usize = 2;
    const NAME: &'static str = "nested";
    fn generate(n: usize) -> Vec<Self> {
        (0..n)
            .map(|i| NestedRow {
                list: [i as i64, i as i64 + 1, i as i64 + 2, i as i64 + 3],
                sa: i as i64,
                sb: i as f64 * 0.5,
            })
            .collect()
    }
}

/// A scalar i64 workload for the isolated commit-stage experiments.
pub struct ScalarRow {
    pub v: i64,
}

impl RowKind for ScalarRow {
    const FIELDS: usize = 1;
    const NAME: &'static str = "commit";
    fn generate(n: usize) -> Vec<Self> {
        (0..n).map(|i| ScalarRow { v: i as i64 }).collect()
    }
}

/// Fields of the nested `Struct` column.
pub fn struct_fields() -> Fields {
    Fields::from(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Float64, false),
    ])
}
