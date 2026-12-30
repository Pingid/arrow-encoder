//! Variant 7: COLUMNAR — zero dispatch like `static`, but the loop nest is
//! transposed: one full monomorphic pass per column instead of one pass over
//! rows touching every builder. Same total work, same appends; the only
//! difference from `static` is memory access order — each pass streams one
//! field out of the row slice and writes one builder, so this isolates the
//! cache / prefetch effect of column-major vs row-major encoding.
//!   cargo run --release --bin columnar

use std::sync::Arc;

use super::*;
use arrow_encoder::arrow::array::{
    ArrayRef, BooleanBuilder, Float64Builder, Int32Builder, Int64Builder, StringBuilder,
};

pub fn run_numeric(rows: &[Row]) -> ArrayRef {
    let mut a = Int64Builder::with_capacity(rows.len());
    for r in rows {
        a.append_value(r.a);
    }
    let mut b = Float64Builder::with_capacity(rows.len());
    for r in rows {
        b.append_value(r.b);
    }
    let mut c = BooleanBuilder::with_capacity(rows.len());
    for r in rows {
        c.append_value(r.c);
    }
    let mut d = Int32Builder::with_capacity(rows.len());
    for r in rows {
        d.append_value(r.d);
    }
    let _a: ArrayRef = Arc::new(a.finish());
    let _b: ArrayRef = Arc::new(b.finish());
    let _c: ArrayRef = Arc::new(c.finish());
    Arc::new(d.finish())
}

pub fn run_mixed(rows: &[MixedRow]) -> ArrayRef {
    let mut a = Int64Builder::with_capacity(rows.len());
    for r in rows {
        a.append_value(r.a);
    }
    let mut s = StringBuilder::new();
    for r in rows {
        s.append_value(&r.s);
    }
    let mut d = Int32Builder::with_capacity(rows.len());
    for r in rows {
        d.append_option(r.d);
    }
    let _a: ArrayRef = Arc::new(a.finish());
    let _s: ArrayRef = Arc::new(s.finish());
    Arc::new(d.finish())
}

use arrow_encoder::arrow::array::{ListBuilder, StructBuilder};

pub fn run_nested(rows: &[NestedRow]) -> ArrayRef {
    let mut list = ListBuilder::new(Int64Builder::new());
    for r in rows {
        for &e in &r.list {
            list.values().append_value(e);
        }
        list.append(true);
    }
    let mut st = StructBuilder::from_fields(struct_fields(), rows.len());
    for r in rows {
        st.field_builder::<Int64Builder>(0).unwrap().append_value(r.sa);
        st.field_builder::<Float64Builder>(1).unwrap().append_value(r.sb);
        st.append(true);
    }
    let _list: ArrayRef = Arc::new(list.finish());
    Arc::new(st.finish())
}

use super::exp;
exp!(Numeric, "columnar", Row, None, run_numeric);
exp!(Mixed, "columnar", MixedRow, None, run_mixed);
exp!(Nested, "columnar", NestedRow, None, run_nested);
