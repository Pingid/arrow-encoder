//! Variant 6: STATIC DISPATCH — named concrete builders, row-major, zero
//! runtime dispatch. No enum `match`, no vtable, no fn-pointer: the schema is
//! known at compile time so every append monomorphizes to a direct call. This
//! is the row-major floor — the hand-written code every dispatched design is
//! ultimately paying an abstraction tax against.
//!   cargo run --release --bin staticdispatch

use std::sync::Arc;

use super::*;
use arrow_encoder::arrow::array::{
    ArrayRef, BooleanBuilder, Float64Builder, Int32Builder, Int64Builder, StringBuilder,
};

pub fn run_numeric(rows: &[Row]) -> ArrayRef {
    let mut a = Int64Builder::with_capacity(rows.len());
    let mut b = Float64Builder::with_capacity(rows.len());
    let mut c = BooleanBuilder::with_capacity(rows.len());
    let mut d = Int32Builder::with_capacity(rows.len());
    for r in rows {
        a.append_value(r.a);
        b.append_value(r.b);
        c.append_value(r.c);
        d.append_value(r.d);
    }
    let _a: ArrayRef = Arc::new(a.finish());
    let _b: ArrayRef = Arc::new(b.finish());
    let _c: ArrayRef = Arc::new(c.finish());
    Arc::new(d.finish())
}

pub fn run_mixed(rows: &[MixedRow]) -> ArrayRef {
    let mut a = Int64Builder::with_capacity(rows.len());
    let mut s = StringBuilder::new();
    let mut d = Int32Builder::with_capacity(rows.len());
    for r in rows {
        a.append_value(r.a);
        s.append_value(&r.s);
        d.append_option(r.d);
    }
    let _a: ArrayRef = Arc::new(a.finish());
    let _s: ArrayRef = Arc::new(s.finish());
    Arc::new(d.finish())
}

use arrow_encoder::arrow::array::{ListBuilder, StructBuilder};

pub fn run_nested(rows: &[NestedRow]) -> ArrayRef {
    let mut list = ListBuilder::new(Int64Builder::new());
    let mut st = StructBuilder::from_fields(struct_fields(), rows.len());
    for r in rows {
        for &e in &r.list {
            list.values().append_value(e);
        }
        list.append(true);
        st.field_builder::<Int64Builder>(0).unwrap().append_value(r.sa);
        st.field_builder::<Float64Builder>(1).unwrap().append_value(r.sb);
        st.append(true);
    }
    let _list: ArrayRef = Arc::new(list.finish());
    Arc::new(st.finish())
}

use super::exp;
exp!(Numeric, "static", Row, None, run_numeric);
exp!(Mixed, "static", MixedRow, None, run_mixed);
exp!(Nested, "static", NestedRow, None, run_nested);
