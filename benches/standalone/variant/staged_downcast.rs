//! Variant 10: STAGED DOWNCAST — the two-phase counterpart of `downcast`.
//! Builders stay type-erased as `Box<dyn ArrayBuilder>`; the first pass stages
//! each cell into a typed side value (strings by reference, so no allocation —
//! contrast `resolved`), and the second pass commits it by `downcast_mut` to
//! the concrete builder. Diffing this against `staged-visitor` isolates what
//! the `downcast_mut` on the commit pass costs versus an enum `match`, inside a
//! full two-phase encoder (the isolated-`commit` workload measures the same
//! append dispatch with nothing staged).
//!   cargo run --release --bin staged_downcast

use arrow_encoder::arrow::array::{
    ArrayBuilder, ArrayRef, BooleanBuilder, Float64Builder, Int32Builder, Int64Builder,
    StringBuilder,
};

use super::*;

enum V {
    I64(i64),
    F64(f64),
    Bool(bool),
    I32(i32),
}

pub fn run_numeric(rows: &[Row]) -> ArrayRef {
    let mut cols: Vec<Box<dyn ArrayBuilder>> = vec![
        Box::new(Int64Builder::with_capacity(rows.len())),
        Box::new(Float64Builder::with_capacity(rows.len())),
        Box::new(BooleanBuilder::with_capacity(rows.len())),
        Box::new(Int32Builder::with_capacity(rows.len())),
    ];
    let mut staged: [Option<V>; 4] = [None, None, None, None];
    for r in rows {
        staged[0] = Some(V::I64(r.a));
        staged[1] = Some(V::F64(r.b));
        staged[2] = Some(V::Bool(r.c));
        staged[3] = Some(V::I32(r.d));

        let b0 = cols[0].as_any_mut().downcast_mut::<Int64Builder>().unwrap();
        match staged[0].take() {
            Some(V::I64(v)) => b0.append_value(v),
            _ => b0.append_null(),
        }
        let b1 = cols[1].as_any_mut().downcast_mut::<Float64Builder>().unwrap();
        match staged[1].take() {
            Some(V::F64(v)) => b1.append_value(v),
            _ => b1.append_null(),
        }
        let b2 = cols[2].as_any_mut().downcast_mut::<BooleanBuilder>().unwrap();
        match staged[2].take() {
            Some(V::Bool(v)) => b2.append_value(v),
            _ => b2.append_null(),
        }
        let b3 = cols[3].as_any_mut().downcast_mut::<Int32Builder>().unwrap();
        match staged[3].take() {
            Some(V::I32(v)) => b3.append_value(v),
            _ => b3.append_null(),
        }
    }
    let mut out: Option<ArrayRef> = None;
    for c in &mut cols {
        out = Some(ArrayBuilder::finish(&mut **c));
    }
    out.unwrap()
}

enum MV<'a> {
    I64(i64),
    Utf8(&'a str),
    I32(i32),
}

pub fn run_mixed(rows: &[MixedRow]) -> ArrayRef {
    let mut cols: Vec<Box<dyn ArrayBuilder>> = vec![
        Box::new(Int64Builder::with_capacity(rows.len())),
        Box::new(StringBuilder::new()),
        Box::new(Int32Builder::with_capacity(rows.len())),
    ];
    let mut staged: [Option<MV>; 3] = [None, None, None];
    for r in rows {
        staged[0] = Some(MV::I64(r.a));
        staged[1] = Some(MV::Utf8(r.s.as_str()));
        staged[2] = r.d.map(MV::I32);

        let b0 = cols[0].as_any_mut().downcast_mut::<Int64Builder>().unwrap();
        match staged[0].take() {
            Some(MV::I64(v)) => b0.append_value(v),
            _ => b0.append_null(),
        }
        let b1 = cols[1].as_any_mut().downcast_mut::<StringBuilder>().unwrap();
        match staged[1].take() {
            Some(MV::Utf8(v)) => b1.append_value(v),
            _ => b1.append_null(),
        }
        let b2 = cols[2].as_any_mut().downcast_mut::<Int32Builder>().unwrap();
        match staged[2].take() {
            Some(MV::I32(v)) => b2.append_value(v),
            _ => b2.append_null(),
        }
    }
    let mut out: Option<ArrayRef> = None;
    for c in &mut cols {
        out = Some(ArrayBuilder::finish(&mut **c));
    }
    out.unwrap()
}

use arrow_encoder::arrow::array::{ListBuilder, StructBuilder};

enum NV<'a> {
    List(&'a [i64]),
    Struct(i64, f64),
}

pub fn run_nested(rows: &[NestedRow]) -> ArrayRef {
    let mut cols: Vec<Box<dyn ArrayBuilder>> = vec![
        Box::new(ListBuilder::new(Int64Builder::new())),
        Box::new(StructBuilder::from_fields(struct_fields(), rows.len())),
    ];
    let mut staged: [Option<NV>; 2] = [None, None];
    for r in rows {
        staged[0] = Some(NV::List(&r.list));
        staged[1] = Some(NV::Struct(r.sa, r.sb));

        let lb = cols[0]
            .as_any_mut()
            .downcast_mut::<ListBuilder<Int64Builder>>()
            .unwrap();
        if let Some(NV::List(es)) = staged[0].take() {
            for &e in es {
                lb.values().append_value(e);
            }
            lb.append(true);
        }
        let sb = cols[1].as_any_mut().downcast_mut::<StructBuilder>().unwrap();
        if let Some(NV::Struct(a, b)) = staged[1].take() {
            sb.field_builder::<Int64Builder>(0).unwrap().append_value(a);
            sb.field_builder::<Float64Builder>(1).unwrap().append_value(b);
            sb.append(true);
        }
    }
    let mut out: Option<ArrayRef> = None;
    for c in &mut cols {
        out = Some(ArrayBuilder::finish(&mut **c));
    }
    out.unwrap()
}

use super::exp;
exp!(Numeric, "staged-downcast", Row, Some(Category::StageCommit), run_numeric);
exp!(Mixed, "staged-downcast", MixedRow, Some(Category::StageCommit), run_mixed);
exp!(Nested, "staged-downcast", NestedRow, Some(Category::StageCommit), run_nested);
