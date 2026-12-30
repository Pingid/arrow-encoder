//! Variant 4: DOWNCAST — `Vec<Box<dyn ArrayBuilder>>`, `downcast_mut` to the
//! concrete builder per cell (the arrow-idiomatic naive approach).
//!   cargo run --release --bin downcast

use arrow_encoder::arrow::array::{
    ArrayBuilder, ArrayRef, BooleanBuilder, Float64Builder, Int32Builder, Int64Builder,
    StringBuilder,
};

use super::*;

pub fn run_numeric(rows: &[Row]) -> ArrayRef {
    let mut cols: Vec<Box<dyn ArrayBuilder>> = vec![
        Box::new(Int64Builder::with_capacity(rows.len())),
        Box::new(Float64Builder::with_capacity(rows.len())),
        Box::new(BooleanBuilder::with_capacity(rows.len())),
        Box::new(Int32Builder::with_capacity(rows.len())),
    ];
    for r in rows {
        cols[0]
            .as_any_mut()
            .downcast_mut::<Int64Builder>()
            .unwrap()
            .append_value(r.a);
        cols[1]
            .as_any_mut()
            .downcast_mut::<Float64Builder>()
            .unwrap()
            .append_value(r.b);
        cols[2]
            .as_any_mut()
            .downcast_mut::<BooleanBuilder>()
            .unwrap()
            .append_value(r.c);
        cols[3]
            .as_any_mut()
            .downcast_mut::<Int32Builder>()
            .unwrap()
            .append_value(r.d);
    }
    let mut out: Option<ArrayRef> = None;
    for c in &mut cols {
        out = Some(ArrayBuilder::finish(&mut **c));
    }
    out.unwrap()
}

pub fn run_mixed(rows: &[MixedRow]) -> ArrayRef {
    let mut cols: Vec<Box<dyn ArrayBuilder>> = vec![
        Box::new(Int64Builder::with_capacity(rows.len())),
        Box::new(StringBuilder::new()),
        Box::new(Int32Builder::with_capacity(rows.len())),
    ];
    for r in rows {
        cols[0]
            .as_any_mut()
            .downcast_mut::<Int64Builder>()
            .unwrap()
            .append_value(r.a);
        cols[1]
            .as_any_mut()
            .downcast_mut::<StringBuilder>()
            .unwrap()
            .append_value(&r.s);
        cols[2]
            .as_any_mut()
            .downcast_mut::<Int32Builder>()
            .unwrap()
            .append_option(r.d);
    }
    let mut out: Option<ArrayRef> = None;
    for c in &mut cols {
        out = Some(ArrayBuilder::finish(&mut **c));
    }
    out.unwrap()
}

use arrow_encoder::arrow::array::{ListBuilder, StructBuilder};

pub fn run_nested(rows: &[NestedRow]) -> ArrayRef {
    let mut cols: Vec<Box<dyn ArrayBuilder>> = vec![
        Box::new(ListBuilder::new(Int64Builder::new())),
        Box::new(StructBuilder::from_fields(struct_fields(), rows.len())),
    ];
    for r in rows {
        {
            let lb = cols[0]
                .as_any_mut()
                .downcast_mut::<ListBuilder<Int64Builder>>()
                .unwrap();
            for &e in &r.list {
                lb.values().append_value(e);
            }
            lb.append(true);
        }
        {
            let sb = cols[1].as_any_mut().downcast_mut::<StructBuilder>().unwrap();
            sb.field_builder::<Int64Builder>(0).unwrap().append_value(r.sa);
            sb.field_builder::<Float64Builder>(1).unwrap().append_value(r.sb);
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
exp!(Numeric, "downcast", Row, None, run_numeric);
exp!(Mixed, "downcast", MixedRow, None, run_mixed);
exp!(Nested, "downcast", NestedRow, None, run_nested);
