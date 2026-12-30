//! Variant 1: VISITOR — per-cell `match` on a builder enum, direct append.
//!   cargo run --release --bin visitor

use std::sync::Arc;

use super::*;
use arrow_encoder::arrow::array::{
    ArrayRef, BooleanBuilder, Float64Builder, Int32Builder, Int64Builder, StringBuilder,
};

enum Col {
    I64(Int64Builder),
    F64(Float64Builder),
    Bool(BooleanBuilder),
    I32(Int32Builder),
}

pub fn run_numeric(rows: &[Row]) -> ArrayRef {
    let mut cols = vec![
        Col::I64(Int64Builder::with_capacity(rows.len())),
        Col::F64(Float64Builder::with_capacity(rows.len())),
        Col::Bool(BooleanBuilder::with_capacity(rows.len())),
        Col::I32(Int32Builder::with_capacity(rows.len())),
    ];
    for r in rows {
        for col in &mut cols {
            match col {
                Col::I64(b) => b.append_value(r.a),
                Col::F64(b) => b.append_value(r.b),
                Col::Bool(b) => b.append_value(r.c),
                Col::I32(b) => b.append_value(r.d),
            }
        }
    }
    let mut out: Option<ArrayRef> = None;
    for col in &mut cols {
        out = Some(match col {
            Col::I64(b) => Arc::new(b.finish()),
            Col::F64(b) => Arc::new(b.finish()),
            Col::Bool(b) => Arc::new(b.finish()),
            Col::I32(b) => Arc::new(b.finish()),
        });
    }
    out.unwrap()
}

enum MCol {
    I64(Int64Builder),
    Utf8(StringBuilder),
    I32(Int32Builder),
}

pub fn run_mixed(rows: &[MixedRow]) -> ArrayRef {
    let mut cols = vec![
        MCol::I64(Int64Builder::with_capacity(rows.len())),
        MCol::Utf8(StringBuilder::new()),
        MCol::I32(Int32Builder::with_capacity(rows.len())),
    ];
    for r in rows {
        for col in &mut cols {
            match col {
                MCol::I64(b) => b.append_value(r.a),
                MCol::Utf8(b) => b.append_value(&r.s),
                MCol::I32(b) => b.append_option(r.d),
            }
        }
    }
    let mut out: Option<ArrayRef> = None;
    for col in &mut cols {
        out = Some(match col {
            MCol::I64(b) => Arc::new(b.finish()),
            MCol::Utf8(b) => Arc::new(b.finish()),
            MCol::I32(b) => Arc::new(b.finish()),
        });
    }
    out.unwrap()
}

use arrow_encoder::arrow::array::{ListBuilder, StructBuilder};

enum NCol {
    List(ListBuilder<Int64Builder>),
    Struct(StructBuilder),
}

pub fn run_nested(rows: &[NestedRow]) -> ArrayRef {
    let mut cols = vec![
        NCol::List(ListBuilder::new(Int64Builder::new())),
        NCol::Struct(StructBuilder::from_fields(struct_fields(), rows.len())),
    ];
    for r in rows {
        for col in &mut cols {
            match col {
                NCol::List(lb) => {
                    for &e in &r.list {
                        lb.values().append_value(e);
                    }
                    lb.append(true);
                }
                NCol::Struct(sb) => {
                    sb.field_builder::<Int64Builder>(0).unwrap().append_value(r.sa);
                    sb.field_builder::<Float64Builder>(1).unwrap().append_value(r.sb);
                    sb.append(true);
                }
            }
        }
    }
    let mut out: Option<ArrayRef> = None;
    for col in &mut cols {
        out = Some(match col {
            NCol::List(lb) => Arc::new(lb.finish()),
            NCol::Struct(sb) => Arc::new(sb.finish()),
        });
    }
    out.unwrap()
}

use super::exp;
exp!(Numeric, "visitor", Row, None, run_numeric);
exp!(Mixed, "visitor", MixedRow, None, run_mixed);
exp!(Nested, "visitor", NestedRow, None, run_nested);
