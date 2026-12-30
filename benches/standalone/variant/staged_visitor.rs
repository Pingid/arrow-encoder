//! Variant 2: STAGED VISITOR — enum `match` + two-phase `Option` staging
//! (stage every column, commit in a second pass). Isolates the staging cost of
//! the no-ragged-columns guarantee from any fn-pointer indirection. Strings are
//! staged by reference, so no allocation (contrast `resolved`).
//!   cargo run --release --bin staged_visitor

use std::sync::Arc;

use super::*;
use arrow_encoder::arrow::array::{
    ArrayRef, BooleanBuilder, Float64Builder, Int32Builder, Int64Builder, StringBuilder,
};

enum Col {
    I64(Int64Builder, Option<i64>),
    F64(Float64Builder, Option<f64>),
    Bool(BooleanBuilder, Option<bool>),
    I32(Int32Builder, Option<i32>),
}

pub fn run_numeric(rows: &[Row]) -> ArrayRef {
    let mut cols = vec![
        Col::I64(Int64Builder::with_capacity(rows.len()), None),
        Col::F64(Float64Builder::with_capacity(rows.len()), None),
        Col::Bool(BooleanBuilder::with_capacity(rows.len()), None),
        Col::I32(Int32Builder::with_capacity(rows.len()), None),
    ];
    for r in rows {
        for col in &mut cols {
            match col {
                Col::I64(_, s) => *s = Some(r.a),
                Col::F64(_, s) => *s = Some(r.b),
                Col::Bool(_, s) => *s = Some(r.c),
                Col::I32(_, s) => *s = Some(r.d),
            }
        }
        for col in &mut cols {
            match col {
                Col::I64(b, s) => match s.take() {
                    Some(v) => b.append_value(v),
                    None => b.append_null(),
                },
                Col::F64(b, s) => match s.take() {
                    Some(v) => b.append_value(v),
                    None => b.append_null(),
                },
                Col::Bool(b, s) => match s.take() {
                    Some(v) => b.append_value(v),
                    None => b.append_null(),
                },
                Col::I32(b, s) => match s.take() {
                    Some(v) => b.append_value(v),
                    None => b.append_null(),
                },
            }
        }
    }
    let mut out: Option<ArrayRef> = None;
    for col in &mut cols {
        out = Some(match col {
            Col::I64(b, _) => Arc::new(b.finish()),
            Col::F64(b, _) => Arc::new(b.finish()),
            Col::Bool(b, _) => Arc::new(b.finish()),
            Col::I32(b, _) => Arc::new(b.finish()),
        });
    }
    out.unwrap()
}

enum MCol<'a> {
    I64(Int64Builder, Option<i64>),
    Utf8(StringBuilder, Option<&'a str>),
    I32(Int32Builder, Option<i32>),
}

pub fn run_mixed(rows: &[MixedRow]) -> ArrayRef {
    let mut cols = vec![
        MCol::I64(Int64Builder::with_capacity(rows.len()), None),
        MCol::Utf8(StringBuilder::new(), None),
        MCol::I32(Int32Builder::with_capacity(rows.len()), None),
    ];
    for r in rows {
        for col in &mut cols {
            match col {
                MCol::I64(_, s) => *s = Some(r.a),
                MCol::Utf8(_, s) => *s = Some(r.s.as_str()),
                MCol::I32(_, s) => *s = r.d,
            }
        }
        for col in &mut cols {
            match col {
                MCol::I64(b, s) => match s.take() {
                    Some(v) => b.append_value(v),
                    None => b.append_null(),
                },
                MCol::Utf8(b, s) => match s.take() {
                    Some(v) => b.append_value(v),
                    None => b.append_null(),
                },
                MCol::I32(b, s) => match s.take() {
                    Some(v) => b.append_value(v),
                    None => b.append_null(),
                },
            }
        }
    }
    let mut out: Option<ArrayRef> = None;
    for col in &mut cols {
        out = Some(match col {
            MCol::I64(b, _) => Arc::new(b.finish()),
            MCol::Utf8(b, _) => Arc::new(b.finish()),
            MCol::I32(b, _) => Arc::new(b.finish()),
        });
    }
    out.unwrap()
}

use arrow_encoder::arrow::array::{ListBuilder, StructBuilder};

enum NCol<'a> {
    List(ListBuilder<Int64Builder>, Option<&'a [i64]>),
    Struct(StructBuilder, Option<(i64, f64)>),
}

pub fn run_nested(rows: &[NestedRow]) -> ArrayRef {
    let mut cols = vec![
        NCol::List(ListBuilder::new(Int64Builder::new()), None),
        NCol::Struct(StructBuilder::from_fields(struct_fields(), rows.len()), None),
    ];
    for r in rows {
        for col in &mut cols {
            match col {
                NCol::List(_, s) => *s = Some(&r.list),
                NCol::Struct(_, s) => *s = Some((r.sa, r.sb)),
            }
        }
        for col in &mut cols {
            match col {
                NCol::List(lb, s) => {
                    if let Some(es) = s.take() {
                        for &e in es {
                            lb.values().append_value(e);
                        }
                        lb.append(true);
                    }
                }
                NCol::Struct(sb, s) => {
                    if let Some((a, b)) = s.take() {
                        sb.field_builder::<Int64Builder>(0).unwrap().append_value(a);
                        sb.field_builder::<Float64Builder>(1).unwrap().append_value(b);
                        sb.append(true);
                    }
                }
            }
        }
    }
    let mut out: Option<ArrayRef> = None;
    for col in &mut cols {
        out = Some(match col {
            NCol::List(lb, _) => Arc::new(lb.finish()),
            NCol::Struct(sb, _) => Arc::new(sb.finish()),
        });
    }
    out.unwrap()
}

use super::exp;
exp!(Numeric, "staged-visitor", Row, Some(Category::StageCommit), run_numeric);
exp!(Mixed, "staged-visitor", MixedRow, Some(Category::StageCommit), run_mixed);
exp!(Nested, "staged-visitor", NestedRow, Some(Category::StageCommit), run_nested);
