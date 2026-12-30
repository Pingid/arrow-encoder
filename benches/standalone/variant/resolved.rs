//! Variant 5: RESOLVED FN-POINTER TABLE — a minimal reproduction of
//! `arrow_encoder`'s design: per-column dispatch fn-pointer resolved once, a
//! type-erased `AnyBuilder` enum, and two-phase staging through a type-erased
//! `AnyValue`. Unlike `staged_visitor`, the erased `AnyValue::Utf8(Box<str>)`
//! forces a per-cell string allocation — the price of erasing the native.
//!
//! NOTE: the real crate is slower still — its `AnyBuilder`/`AnyValue` carry ~35
//! variants (wider match tables) plus `Result<ControlFlow>`/`locate`/`Ctx`
//! plumbing this 3-4 variant repro omits.
//!   cargo run --release --bin resolved

use std::sync::Arc;

use super::*;
use arrow_encoder::arrow::array::{
    ArrayRef, BooleanBuilder, Float64Builder, Int32Builder, Int64Builder, StringBuilder,
};

enum AnyBuilder {
    I64(Int64Builder),
    F64(Float64Builder),
    Bool(BooleanBuilder),
    I32(Int32Builder),
}

#[derive(Clone, Copy)]
enum AnyValue {
    I64(i64),
    F64(f64),
    Bool(bool),
    I32(i32),
}

struct Slot {
    builder: AnyBuilder,
    staged: Option<AnyValue>,
    dispatch: fn(&Row, &mut Slot),
}

fn resolve(b: &AnyBuilder) -> fn(&Row, &mut Slot) {
    match b {
        AnyBuilder::I64(_) => |r, s| s.staged = Some(AnyValue::I64(r.a)),
        AnyBuilder::F64(_) => |r, s| s.staged = Some(AnyValue::F64(r.b)),
        AnyBuilder::Bool(_) => |r, s| s.staged = Some(AnyValue::Bool(r.c)),
        AnyBuilder::I32(_) => |r, s| s.staged = Some(AnyValue::I32(r.d)),
    }
}

fn commit(s: &mut Slot) {
    match (&mut s.builder, s.staged.take()) {
        (AnyBuilder::I64(b), Some(AnyValue::I64(v))) => b.append_value(v),
        (AnyBuilder::I64(b), None) => b.append_null(),
        (AnyBuilder::F64(b), Some(AnyValue::F64(v))) => b.append_value(v),
        (AnyBuilder::F64(b), None) => b.append_null(),
        (AnyBuilder::Bool(b), Some(AnyValue::Bool(v))) => b.append_value(v),
        (AnyBuilder::Bool(b), None) => b.append_null(),
        (AnyBuilder::I32(b), Some(AnyValue::I32(v))) => b.append_value(v),
        (AnyBuilder::I32(b), None) => b.append_null(),
        _ => unreachable!(),
    }
}

fn slot(builder: AnyBuilder) -> Slot {
    let dispatch = resolve(&builder);
    Slot {
        builder,
        staged: None,
        dispatch,
    }
}

pub fn run_numeric(rows: &[Row]) -> ArrayRef {
    let mut slots = vec![
        slot(AnyBuilder::I64(Int64Builder::with_capacity(rows.len()))),
        slot(AnyBuilder::F64(Float64Builder::with_capacity(rows.len()))),
        slot(AnyBuilder::Bool(BooleanBuilder::with_capacity(rows.len()))),
        slot(AnyBuilder::I32(Int32Builder::with_capacity(rows.len()))),
    ];
    for r in rows {
        for s in &mut slots {
            let f = s.dispatch;
            f(r, s);
        }
        for s in &mut slots {
            commit(s);
        }
    }
    let mut out: Option<ArrayRef> = None;
    for s in &mut slots {
        out = Some(match &mut s.builder {
            AnyBuilder::I64(b) => Arc::new(b.finish()),
            AnyBuilder::F64(b) => Arc::new(b.finish()),
            AnyBuilder::Bool(b) => Arc::new(b.finish()),
            AnyBuilder::I32(b) => Arc::new(b.finish()),
        });
    }
    out.unwrap()
}

enum MBuilder {
    I64(Int64Builder),
    Utf8(StringBuilder),
    I32(Int32Builder),
}

enum MValue {
    I64(i64),
    Utf8(Box<str>),
    I32(i32),
}

struct MSlot {
    builder: MBuilder,
    staged: Option<MValue>,
    dispatch: fn(&MixedRow, &mut MSlot),
}

fn resolve_mixed(b: &MBuilder) -> fn(&MixedRow, &mut MSlot) {
    match b {
        MBuilder::I64(_) => |r, s| s.staged = Some(MValue::I64(r.a)),
        MBuilder::Utf8(_) => |r, s| s.staged = Some(MValue::Utf8(r.s.as_str().into())),
        MBuilder::I32(_) => |r, s| s.staged = r.d.map(MValue::I32),
    }
}

fn commit_mixed(s: &mut MSlot) {
    match (&mut s.builder, s.staged.take()) {
        (MBuilder::I64(b), Some(MValue::I64(v))) => b.append_value(v),
        (MBuilder::I64(b), None) => b.append_null(),
        (MBuilder::Utf8(b), Some(MValue::Utf8(v))) => b.append_value(&v),
        (MBuilder::Utf8(b), None) => b.append_null(),
        (MBuilder::I32(b), Some(MValue::I32(v))) => b.append_value(v),
        (MBuilder::I32(b), None) => b.append_null(),
        _ => unreachable!(),
    }
}

fn mslot(builder: MBuilder) -> MSlot {
    let dispatch = resolve_mixed(&builder);
    MSlot {
        builder,
        staged: None,
        dispatch,
    }
}

pub fn run_mixed(rows: &[MixedRow]) -> ArrayRef {
    let mut slots = vec![
        mslot(MBuilder::I64(Int64Builder::with_capacity(rows.len()))),
        mslot(MBuilder::Utf8(StringBuilder::new())),
        mslot(MBuilder::I32(Int32Builder::with_capacity(rows.len()))),
    ];
    for r in rows {
        for s in &mut slots {
            let f = s.dispatch;
            f(r, s);
        }
        for s in &mut slots {
            commit_mixed(s);
        }
    }
    let mut out: Option<ArrayRef> = None;
    for s in &mut slots {
        out = Some(match &mut s.builder {
            MBuilder::I64(b) => Arc::new(b.finish()),
            MBuilder::Utf8(b) => Arc::new(b.finish()),
            MBuilder::I32(b) => Arc::new(b.finish()),
        });
    }
    out.unwrap()
}

use arrow_encoder::arrow::array::{ListBuilder, StructBuilder};

enum NBuilder {
    List(ListBuilder<Int64Builder>),
    Struct(StructBuilder),
}

// Recursive, type-erased staged value — as the crate erases nested natives into
// `AnyValue::List(Vec<Option<AnyValue>>)`, allocating a Vec and boxing each
// child per cell.
enum NValue {
    I64(i64),
    F64(f64),
    List(Vec<Option<NValue>>),
    Struct(Vec<Option<NValue>>),
}

struct NSlot {
    builder: NBuilder,
    staged: Option<NValue>,
    dispatch: fn(&NestedRow, &mut NSlot),
}

fn resolve_nested(b: &NBuilder) -> fn(&NestedRow, &mut NSlot) {
    match b {
        NBuilder::List(_) => |r, s| {
            s.staged = Some(NValue::List(r.list.iter().map(|&e| Some(NValue::I64(e))).collect()))
        },
        NBuilder::Struct(_) => |r, s| {
            s.staged = Some(NValue::Struct(vec![
                Some(NValue::I64(r.sa)),
                Some(NValue::F64(r.sb)),
            ]))
        },
    }
}

fn commit_nested(s: &mut NSlot) {
    match (&mut s.builder, s.staged.take()) {
        (NBuilder::List(lb), Some(NValue::List(elems))) => {
            for e in elems {
                match e {
                    Some(NValue::I64(v)) => lb.values().append_value(v),
                    None => lb.values().append_null(),
                    _ => unreachable!(),
                }
            }
            lb.append(true);
        }
        (NBuilder::Struct(sb), Some(NValue::Struct(fields))) => {
            if let Some(Some(NValue::I64(v))) = fields.first() {
                sb.field_builder::<Int64Builder>(0).unwrap().append_value(*v);
            }
            if let Some(Some(NValue::F64(v))) = fields.get(1) {
                sb.field_builder::<Float64Builder>(1).unwrap().append_value(*v);
            }
            sb.append(true);
        }
        _ => unreachable!(),
    }
}

fn nslot(builder: NBuilder) -> NSlot {
    let dispatch = resolve_nested(&builder);
    NSlot { builder, staged: None, dispatch }
}

pub fn run_nested(rows: &[NestedRow]) -> ArrayRef {
    let mut slots = vec![
        nslot(NBuilder::List(ListBuilder::new(Int64Builder::new()))),
        nslot(NBuilder::Struct(StructBuilder::from_fields(struct_fields(), rows.len()))),
    ];
    for r in rows {
        for s in &mut slots {
            let f = s.dispatch;
            f(r, s);
        }
        for s in &mut slots {
            commit_nested(s);
        }
    }
    let mut out: Option<ArrayRef> = None;
    for s in &mut slots {
        out = Some(match &mut s.builder {
            NBuilder::List(lb) => Arc::new(lb.finish()),
            NBuilder::Struct(sb) => Arc::new(sb.finish()),
        });
    }
    out.unwrap()
}

use super::exp;
exp!(Numeric, "resolved", Row, Some(Category::StageCommit), run_numeric);
exp!(Mixed, "resolved", MixedRow, Some(Category::StageCommit), run_mixed);
exp!(Nested, "resolved", NestedRow, Some(Category::StageCommit), run_nested);
