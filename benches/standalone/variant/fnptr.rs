//! Variant 8: FN-POINTER DIRECT — like `resolved`, each column resolves its
//! dispatch to a `fn` pointer once up front (a jump the compiler can't inline
//! at the call site). But unlike `resolved` there is no two-phase staging: the
//! fn extracts the field and appends it to the builder in a single pass, with
//! no type-erased `AnyValue` and no per-cell allocation. Diffing this against
//! `resolved` isolates the fn-pointer indirection from the erased-staging cost.
//!   cargo run --release --bin fnptr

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

struct Slot {
    builder: AnyBuilder,
    append: fn(&Row, &mut AnyBuilder),
}

fn resolve(b: &AnyBuilder) -> fn(&Row, &mut AnyBuilder) {
    match b {
        AnyBuilder::I64(_) => |r, b| match b {
            AnyBuilder::I64(b) => b.append_value(r.a),
            _ => unreachable!(),
        },
        AnyBuilder::F64(_) => |r, b| match b {
            AnyBuilder::F64(b) => b.append_value(r.b),
            _ => unreachable!(),
        },
        AnyBuilder::Bool(_) => |r, b| match b {
            AnyBuilder::Bool(b) => b.append_value(r.c),
            _ => unreachable!(),
        },
        AnyBuilder::I32(_) => |r, b| match b {
            AnyBuilder::I32(b) => b.append_value(r.d),
            _ => unreachable!(),
        },
    }
}

fn slot(builder: AnyBuilder) -> Slot {
    let append = resolve(&builder);
    Slot { builder, append }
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
            (s.append)(r, &mut s.builder);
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

struct MSlot {
    builder: MBuilder,
    append: fn(&MixedRow, &mut MBuilder),
}

fn resolve_mixed(b: &MBuilder) -> fn(&MixedRow, &mut MBuilder) {
    match b {
        MBuilder::I64(_) => |r, b| match b {
            MBuilder::I64(b) => b.append_value(r.a),
            _ => unreachable!(),
        },
        MBuilder::Utf8(_) => |r, b| match b {
            MBuilder::Utf8(b) => b.append_value(&r.s),
            _ => unreachable!(),
        },
        MBuilder::I32(_) => |r, b| match b {
            MBuilder::I32(b) => b.append_option(r.d),
            _ => unreachable!(),
        },
    }
}

fn mslot(builder: MBuilder) -> MSlot {
    let append = resolve_mixed(&builder);
    MSlot { builder, append }
}

pub fn run_mixed(rows: &[MixedRow]) -> ArrayRef {
    let mut slots = vec![
        mslot(MBuilder::I64(Int64Builder::with_capacity(rows.len()))),
        mslot(MBuilder::Utf8(StringBuilder::new())),
        mslot(MBuilder::I32(Int32Builder::with_capacity(rows.len()))),
    ];
    for r in rows {
        for s in &mut slots {
            (s.append)(r, &mut s.builder);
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

struct NSlot {
    builder: NBuilder,
    append: fn(&NestedRow, &mut NBuilder),
}

fn resolve_nested(b: &NBuilder) -> fn(&NestedRow, &mut NBuilder) {
    match b {
        NBuilder::List(_) => |r, b| match b {
            NBuilder::List(lb) => {
                for &e in &r.list {
                    lb.values().append_value(e);
                }
                lb.append(true);
            }
            _ => unreachable!(),
        },
        NBuilder::Struct(_) => |r, b| match b {
            NBuilder::Struct(sb) => {
                sb.field_builder::<Int64Builder>(0).unwrap().append_value(r.sa);
                sb.field_builder::<Float64Builder>(1).unwrap().append_value(r.sb);
                sb.append(true);
            }
            _ => unreachable!(),
        },
    }
}

fn nslot(builder: NBuilder) -> NSlot {
    let append = resolve_nested(&builder);
    NSlot { builder, append }
}

pub fn run_nested(rows: &[NestedRow]) -> ArrayRef {
    let mut slots = vec![
        nslot(NBuilder::List(ListBuilder::new(Int64Builder::new()))),
        nslot(NBuilder::Struct(StructBuilder::from_fields(struct_fields(), rows.len()))),
    ];
    for r in rows {
        for s in &mut slots {
            (s.append)(r, &mut s.builder);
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
exp!(Numeric, "fnptr", Row, None, run_numeric);
exp!(Mixed, "fnptr", MixedRow, None, run_mixed);
exp!(Nested, "fnptr", NestedRow, None, run_nested);
