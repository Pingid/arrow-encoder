//! Variant 3: DYNAMIC DISPATCH — `Vec<Box<dyn ColEnc>>`, one virtual call per
//! cell, direct append.
//!   cargo run --release --bin dyndispatch

use std::sync::Arc;

use super::*;
use arrow_encoder::arrow::array::{
    ArrayRef, BooleanBuilder, Float64Builder, Int32Builder, Int64Builder, StringBuilder,
};

trait ColEnc {
    fn append(&mut self, r: &Row);
    fn finish(&mut self) -> ArrayRef;
}
struct I64Col(Int64Builder);
struct F64Col(Float64Builder);
struct BoolCol(BooleanBuilder);
struct I32Col(Int32Builder);
impl ColEnc for I64Col {
    fn append(&mut self, r: &Row) {
        self.0.append_value(r.a)
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
}
impl ColEnc for F64Col {
    fn append(&mut self, r: &Row) {
        self.0.append_value(r.b)
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
}
impl ColEnc for BoolCol {
    fn append(&mut self, r: &Row) {
        self.0.append_value(r.c)
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
}
impl ColEnc for I32Col {
    fn append(&mut self, r: &Row) {
        self.0.append_value(r.d)
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
}

pub fn run_numeric(rows: &[Row]) -> ArrayRef {
    let mut cols: Vec<Box<dyn ColEnc>> = vec![
        Box::new(I64Col(Int64Builder::with_capacity(rows.len()))),
        Box::new(F64Col(Float64Builder::with_capacity(rows.len()))),
        Box::new(BoolCol(BooleanBuilder::with_capacity(rows.len()))),
        Box::new(I32Col(Int32Builder::with_capacity(rows.len()))),
    ];
    for r in rows {
        for c in &mut cols {
            c.append(r);
        }
    }
    let mut out: Option<ArrayRef> = None;
    for c in &mut cols {
        out = Some(c.finish());
    }
    out.unwrap()
}

trait MColEnc {
    fn append(&mut self, r: &MixedRow);
    fn finish(&mut self) -> ArrayRef;
}
struct MI64(Int64Builder);
struct MUtf8(StringBuilder);
struct MI32(Int32Builder);
impl MColEnc for MI64 {
    fn append(&mut self, r: &MixedRow) {
        self.0.append_value(r.a)
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
}
impl MColEnc for MUtf8 {
    fn append(&mut self, r: &MixedRow) {
        self.0.append_value(&r.s)
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
}
impl MColEnc for MI32 {
    fn append(&mut self, r: &MixedRow) {
        self.0.append_option(r.d)
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
}

pub fn run_mixed(rows: &[MixedRow]) -> ArrayRef {
    let mut cols: Vec<Box<dyn MColEnc>> = vec![
        Box::new(MI64(Int64Builder::with_capacity(rows.len()))),
        Box::new(MUtf8(StringBuilder::new())),
        Box::new(MI32(Int32Builder::with_capacity(rows.len()))),
    ];
    for r in rows {
        for c in &mut cols {
            c.append(r);
        }
    }
    let mut out: Option<ArrayRef> = None;
    for c in &mut cols {
        out = Some(c.finish());
    }
    out.unwrap()
}

use arrow_encoder::arrow::array::{ListBuilder, StructBuilder};

trait NColEnc {
    fn append(&mut self, r: &NestedRow);
    fn finish(&mut self) -> ArrayRef;
}
struct NList(ListBuilder<Int64Builder>);
struct NStruct(StructBuilder);
impl NColEnc for NList {
    fn append(&mut self, r: &NestedRow) {
        for &e in &r.list {
            self.0.values().append_value(e);
        }
        self.0.append(true);
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
}
impl NColEnc for NStruct {
    fn append(&mut self, r: &NestedRow) {
        self.0.field_builder::<Int64Builder>(0).unwrap().append_value(r.sa);
        self.0.field_builder::<Float64Builder>(1).unwrap().append_value(r.sb);
        self.0.append(true);
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.0.finish())
    }
}

pub fn run_nested(rows: &[NestedRow]) -> ArrayRef {
    let mut cols: Vec<Box<dyn NColEnc>> = vec![
        Box::new(NList(ListBuilder::new(Int64Builder::new()))),
        Box::new(NStruct(StructBuilder::from_fields(struct_fields(), rows.len()))),
    ];
    for r in rows {
        for c in &mut cols {
            c.append(r);
        }
    }
    let mut out: Option<ArrayRef> = None;
    for c in &mut cols {
        out = Some(c.finish());
    }
    out.unwrap()
}

use super::exp;
exp!(Numeric, "dyndispatch", Row, None, run_numeric);
exp!(Mixed, "dyndispatch", MixedRow, None, run_mixed);
exp!(Nested, "dyndispatch", NestedRow, None, run_nested);
