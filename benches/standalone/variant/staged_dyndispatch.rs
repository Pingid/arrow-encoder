//! Variant 9: STAGED DYN-DISPATCH — the two-phase counterpart of
//! `dyndispatch`. Each column is a `Box<dyn ColEnc>` that stages its cell into
//! its own typed `Option` on the first pass and appends it on the second, so
//! every cell pays two virtual calls (stage + commit) instead of one. Staging
//! is typed and strings are held by reference, so — unlike `resolved` — there
//! is no per-cell allocation; the only cost over `staged-visitor` is trading
//! the enum `match` for a vtable jump.
//!   cargo run --release --bin staged_dyndispatch

use std::sync::Arc;

use super::*;
use arrow_encoder::arrow::array::{
    ArrayRef, BooleanBuilder, Float64Builder, Int32Builder, Int64Builder, StringBuilder,
};

trait ColEnc {
    fn stage(&mut self, r: &Row);
    fn commit(&mut self);
    fn finish(&mut self) -> ArrayRef;
}
struct I64Col {
    b: Int64Builder,
    s: Option<i64>,
}
struct F64Col {
    b: Float64Builder,
    s: Option<f64>,
}
struct BoolCol {
    b: BooleanBuilder,
    s: Option<bool>,
}
struct I32Col {
    b: Int32Builder,
    s: Option<i32>,
}
impl ColEnc for I64Col {
    fn stage(&mut self, r: &Row) {
        self.s = Some(r.a);
    }
    fn commit(&mut self) {
        match self.s.take() {
            Some(v) => self.b.append_value(v),
            None => self.b.append_null(),
        }
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.b.finish())
    }
}
impl ColEnc for F64Col {
    fn stage(&mut self, r: &Row) {
        self.s = Some(r.b);
    }
    fn commit(&mut self) {
        match self.s.take() {
            Some(v) => self.b.append_value(v),
            None => self.b.append_null(),
        }
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.b.finish())
    }
}
impl ColEnc for BoolCol {
    fn stage(&mut self, r: &Row) {
        self.s = Some(r.c);
    }
    fn commit(&mut self) {
        match self.s.take() {
            Some(v) => self.b.append_value(v),
            None => self.b.append_null(),
        }
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.b.finish())
    }
}
impl ColEnc for I32Col {
    fn stage(&mut self, r: &Row) {
        self.s = Some(r.d);
    }
    fn commit(&mut self) {
        match self.s.take() {
            Some(v) => self.b.append_value(v),
            None => self.b.append_null(),
        }
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.b.finish())
    }
}

pub fn run_numeric(rows: &[Row]) -> ArrayRef {
    let mut cols: Vec<Box<dyn ColEnc>> = vec![
        Box::new(I64Col {
            b: Int64Builder::with_capacity(rows.len()),
            s: None,
        }),
        Box::new(F64Col {
            b: Float64Builder::with_capacity(rows.len()),
            s: None,
        }),
        Box::new(BoolCol {
            b: BooleanBuilder::with_capacity(rows.len()),
            s: None,
        }),
        Box::new(I32Col {
            b: Int32Builder::with_capacity(rows.len()),
            s: None,
        }),
    ];
    for r in rows {
        for c in &mut cols {
            c.stage(r);
        }
        for c in &mut cols {
            c.commit();
        }
    }
    let mut out: Option<ArrayRef> = None;
    for c in &mut cols {
        out = Some(c.finish());
    }
    out.unwrap()
}

trait MColEnc<'a> {
    fn stage(&mut self, r: &'a MixedRow);
    fn commit(&mut self);
    fn finish(&mut self) -> ArrayRef;
}
struct MI64 {
    b: Int64Builder,
    s: Option<i64>,
}
struct MUtf8<'a> {
    b: StringBuilder,
    s: Option<&'a str>,
}
struct MI32 {
    b: Int32Builder,
    s: Option<i32>,
}
impl<'a> MColEnc<'a> for MI64 {
    fn stage(&mut self, r: &'a MixedRow) {
        self.s = Some(r.a);
    }
    fn commit(&mut self) {
        match self.s.take() {
            Some(v) => self.b.append_value(v),
            None => self.b.append_null(),
        }
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.b.finish())
    }
}
impl<'a> MColEnc<'a> for MUtf8<'a> {
    fn stage(&mut self, r: &'a MixedRow) {
        self.s = Some(r.s.as_str());
    }
    fn commit(&mut self) {
        match self.s.take() {
            Some(v) => self.b.append_value(v),
            None => self.b.append_null(),
        }
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.b.finish())
    }
}
impl<'a> MColEnc<'a> for MI32 {
    fn stage(&mut self, r: &'a MixedRow) {
        self.s = r.d;
    }
    fn commit(&mut self) {
        match self.s.take() {
            Some(v) => self.b.append_value(v),
            None => self.b.append_null(),
        }
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.b.finish())
    }
}

pub fn run_mixed(rows: &[MixedRow]) -> ArrayRef {
    let mut cols: Vec<Box<dyn MColEnc>> = vec![
        Box::new(MI64 {
            b: Int64Builder::with_capacity(rows.len()),
            s: None,
        }),
        Box::new(MUtf8 {
            b: StringBuilder::new(),
            s: None,
        }),
        Box::new(MI32 {
            b: Int32Builder::with_capacity(rows.len()),
            s: None,
        }),
    ];
    for r in rows {
        for c in &mut cols {
            c.stage(r);
        }
        for c in &mut cols {
            c.commit();
        }
    }
    let mut out: Option<ArrayRef> = None;
    for c in &mut cols {
        out = Some(c.finish());
    }
    out.unwrap()
}

use arrow_encoder::arrow::array::{ListBuilder, StructBuilder};

trait NColEnc<'a> {
    fn stage(&mut self, r: &'a NestedRow);
    fn commit(&mut self);
    fn finish(&mut self) -> ArrayRef;
}
struct NList<'a> {
    b: ListBuilder<Int64Builder>,
    s: Option<&'a [i64]>,
}
struct NStruct {
    b: StructBuilder,
    s: Option<(i64, f64)>,
}
impl<'a> NColEnc<'a> for NList<'a> {
    fn stage(&mut self, r: &'a NestedRow) {
        self.s = Some(&r.list);
    }
    fn commit(&mut self) {
        if let Some(es) = self.s.take() {
            for &e in es {
                self.b.values().append_value(e);
            }
            self.b.append(true);
        }
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.b.finish())
    }
}
impl<'a> NColEnc<'a> for NStruct {
    fn stage(&mut self, r: &'a NestedRow) {
        self.s = Some((r.sa, r.sb));
    }
    fn commit(&mut self) {
        if let Some((a, b)) = self.s.take() {
            self.b
                .field_builder::<Int64Builder>(0)
                .unwrap()
                .append_value(a);
            self.b
                .field_builder::<Float64Builder>(1)
                .unwrap()
                .append_value(b);
            self.b.append(true);
        }
    }
    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.b.finish())
    }
}

pub fn run_nested(rows: &[NestedRow]) -> ArrayRef {
    let mut cols: Vec<Box<dyn NColEnc>> = vec![
        Box::new(NList {
            b: ListBuilder::new(Int64Builder::new()),
            s: None,
        }),
        Box::new(NStruct {
            b: StructBuilder::from_fields(struct_fields(), rows.len()),
            s: None,
        }),
    ];
    for r in rows {
        for c in &mut cols {
            c.stage(r);
        }
        for c in &mut cols {
            c.commit();
        }
    }
    let mut out: Option<ArrayRef> = None;
    for c in &mut cols {
        out = Some(c.finish());
    }
    out.unwrap()
}

use super::exp;
exp!(
    Numeric,
    "staged-dyn",
    Row,
    Some(Category::StageCommit),
    run_numeric
);
exp!(
    Mixed,
    "staged-dyn",
    MixedRow,
    Some(Category::StageCommit),
    run_mixed
);
exp!(
    Nested,
    "staged-dyn",
    NestedRow,
    Some(Category::StageCommit),
    run_nested
);
