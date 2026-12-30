//! Isolated commit stage: a value is already staged, so this is just the
//! append-dispatch every `stage->commit` encoder pays on its second pass.
//! Compares matching an enum (4- and 35-variant) against `downcast_mut`, over a
//! `concrete` `Int64Builder` floor.

use std::sync::Arc;

use super::exp;
use super::*;
use arrow_encoder::arrow::array::{
    ArrayBuilder, ArrayRef, BooleanBuilder, Float64Builder, Int32Builder, Int64Builder,
};

pub fn run_concrete(rows: &[ScalarRow]) -> ArrayRef {
    let mut b = Int64Builder::with_capacity(rows.len());
    for r in rows {
        b.append_value(r.v);
    }
    Arc::new(b.finish())
}

#[allow(dead_code)] // only I64 is constructed; the rest widen the match
enum AnyColumn {
    I64(Int64Builder),
    F64(Float64Builder),
    Bool(BooleanBuilder),
    I32(Int32Builder),
}

pub fn run_enum4(rows: &[ScalarRow]) -> ArrayRef {
    let mut c = AnyColumn::I64(Int64Builder::with_capacity(rows.len()));
    for r in rows {
        match &mut c {
            AnyColumn::I64(b) => b.append_value(r.v),
            AnyColumn::F64(b) => b.append_value(r.v as f64),
            AnyColumn::Bool(b) => b.append_value(r.v % 2 == 0),
            AnyColumn::I32(b) => b.append_value(r.v as i32),
        }
    }
    match &mut c {
        AnyColumn::I64(b) => Arc::new(b.finish()),
        _ => unreachable!(),
    }
}

pub fn run_downcast(rows: &[ScalarRow]) -> ArrayRef {
    let mut c: Box<dyn ArrayBuilder> = Box::new(Int64Builder::with_capacity(rows.len()));
    for r in rows {
        c.as_any_mut()
            .downcast_mut::<Int64Builder>()
            .unwrap()
            .append_value(r.v);
    }
    ArrayBuilder::finish(&mut *c)
}

// A 35-variant enum (all `Int64Builder`, so only `V0` is constructed) to check
// whether a registry-width jump table costs more than the 4-variant one.
macro_rules! wide_enum {
    ($($v:ident),+ $(,)?) => {
        #[allow(dead_code)]
        enum Wide { $($v(Int64Builder),)+ }

        pub fn run_enum35(rows: &[ScalarRow]) -> ArrayRef {
            let mut c = Wide::V0(Int64Builder::with_capacity(rows.len()));
            for r in rows {
                match &mut c {
                    $(Wide::$v(b) => b.append_value(r.v),)+
                }
            }
            match &mut c {
                $(Wide::$v(b) => Arc::new(b.finish()),)+
            }
        }
    };
}

wide_enum!(
    V0, V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, V11, V12, V13, V14, V15, V16, V17, V18, V19, V20,
    V21, V22, V23, V24, V25, V26, V27, V28, V29, V30, V31, V32, V33, V34
);

exp!(Concrete, "concrete", ScalarRow, Some(Category::Commit), run_concrete);
exp!(Enum4, "enum(4)", ScalarRow, Some(Category::Commit), run_enum4);
exp!(Enum35, "enum(35)", ScalarRow, Some(Category::Commit), run_enum35);
exp!(Downcast, "downcast", ScalarRow, Some(Category::Commit), run_downcast);
