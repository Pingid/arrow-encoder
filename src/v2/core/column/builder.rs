// src/v2/core/column/builder.rs
use super::{BufferKind, CastPolicy, CoerceError, ColumnBuffer};
use crate::v2::core::{DurationNano, RawValue, TimestampNano};

mod nested;
mod nullable;
mod storage;

pub use nested::{ListBuilder, StructBuilder};
pub use nullable::NullableBuilder;
pub use storage::{NullStorage, PrimitiveStorage, SliceStorage, ValueStorage};

#[derive(Debug)]
pub enum ColumnBuilder {
    // leaf / primitive
    Null(NullableBuilder<NullStorage>),
    Boolean(NullableBuilder<PrimitiveStorage<bool>>),
    Int8(NullableBuilder<PrimitiveStorage<i8>>),
    Int16(NullableBuilder<PrimitiveStorage<i16>>),
    Int32(NullableBuilder<PrimitiveStorage<i32>>),
    Int64(NullableBuilder<PrimitiveStorage<i64>>),
    UInt8(NullableBuilder<PrimitiveStorage<u8>>),
    UInt16(NullableBuilder<PrimitiveStorage<u16>>),
    UInt32(NullableBuilder<PrimitiveStorage<u32>>),
    UInt64(NullableBuilder<PrimitiveStorage<u64>>),
    Float32(NullableBuilder<PrimitiveStorage<f32>>),
    Float64(NullableBuilder<PrimitiveStorage<f64>>),
    Timestamp(NullableBuilder<PrimitiveStorage<TimestampNano>>),
    Duration(NullableBuilder<PrimitiveStorage<DurationNano>>),
    Slice(NullableBuilder<SliceStorage>),

    // nested
    List(ListBuilder),
    Struct(StructBuilder),
}

impl ColumnBuilder {
    pub fn len(&self) -> usize {
        use ColumnBuilder::*;
        match self {
            Null(b) => b.len(),
            Boolean(b) => b.len(),
            Int8(b) => b.len(),
            Int16(b) => b.len(),
            Int32(b) => b.len(),
            Int64(b) => b.len(),
            UInt8(b) => b.len(),
            UInt16(b) => b.len(),
            UInt32(b) => b.len(),
            UInt64(b) => b.len(),
            Float32(b) => b.len(),
            Float64(b) => b.len(),
            Timestamp(b) => b.len(),
            Duration(b) => b.len(),
            Slice(b) => b.len(),
            List(b) => b.len(),
            Struct(b) => b.len(),
        }
    }

    pub fn append_raw<P: CastPolicy>(
        &mut self, policy: &P, raw: RawValue<'_>,
    ) -> Result<(), CoerceError> {
        use ColumnBuilder::*;

        match self {
            Null(b) => {
                let v = policy.coerce_null(raw)?;
                b.append(v);
                Ok(())
            }
            Boolean(b) => {
                let v = policy.coerce_bool(raw)?;
                b.append(v);
                Ok(())
            }
            Int8(b) => {
                let v = policy.coerce_i8(raw)?;
                b.append(v);
                Ok(())
            }
            Int16(b) => {
                let v = policy.coerce_i16(raw)?;
                b.append(v);
                Ok(())
            }
            Int32(b) => {
                let v = policy.coerce_i32(raw)?;
                b.append(v);
                Ok(())
            }
            Int64(b) => {
                let v = policy.coerce_i64(raw)?;
                b.append(v);
                Ok(())
            }
            UInt8(b) => {
                let v = policy.coerce_u8(raw)?;
                b.append(v);
                Ok(())
            }
            UInt16(b) => {
                let v = policy.coerce_u16(raw)?;
                b.append(v);
                Ok(())
            }
            UInt32(b) => {
                let v = policy.coerce_u32(raw)?;
                b.append(v);
                Ok(())
            }
            UInt64(b) => {
                let v = policy.coerce_u64(raw)?;
                b.append(v);
                Ok(())
            }
            Float32(b) => {
                let v = policy.coerce_f32(raw)?;
                b.append(v);
                Ok(())
            }
            Float64(b) => {
                let v = policy.coerce_f64(raw)?;
                b.append(v);
                Ok(())
            }
            Timestamp(b) => {
                let v = policy.coerce_timestamp(raw)?;
                b.append(v);
                Ok(())
            }
            Duration(b) => {
                let v = policy.coerce_duration(raw)?;
                b.append(v);
                Ok(())
            }
            Slice(b) => {
                let s = policy.coerce_str(raw)?;
                b.append(s);
                Ok(())
            }

            // nested cols delegate to nested builders
            List(b) => b.append_raw(policy, raw),
            Struct(b) => b.append_raw(policy, raw),
        }
    }

    pub fn finish(self) -> ColumnBuffer {
        use ColumnBuilder::*;
        match self {
            Null(b) => b.finish(),
            Boolean(b) => b.finish(),
            Int8(b) => b.finish(),
            Int16(b) => b.finish(),
            Int32(b) => b.finish(),
            Int64(b) => b.finish(),
            UInt8(b) => b.finish(),
            UInt16(b) => b.finish(),
            UInt32(b) => b.finish(),
            UInt64(b) => b.finish(),
            Float32(b) => b.finish(),
            Float64(b) => b.finish(),
            Timestamp(b) => b.finish(),
            Duration(b) => b.finish(),
            Slice(b) => b.finish(),
            List(b) => b.finish(),
            Struct(b) => b.finish(),
        }
    }
}
