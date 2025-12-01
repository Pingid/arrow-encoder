use super::{DurationNano, RawValue, TimestampNano};

mod builder;
mod coerce;
use builder::*;
use coerce::*;

#[derive(Debug, Clone)]
pub struct ColumnBuffer {
    pub kind: BufferKind,
    pub validity: Vec<bool>,
}

#[derive(Debug, Clone)]
pub enum BufferKind {
    Null,
    Boolean(Vec<bool>),
    Int8(Vec<i8>),
    Int16(Vec<i16>),
    Int32(Vec<i32>),
    Int64(Vec<i64>),
    UInt8(Vec<u8>),
    UInt16(Vec<u16>),
    UInt32(Vec<u32>),
    UInt64(Vec<u64>),
    Float32(Vec<f32>),
    Float64(Vec<f64>),
    Timestamp(Vec<TimestampNano>),
    Duration(Vec<DurationNano>),
    Slice {
        offsets: Vec<i32>,
        values: Vec<u8>,
    },
    List {
        offsets: Vec<i32>,
        values: Box<ColumnBuffer>,
    },
    Struct {
        fields: Vec<ColumnBuffer>,
    },
}
