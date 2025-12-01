use super::{CoerceError, CoercePolicy, DurationNano, PathSegment, SourceValue, TemporalNano};

mod builder;
pub use builder::*;

pub trait ColumnSpec {
    fn build_columns(&self, rows: usize, value_hint: usize) -> Vec<Column>;
}

#[derive(Debug, Clone)]
pub struct Column {
    pub name: String,
    pub builder: ColumnBuilder,
}

impl Column {
    pub fn new(name: String, builder: ColumnBuilder) -> Self {
        Self { name, builder }
    }
}

#[derive(Debug, Clone)]
pub struct ColumnOutput {
    pub kind: ColumnValues,
    pub validity: Vec<bool>,
}

#[derive(Debug, Clone)]
pub enum ColumnValues {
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
    Timestamp(Vec<TemporalNano>),
    Duration(Vec<DurationNano>),
    Decimal128(Vec<i128>),
    Utf8 {
        offsets: Vec<i32>,
        values: Vec<u8>,
    },
    LargeUtf8 {
        offsets: Vec<i64>,
        values: Vec<u8>,
    },
    Binary {
        offsets: Vec<i32>,
        values: Vec<u8>,
    },
    LargeBinary {
        offsets: Vec<i64>,
        values: Vec<u8>,
    },
    FixedSizeBinary {
        size: i32,
        values: Vec<u8>,
    },
    List {
        offsets: Vec<i32>,
        values: Box<ColumnOutput>,
    },
    Struct {
        fields: Vec<ColumnOutput>,
    },
}
