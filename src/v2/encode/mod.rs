use std::collections::HashMap;

use super::ColumnBuffer;

mod coerce;
mod value;
pub use coerce::*;
pub use value::*;

#[derive(Debug, thiserror::Error)]
pub enum EncodeError<SourceErr> {
    #[error("source error: {0}")]
    Source(#[from] SourceErr),
    #[error("type mismatch: expected {0}, found {1}")]
    TypeMismatch(String, String),
}

impl<SourceErr> EncodeError<SourceErr> {
    pub fn mismatch(expected: impl Into<String>, found: &RawValue<'_>) -> Self {
        Self::TypeMismatch(expected.into(), format!("{:?}", found))
    }
}

pub trait RowAccess {
    type Error;

    fn get_raw(&self, idx: usize) -> Result<RawValue<'_>, Self::Error>;
}

#[derive(Debug)]
pub enum RawValue<'a> {
    Null,
    Bool(bool),

    // Number variants
    Int8(i8),
    Int16(i16),
    Int32(i32),
    Int64(i64),
    UInt8(u8),
    UInt16(u16),
    UInt32(u32),
    UInt64(u64),
    Float16(half::f16),
    Float32(f32),
    Float64(f64),

    // String variants
    Utf8(&'a str),
    //  (LargeStr, LargeStringBuilder),
    //  (StrView, StringViewBuilder),

    //  // Timestamp variants
    //  (TsSecond, TimestampSecondBuilder),
    //  (TsMs, TimestampMillisecondBuilder),
    //  (TsMicro, TimestampMicrosecondBuilder),
    //  (TsNano, TimestampNanosecondBuilder),

    //  // Date variants
    //  (Date32, Date32Builder),
    //  (Date64, Date64Builder),

    //  // Time variants
    //  (Time32Second, Time32SecondBuilder),
    //  (Time32Ms, Time32MillisecondBuilder),
    //  (Time64Micro, Time64MicrosecondBuilder),
    //  (Time64Nano, Time64NanosecondBuilder),

    //  // Duration variants
    //  (DurationSecond, DurationSecondBuilder),
    //  (DurationMs, DurationMillisecondBuilder),
    //  (DurationMicro, DurationMicrosecondBuilder),
    //  (DurationNano, DurationNanosecondBuilder),

    //  // Interval variants
    //  (IntervalYearMonth, IntervalYearMonthBuilder),
    //  (IntervalDayTime, IntervalDayTimeBuilder),
    //  (IntervalMonthDayNano, IntervalMonthDayNanoBuilder),

    //  // Binary variants
    //  (Binary, BinaryBuilder),
    //  (FixedSizeBinary, FixedSizeBinaryBuilder),
    //  (LargeBinary, LargeBinaryBuilder),
    //  (BinaryView, BinaryViewBuilder),

    //  // Decimal variants
    //  (Decimal32, Decimal32Builder),
    //  (Decimal128, Decimal128Builder),
    //  (Decimal256, Decimal256Builder),

    // List variants
    List(Vec<RawValue<'a>>),
    //  (List, ListBuilderWrapper),
    //  (FixedSizeList, FixedSizeListBuilderWrapper),
    //  (LargeList, LargeListBuilderWrapper),

    // Complex variants
    Struct(HashMap<String, RawValue<'a>>),
    //  (Dictionary, DictionaryBuilderWrapper),
    //  (Map, MapBuilderWrapper),
}

pub trait ColumnEncoder<R> {
    type Error;

    fn append(&mut self, row: &R) -> Result<(), Self::Error>;
    fn finish(self) -> ColumnBuffer;
}
