use std::collections::HashMap;

use super::ColumnBuffer;

mod batch;
mod coerce;
mod column;
mod row;
pub use batch::*;
pub use coerce::*;
pub use column::*;
pub use row::*;

#[derive(Debug, thiserror::Error)]
pub enum EncodeError<SourceErr> {
    #[error("source error: {0}")]
    Source(#[from] SourceErr),
    #[error("coerce error: {0}")]
    Coerce(CoerceError),
}

pub trait RowAccess {
    type Error;
    fn get_raw(&self, idx: usize) -> Result<RawValue<'_>, Self::Error>;
}

pub trait RowEncoder {
    type Error;
    type Row;

    fn append(&mut self, row: &Self::Row) -> Result<(), Self::Error>;
    fn finish(&mut self) -> Vec<ColumnBuffer>;
}

pub trait BatchEncoder {
    type Error;
    type Batch;

    fn batch_size(&self) -> usize;
    fn encode(&self, cols: Vec<ColumnBuffer>) -> Result<Self::Batch, Self::Error>;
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

    // Timestamp variants
    TsSecond(i64),
    TsMs(i64),
    TsMicro(i64),
    TsNano(i64),

    // Date variants
    Date32(i32),
    Date64(i64),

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
