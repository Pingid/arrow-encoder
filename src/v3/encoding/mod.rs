mod coerce;
mod column;
mod pipeline;
mod row;
mod types;

pub use coerce::*;
pub use column::*;
pub use pipeline::*;
pub use row::*;
pub use types::*;

#[derive(Debug, Clone)]
pub enum SourceValue<'a> {
    Null,
    Boolean(bool),
    Int8(i8),
    Int16(i16),
    Int32(i32),
    Int64(i64),
    UInt8(u8),
    UInt16(u16),
    UInt32(u32),
    UInt64(u64),
    Float32(f32),
    Float64(f64),
    Timestamp(TemporalNano),
    Duration(DurationNano),
    Decimal128(i128),
    Utf8(&'a str),
    Binary(&'a [u8]),
    List(Vec<SourceValue<'a>>),
    Struct(Vec<(&'a str, SourceValue<'a>)>),
}
