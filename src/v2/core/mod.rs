mod column;
mod types;

pub use column::*;
pub use types::*;

#[derive(Debug)]
pub enum RawValue<'a> {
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
    Timestamp(TimestampNano),
    Duration(DurationNano),
    Slice(&'a [u8]),
    List(Vec<RawValue<'a>>),
    Struct(Vec<(&'a str, RawValue<'a>)>),
}
