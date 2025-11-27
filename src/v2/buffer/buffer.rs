#[derive(Debug)]
pub struct ColumnBuffer {
    pub(crate) kind: BufferKind,
    pub(crate) validity: Vec<bool>,
}

#[derive(Debug)]
pub enum BufferKind {
    Null,
    Boolean(Vec<bool>),

    // Number variants
    Int8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    UI8(Vec<u8>),
    UI16(Vec<u16>),
    UI32(Vec<u32>),
    UI64(Vec<u64>),
    F16(Vec<half::f16>),
    F32(Vec<f32>),
    F64(Vec<f64>),

    // String variants
    Str { offsets: Vec<i32>, values: Vec<u8> },
}

// Null
// Bool
// I8
// Int16
// Int32
// Int64
// UInt8
// UInt16
// UInt32
// UInt64
// Float16
// Float32
// Float64
// Utf8
