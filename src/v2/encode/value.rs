use std::collections::HashMap;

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
