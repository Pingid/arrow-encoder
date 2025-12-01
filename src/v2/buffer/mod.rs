use arrow::datatypes::DataType;

mod buffer;
mod nullable;
mod storage;

pub use buffer::*;
pub use nullable::*;
pub use storage::*;

macro_rules! make_column_builder {
    ($id:ident $($name:ident => $storage:ty),* $(,)?) => {
        pub enum $id {
            $( $name(NullableBuilder<$storage>) ),*
        }

        impl $id {
            pub fn finish(self) -> ColumnBuffer {
                match self {
                    $( Self::$name(s) => s.finish(), )*
                }
            }
        }

        impl std::fmt::Debug for $id {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                match self {
                    $( Self::$name(_) => write!(f, "{}::{}",stringify!($id), stringify!($name)), )*
                }
            }
        }

        $(
            impl From<NullableBuilder<$storage>> for $id {
                fn from(s: NullableBuilder<$storage>) -> Self {
                    Self::$name(s)
                }
            }
        )*
    };
}

make_column_builder!(
    ColumnBuilder
    Null => NullStorage,
    Bool => PrimitiveStorage<bool>,
    // Number variants
    Int8 => PrimitiveStorage<i8>,
    Int16 => PrimitiveStorage<i16>,
    Int32 => PrimitiveStorage<i32>,
    Int64 => PrimitiveStorage<i64>,
    UInt8 => PrimitiveStorage<u8>,
    UInt16 => PrimitiveStorage<u16>,
    UInt32 => PrimitiveStorage<u32>,
    UInt64 => PrimitiveStorage<u64>,
    Float32 => PrimitiveStorage<f32>,
    Float64 => PrimitiveStorage<f64>,

    // String variants
    Utf8 => SliceStorage,
    //  (LargeStr, LargeStringBuilder),
    //  (StrView, StringViewBuilder),

    // Timestamp variants
    // TsSecond => PrimitiveStorage<i64>,
    // TsMs => PrimitiveStorage<i64>,
    // TsMicro => PrimitiveStorage<i64>,
    // TsNano => PrimitiveStorage<i64>,

    // // Date variants
    // Date32 => PrimitiveStorage<i32>,
    // Date64 => PrimitiveStorage<i64>,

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
    // List(Vec<RawValue<'a>>),
    //  (List, ListBuilderWrapper),
    //  (FixedSizeList, FixedSizeListBuilderWrapper),
    //  (LargeList, LargeListBuilderWrapper),

    // Complex variants
    // Struct(HashMap<String, RawValue<'a>>),
    //  (Dictionary, DictionaryBuilderWrapper),
    //  (Map, MapBuilderWrapper),
);

impl ColumnBuilder {
    /// Simple constructor without capacity hints.
    pub fn from_datatype(dt: &DataType) -> Option<Self> {
        Self::from_datatype_with_capacity(dt, 0, 0)
    }

    /// Constructor with row + value_hint capacity.
    pub fn from_datatype_with_capacity(
        dt: &DataType, rows: usize, value_hint: usize,
    ) -> Option<Self> {
        use DataType::*;

        let builder: ColumnBuilder = match dt {
            Null => NullableBuilder::<NullStorage>::with_capacity(rows, value_hint).into(),
            Boolean => {
                NullableBuilder::<PrimitiveStorage<bool>>::with_capacity(rows, value_hint).into()
            }
            Int8 => NullableBuilder::<PrimitiveStorage<i8>>::with_capacity(rows, value_hint).into(),
            Int16 => {
                NullableBuilder::<PrimitiveStorage<i16>>::with_capacity(rows, value_hint).into()
            }
            Int32 => {
                NullableBuilder::<PrimitiveStorage<i32>>::with_capacity(rows, value_hint).into()
            }
            Int64 => {
                NullableBuilder::<PrimitiveStorage<i64>>::with_capacity(rows, value_hint).into()
            }
            UInt8 => {
                NullableBuilder::<PrimitiveStorage<u8>>::with_capacity(rows, value_hint).into()
            }
            UInt16 => {
                NullableBuilder::<PrimitiveStorage<u16>>::with_capacity(rows, value_hint).into()
            }
            UInt32 => {
                NullableBuilder::<PrimitiveStorage<u32>>::with_capacity(rows, value_hint).into()
            }
            UInt64 => {
                NullableBuilder::<PrimitiveStorage<u64>>::with_capacity(rows, value_hint).into()
            }
            Float32 => {
                NullableBuilder::<PrimitiveStorage<f32>>::with_capacity(rows, value_hint).into()
            }
            Float64 => {
                NullableBuilder::<PrimitiveStorage<f64>>::with_capacity(rows, value_hint).into()
            }
            Utf8 => NullableBuilder::<SliceStorage>::with_capacity(rows, value_hint).into(),
            _ => return None, // unsupported type
        };

        Some(builder)
    }
}
