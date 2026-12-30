/// High-level macro that provides builder type variants.
///
/// # Example
/// ```
/// macro_rules! variant_names {
///     ([] { $( $(#[$attr:meta])* [$variant:ident $( ($($args:ident),*) ),*, $method:ident, $coerce:ident], )* }) => {
///         const NAMES: &[&str] = &[$( $(#[$attr])* stringify!($variant), )*];
///     };
/// }
///
/// arrow_encoder::with_variants! { variant_names!([]) }
/// assert!(NAMES.contains(&"Utf8"));
/// ```
#[macro_export]
macro_rules! with_variants {
    ($macro:ident ! ($($args:tt),*)) => {
        $macro!( $($args),* {
            [Null, null, coerce_null],
            [Boolean, boolean, coerce_boolean],
            [Int8, int8, coerce_int8],
            [Int16, int16, coerce_int16],
            [Int32, int32, coerce_int32],
            [Int64, int64, coerce_int64],
            [UInt8, uint8, coerce_uint8],
            [UInt16, uint16, coerce_uint16],
            [UInt32, uint32, coerce_uint32],
            [UInt64, uint64, coerce_uint64],
            [Float16, float16, coerce_float16],
            [Float32, float32, coerce_float32],
            [Float64, float64, coerce_float64],
            [Timestamp(unit, tz), timestamp, coerce_timestamp],
            [Date32, date32, coerce_date32],
            [Date64, date64, coerce_date64],
            [Time32(unit), time32, coerce_time32],
            [Time64(unit), time64, coerce_time64],
            [Duration(unit), duration, coerce_duration],
            [Interval(unit), interval, coerce_interval],
            [Binary, binary, coerce_binary],
            [FixedSizeBinary(size), fixedsizebinary, coerce_fixedsizebinary],
            [LargeBinary, largebinary, coerce_largebinary],
            [BinaryView, binaryview, coerce_binaryview],
            [Utf8, utf8, coerce_utf8],
            [LargeUtf8, largeutf8, coerce_largeutf8],
            [Utf8View, utf8view, coerce_utf8view],
            #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
            [Decimal32(precision, scale), decimal32, coerce_decimal32],
            #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
            [Decimal64(precision, scale), decimal64, coerce_decimal64],
            [Decimal128(precision, scale), decimal128, coerce_decimal128],
            [Decimal256(precision, scale), decimal256, coerce_decimal256],
            [List(field), list, coerce_list],
            [LargeList(field), largelist, coerce_largelist],
            [FixedSizeList(field, size), fixedsizelist, coerce_fixedsizelist],
            [Struct(fields), struct_, coerce_struct],
            // ()  //,[Dictionary, dictionary, coerce_dictionary],
            [Map(entry_field, sorted), map, coerce_map],
        });
    }
}

pub(crate) use with_variants;

macro_rules! delegate_array_builder {
    ($(($deref:tt))* $field:ident) => {
        fn len(&self) -> usize {
            crate::arrow::array::ArrayBuilder::len(& $( $deref )*self.$field)
        }
        fn finish(&mut self) -> crate::arrow::array::ArrayRef {
            crate::arrow::array::ArrayBuilder::finish(&mut $( $deref )*self.$field)
        }
        fn finish_cloned(&self) -> crate::arrow::array::ArrayRef {
            crate::arrow::array::ArrayBuilder::finish_cloned(& $( $deref )*self.$field)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            crate::arrow::array::ArrayBuilder::as_any(& $( $deref )*self.$field)
        }
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            crate::arrow::array::ArrayBuilder::as_any_mut(&mut $( $deref )*self.$field)
        }
        fn into_box_any(self: Box<Self>) -> Box<dyn std::any::Any> {
            crate::arrow::array::ArrayBuilder::into_box_any(Box::new($( $deref )*self.$field))
        }
    };
}
pub(crate) use delegate_array_builder;

macro_rules! builder_append_array_infallable {
    ({ $(($deref:tt))* $field:ident }) => {
        fn append(
            &mut self,
            state: Option<Self::Native>,
        ) -> Result<(), crate::arrow::error::ArrowError> {
            match state {
                Some(value) => $( $deref )*self.$field.append_value(value),
                None => $( $deref )*self.$field.append_null(),
            };
            Ok(())
        }

    };
}
pub(crate) use builder_append_array_infallable;

macro_rules! builder_append_delegate {
    ({ $(($deref:tt))* $field:ident }) => {
        fn append(
            &mut self,
            state: Option<Self::Native>,
        ) -> Result<(), crate::arrow::error::ArrowError> {
            BuilderAppend::append(&mut $( $deref )*self.$field, state)
        }
    };
}
pub(crate) use builder_append_delegate;

macro_rules! primitive_variant_builder {
    ($(#[$attr:meta])* $vis:vis $name:ident($native:ty) $unit:ident({ $($variant:ident => $arrow_ty:ident),+ $(,)? })) => {
        $(#[$attr])* $vis enum $name {
            $($variant(crate::types::builder::Primitive<crate::arrow::array::types::$arrow_ty>),)+
        }

        impl $name {
            pub fn with_capacity(unit: $unit, capacity: usize) -> Self {
                match unit {
                    $($unit::$variant => Self::$variant( crate::types::builder::Primitive::with_capacity(capacity), ),)+
                    #[allow(unreachable_patterns)]
                    other => panic!("unsupported time unit for {}: {:?}", stringify!($name), other),
                }
            }
        }

        impl BuilderAppend for $name {
            type Native = $native;

            fn append(&mut self, state: Option<Self::Native>) -> Result<(), ArrowError> {
                match self {
                    $( Self::$variant(b) => BuilderAppend::append(b, state.and_then(|v| v.into())), )+
                }
            }

        }

        impl array::ArrayBuilder for $name {
            fn len(&self) -> usize {
                match self { $(Self::$variant(b) => array::ArrayBuilder::len(b),)+ }
            }
            fn is_empty(&self) -> bool {
                match self { $(Self::$variant(b) => array::ArrayBuilder::is_empty(b),)+ }
            }
            fn finish(&mut self) -> array::ArrayRef {
                match self { $(Self::$variant(b) => array::ArrayBuilder::finish(b),)+ }
            }
            fn finish_cloned(&self) -> array::ArrayRef {
                match self { $(Self::$variant(b) => array::ArrayBuilder::finish_cloned(b),)+ }
            }
            fn as_any(&self) -> &dyn std::any::Any {
                match self { $(Self::$variant(b) => array::ArrayBuilder::as_any(b),)+ }
            }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                match self { $(Self::$variant(b) => array::ArrayBuilder::as_any_mut(b),)+ }
            }
            fn into_box_any(self: Box<Self>) -> Box<dyn std::any::Any> {
                match *self { $(Self::$variant(b) => array::ArrayBuilder::into_box_any(Box::new(b)),)+ }
            }
        }

    };
}
pub(crate) use primitive_variant_builder;
