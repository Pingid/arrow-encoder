use crate::arrow::array;
use crate::arrow::datatypes::{self, DataType, Field, Fields, TimeUnit};
use crate::types::{AnyBuilder, AnyType, BuilderType, builder};
use std::sync::Arc;

// ------------------------------ Null / Boolean ------------------------------
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Null;

impl BuilderType for Null {
    type Builder = builder::NullBuilder;
    fn create_builder(&self, _capacity: usize) -> Self::Builder {
        builder::NullBuilder::new()
    }
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Boolean;
impl BuilderType for Boolean {
    type Builder = builder::BooleanBuilder;
    fn create_builder(&self, capacity: usize) -> Self::Builder {
        builder::BooleanBuilder::with_capacity(capacity)
    }
}

// ------------------------------ Numeric primitives ------------------------------
macro_rules! impl_primitive {
    ($type:ident, $arrow_ty:ident) => {
        #[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $type;

        impl BuilderType for $type {
            type Builder = builder::Primitive<crate::arrow::array::types::$arrow_ty>;
            fn create_builder(&self, capacity: usize) -> Self::Builder {
                builder::Primitive::with_capacity(capacity)
            }
        }

        impl $type {}
    };
}

impl_primitive!(Int8, Int8Type);
impl_primitive!(Int16, Int16Type);
impl_primitive!(Int32, Int32Type);
impl_primitive!(Int64, Int64Type);
impl_primitive!(UInt8, UInt8Type);
impl_primitive!(UInt16, UInt16Type);
impl_primitive!(UInt32, UInt32Type);
impl_primitive!(UInt64, UInt64Type);
impl_primitive!(Float16, Float16Type);
impl_primitive!(Float32, Float32Type);
impl_primitive!(Float64, Float64Type);
impl_primitive!(Date32, Date32Type);
impl_primitive!(Date64, Date64Type);

// ------------------------------ Temporal ------------------------------
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Timestamp(pub TimeUnit, pub Option<Arc<str>>);

impl BuilderType for Timestamp {
    type Builder = builder::TimestampBuilder;
    fn create_builder(&self, capacity: usize) -> Self::Builder {
        builder::TimestampBuilder::with_capacity(self.0, capacity).with_timezone_opt(self.1.clone())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Time32(pub TimeUnit);

impl BuilderType for Time32 {
    type Builder = builder::Time32Builder;
    fn create_builder(&self, capacity: usize) -> Self::Builder {
        builder::Time32Builder::with_capacity(self.0, capacity)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Time64(pub TimeUnit);

impl BuilderType for Time64 {
    type Builder = builder::Time64Builder;
    fn create_builder(&self, capacity: usize) -> Self::Builder {
        builder::Time64Builder::with_capacity(self.0, capacity)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Duration(pub TimeUnit);

impl BuilderType for Duration {
    type Builder = builder::DurationBuilder;
    fn create_builder(&self, capacity: usize) -> Self::Builder {
        builder::DurationBuilder::with_capacity(self.0, capacity)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Interval(pub datatypes::IntervalUnit);

impl BuilderType for Interval {
    type Builder = builder::IntervalBuilder;
    fn create_builder(&self, capacity: usize) -> Self::Builder {
        builder::IntervalBuilder::with_capacity(self.0, capacity)
    }
}

// ------------------------------ Binary / Utf8 ------------------------------
macro_rules! impl_bytes {
    ($ty:ident, $builder:ident) => {
        #[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $ty;

        impl $ty {}

        impl BuilderType for $ty {
            type Builder = builder::$builder;
            fn create_builder(&self, capacity: usize) -> Self::Builder {
                builder::$builder::with_capacity(capacity, 1024)
            }
        }
    };
}

// let t = datatypes::DataType::Binary
impl_bytes!(Binary, BinaryBuilder);

impl_bytes!(LargeBinary, LargeBinaryBuilder);
impl_bytes!(Utf8, StringBuilder);
impl_bytes!(LargeUtf8, LargeStringBuilder);

macro_rules! impl_bytes_view {
    ($ty:ident, $builder:ident) => {
        #[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $ty;
        impl $ty {}

        impl BuilderType for $ty {
            type Builder = builder::$builder;
            fn create_builder(&self, capacity: usize) -> Self::Builder {
                builder::$builder::with_capacity(capacity)
            }
        }
    };
}

impl_bytes_view!(BinaryView, BinaryViewBuilder);
impl_bytes_view!(Utf8View, StringViewBuilder);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FixedSizeBinary(pub i32);
impl FixedSizeBinary {
    pub fn new(size: i32) -> Self {
        Self(size)
    }
}

impl BuilderType for FixedSizeBinary {
    type Builder = builder::FixedSizeBinaryBuilder;
    fn create_builder(&self, capacity: usize) -> Self::Builder {
        builder::FixedSizeBinaryBuilder::with_capacity(capacity, self.0)
    }
}

// ------------------------------ Decimal ------------------------------
macro_rules! impl_decimal {
    ($ty:ident, $builder:ident) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $ty(pub u8, pub i8);

        impl $ty {
            pub fn new(precision: u8, scale: i8) -> Self {
                Self(precision, scale)
            }
        }

        impl BuilderType for $ty {
            type Builder = builder::$builder;
            fn create_builder(&self, capacity: usize) -> Self::Builder {
                builder::$builder::with_capacity(capacity, self.0, self.1)
            }
        }
    };
}

#[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
impl_decimal!(Decimal32, Decimal32Builder);
#[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
impl_decimal!(Decimal64, Decimal64Builder);
impl_decimal!(Decimal128, Decimal128Builder);
impl_decimal!(Decimal256, Decimal256Builder);

// ------------------------------ Lists ------------------------------
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct List(pub Arc<Field>);

impl List {
    pub fn new(field: impl Into<Arc<Field>>) -> Self {
        Self(field.into())
    }
}

impl BuilderType for List {
    type Builder = builder::ListBuilder<AnyBuilder>;
    fn create_builder(&self, capacity: usize) -> Self::Builder {
        let child = AnyType::from(self.0.data_type()).create_builder(capacity);
        builder::ListBuilder::with_capacity(capacity, child).with_field(self.0.clone())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LargeList(pub Arc<Field>);

impl LargeList {
    pub fn new(field: impl Into<Arc<Field>>) -> Self {
        Self(field.into())
    }
}

impl BuilderType for LargeList {
    type Builder = builder::LargeListBuilder<AnyBuilder>;
    fn create_builder(&self, capacity: usize) -> Self::Builder {
        let child = AnyType::from(self.0.data_type()).create_builder(capacity);
        builder::LargeListBuilder::with_capacity(capacity, child).with_field(self.0.clone())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FixedSizeList(pub Arc<Field>, pub i32);

impl FixedSizeList {
    pub fn new(field: impl Into<Arc<Field>>, size: i32) -> Self {
        Self(field.into(), size)
    }
}

impl BuilderType for FixedSizeList {
    type Builder = builder::FixedSizeListBuilder<AnyBuilder>;
    fn create_builder(&self, capacity: usize) -> Self::Builder {
        let child_cap = capacity.saturating_mul(self.1.max(0) as usize);
        let child = AnyType::from(self.0.data_type()).create_builder(child_cap);
        builder::FixedSizeListBuilder::with_capacity(capacity, self.1, child)
            .with_field(self.0.clone())
    }
}

// ------------------------------ Struct / Dictionary / Map ------------------------------
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Struct(pub Fields);

impl Struct {
    pub fn new(fields: Fields) -> Self {
        Self(fields)
    }
}

impl BuilderType for Struct {
    type Builder = builder::StructBuilder;
    fn create_builder(&self, capacity: usize) -> Self::Builder {
        let builders = self
            .0
            .iter()
            .map(|f| AnyType::from(f.data_type()).create_builder(capacity))
            .collect();
        builder::StructBuilder::new(self.0.clone(), builders)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Map(pub Arc<Field>, pub bool);

impl Map {
    pub fn new(entry_field: Arc<Field>, sorted: bool) -> Self {
        Self(entry_field, sorted)
    }
}

impl BuilderType for Map {
    type Builder = builder::MapBuilder;
    fn create_builder(&self, capacity: usize) -> Self::Builder {
        let DataType::Struct(map_fields) = self.0.data_type() else {
            panic!("map entry field must be struct");
        };
        assert_eq!(map_fields.len(), 2, "map entry must have key/value fields");
        let key_field = &map_fields[0];
        let value_field = &map_fields[1];
        assert!(
            key_field.data_type() == &DataType::Utf8 && !key_field.is_nullable(),
            "map keys must be non-null utf8"
        );

        let field_names = array::MapFieldNames {
            entry: self.0.name().to_string(),
            key: key_field.name().to_string(),
            value: value_field.name().to_string(),
        };
        let key_builder =
            array::StringBuilder::with_capacity(capacity, capacity.saturating_mul(10));
        let value_builder =
            Box::new(AnyType::from(value_field.data_type()).create_builder(capacity));
        let map_builder = array::MapBuilder::with_capacity(
            Some(field_names),
            key_builder,
            value_builder,
            capacity,
        )
        .with_keys_field(key_field.clone())
        .with_values_field(value_field.clone());

        builder::MapBuilder::new(map_builder, self.0.clone(), self.1)
    }
}
