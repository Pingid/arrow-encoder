use crate::arrow::array;
use crate::arrow::datatypes::{
    ArrowTimestampType, DecimalType, IntervalDayTime, IntervalMonthDayNano, IntervalUnit, TimeUnit,
};
use crate::arrow::error::ArrowError;
use crate::types::BuilderAppend;
use crate::types::macros;
use std::sync::Arc;

// ---------------- Null builder --------------------------
#[derive(Debug)]
pub struct NullBuilder {
    builder: array::builder::NullBuilder,
}

impl NullBuilder {
    pub fn new() -> Self {
        NullBuilder {
            builder: array::builder::NullBuilder::new(),
        }
    }
}

impl BuilderAppend for NullBuilder {
    type Native = ();
    fn append(&mut self, state: Option<Self::Native>) -> Result<(), ArrowError> {
        match state {
            Some(()) => self.builder.append_null(),
            None => self.builder.append_null(),
        };
        Ok(())
    }
}

impl array::ArrayBuilder for NullBuilder {
    macros::delegate_array_builder! { builder }
}

// ---------------- Boolean builder --------------------------
#[derive(Debug)]
pub struct BooleanBuilder {
    pub builder: array::builder::BooleanBuilder,
}

impl BooleanBuilder {
    pub fn with_capacity(capacity: usize) -> Self {
        BooleanBuilder {
            builder: array::builder::BooleanBuilder::with_capacity(capacity),
        }
    }
}

impl BuilderAppend for BooleanBuilder {
    type Native = bool;
    macros::builder_append_array_infallable!({ builder });
}

impl array::ArrayBuilder for BooleanBuilder {
    macros::delegate_array_builder! { builder }
}

// ---------------- Timestamp builder --------------------------
macros::primitive_variant_builder!(
    #[derive(Debug)]
    pub TimestampBuilder(i64) TimeUnit({
        Second => TimestampSecondType,
        Millisecond => TimestampMillisecondType,
        Microsecond => TimestampMicrosecondType,
        Nanosecond => TimestampNanosecondType,
    })
);

impl<P: ArrowTimestampType> Primitive<P> {
    pub fn with_timezone(self, timezone: impl Into<Arc<str>>) -> Self {
        Self {
            builder: self.builder.with_timezone_opt(Some(timezone.into())),
        }
    }
    pub fn with_timezone_opt<S: Into<Arc<str>>>(self, timezone: Option<S>) -> Self {
        Self {
            builder: self.builder.with_timezone_opt(timezone),
        }
    }
}

impl TimestampBuilder {
    pub fn with_timezone_opt(self, tz: Option<Arc<str>>) -> Self {
        match self {
            Self::Second(b) => Self::Second(b.with_timezone_opt(tz)),
            Self::Millisecond(b) => Self::Millisecond(b.with_timezone_opt(tz)),
            Self::Microsecond(b) => Self::Microsecond(b.with_timezone_opt(tz)),
            Self::Nanosecond(b) => Self::Nanosecond(b.with_timezone_opt(tz)),
        }
    }
}

// ---------------- Time32 builder --------------------------
macros::primitive_variant_builder!(
    #[derive(Debug)]
    pub Time32Builder(i32) TimeUnit({
        Second => Time32SecondType,
        Millisecond => Time32MillisecondType,
    })
);

// ---------------- Time64 builder --------------------------
macros::primitive_variant_builder!(
    #[derive(Debug)]
    pub Time64Builder(i64) TimeUnit({
        Microsecond => Time64MicrosecondType,
        Nanosecond => Time64NanosecondType,
    })
);

// ---------------- Duration builder --------------------------
macros::primitive_variant_builder!(
    #[derive(Debug)]
    pub DurationBuilder(i64) TimeUnit({
        Second => DurationSecondType,
        Millisecond => DurationMillisecondType,
        Microsecond => DurationMicrosecondType,
        Nanosecond => DurationNanosecondType,
    })
);

// ---------------- Interval builder --------------------------
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntervalState {
    YearMonth(i32),
    DayTime(IntervalDayTime),
    MonthDayNano(IntervalMonthDayNano),
}

impl From<IntervalState> for Option<i32> {
    fn from(state: IntervalState) -> Self {
        match state {
            IntervalState::YearMonth(v) => Some(v),
            _ => None,
        }
    }
}

impl From<IntervalState> for Option<IntervalDayTime> {
    fn from(state: IntervalState) -> Self {
        match state {
            IntervalState::DayTime(v) => Some(v),
            _ => None,
        }
    }
}

impl From<IntervalState> for Option<IntervalMonthDayNano> {
    fn from(state: IntervalState) -> Self {
        match state {
            IntervalState::MonthDayNano(v) => Some(v),
            _ => None,
        }
    }
}

macros::primitive_variant_builder!(
    #[derive(Debug)]
    pub IntervalBuilder(IntervalState) IntervalUnit({
        YearMonth => IntervalYearMonthType,
        DayTime => IntervalDayTimeType,
        MonthDayNano => IntervalMonthDayNanoType,
    })
);

// ---------------- Decimal builder --------------------------
macro_rules! declare_decimal_builder {
    ($name:ident, $arrow_ty:ident, $native:ty) => {
        #[derive(Debug)]
        pub struct $name {
            builder: Primitive<array::types::$arrow_ty>,
        }

        impl $name {
            pub fn with_capacity(capacity: usize, precision: u8, scale: i8) -> Self {
                Self {
                    builder: Primitive::with_capacity(capacity)
                        .with_precision_and_scale(precision, scale)
                        .expect("invalid decimal precision/scale"),
                }
            }
        }

        impl BuilderAppend for $name {
            type Native = $native;
            macros::builder_append_delegate!({ builder });
        }

        impl array::ArrayBuilder for $name {
            macros::delegate_array_builder! { builder }
        }
    };
}

impl<P: DecimalType> Primitive<P> {
    pub fn with_precision_and_scale(self, precision: u8, scale: i8) -> Result<Self, ArrowError> {
        Ok(Primitive {
            builder: self.builder.with_precision_and_scale(precision, scale)?,
        })
    }
}

#[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
declare_decimal_builder!(Decimal32Builder, Decimal32Type, i32);

#[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
declare_decimal_builder!(Decimal64Builder, Decimal64Type, i64);

declare_decimal_builder!(Decimal128Builder, Decimal128Type, i128);

declare_decimal_builder!(
    Decimal256Builder,
    Decimal256Type,
    crate::arrow::datatypes::i256
);

// ---------------- Primitive builder --------------------------
#[derive(Debug)]
pub struct Primitive<T: array::ArrowPrimitiveType> {
    builder: array::builder::PrimitiveBuilder<T>,
}

impl<T: array::ArrowPrimitiveType> Primitive<T> {
    pub fn with_capacity(capacity: usize) -> Self {
        Primitive {
            builder: array::builder::PrimitiveBuilder::with_capacity(capacity),
        }
    }
}

impl<T: array::ArrowPrimitiveType> BuilderAppend for Primitive<T> {
    type Native = T::Native;
    macros::builder_append_array_infallable!({ builder });
}

impl<T: array::ArrowPrimitiveType> array::ArrayBuilder for Primitive<T> {
    macros::delegate_array_builder! { builder }
}

// ---------------- Boxed builder --------------------------
#[derive(Debug)]
pub(super) struct BoxedBuilder<T: array::ArrayBuilder> {
    builder: Box<T>,
}

impl<T: array::ArrayBuilder> BoxedBuilder<T> {
    pub(super) fn new(builder: T) -> Self {
        BoxedBuilder {
            builder: Box::new(builder),
        }
    }
}

impl<T: BuilderAppend + array::ArrayBuilder> BuilderAppend for BoxedBuilder<T> {
    type Native = <T as BuilderAppend>::Native;
    macros::builder_append_delegate!({ (*) builder });
}

impl<T: array::ArrayBuilder> array::ArrayBuilder for BoxedBuilder<T> {
    macros::delegate_array_builder! { (*) builder }
}
