//! JSON → arrow encoding on the [`Codec`] trait. [`JsonCodec`] carries the
//! coercion policy; each `coerce_<type>` turns a located `&Value` into a staged
//! native, and [`JsonCodec::encode_any`] is the recursive workhorse that builds
//! an [`AnyValue`] for a nested child of any type.

use std::fmt::Write as _;

use serde_json::Value;

use crate::arrow::compute::kernels::cast_utils::string_to_timestamp_nanos;
#[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
use crate::arrow::datatypes::{Decimal32Type, Decimal64Type};
use crate::arrow::datatypes::{
    DataType, Decimal128Type, Decimal256Type, DecimalType, Field, Fields, IntervalDayTimeType,
    IntervalMonthDayNanoType, IntervalUnit, TimeUnit,
};
use chrono::Timelike;

use crate::codec::decimal::parse_decimal;
use super::error::{JsonEncodeError, in_key, unexpected};
use crate::encode::{Codec, Coerced, Ctx};
use crate::types::{self, AnyValue, BuilderType, IntervalState};

/// Builds arrow columns from JSON rows, carrying the coercion policy for
/// ambiguous or lossy input. Defaults are strict: ambiguous input is an error
/// unless explicitly opted into via `with_*`.
#[derive(Debug, Clone, Default)]
pub struct JsonCodec {
    pub numeric_timestamps: Numeric,
    pub binary_strings: BinaryStrings,
    pub date_format: DateFormat,
    pub stringify_fallback: bool,
    pub lenient_interval_keys: bool,
}

/// How JSON numbers are interpreted for Timestamp columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum Numeric {
    /// Interpret the number in the column's own TimeUnit (matches arrow-json's
    /// reader). Default.
    #[default]
    ColumnUnit,
    /// Interpret the number as this fixed unit and convert to the column unit
    /// (flooring on narrowing; overflow-checked on widening).
    Unit(TimeUnit),
    /// Any numeric timestamp is an error.
    Reject,
}

/// How JSON strings are decoded into binary columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BinaryStrings {
    /// Standard (padded) base64; invalid input is an error. Default.
    #[default]
    Base64,
    /// The string's UTF-8 bytes verbatim.
    Utf8Bytes,
    /// Hex ([0-9a-fA-F], even length, no 0x prefix).
    Hex,
}

/// Accepted string formats for date columns.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum DateFormat {
    /// `%Y-%m-%d` only. Default.
    #[default]
    Iso8601,
    /// chrono format strings, tried in order.
    Custom(Vec<String>),
}

impl JsonCodec {
    pub fn new() -> Self {
        Self::default()
    }

    /// How `Json::Number` is interpreted for Timestamp columns.
    pub fn with_numeric_timestamps(mut self, numeric: Numeric) -> Self {
        self.numeric_timestamps = numeric;
        self
    }

    /// How `Json::String` decodes into Binary/LargeBinary/BinaryView/
    /// FixedSizeBinary columns.
    pub fn with_binary_strings(mut self, mode: BinaryStrings) -> Self {
        self.binary_strings = mode;
        self
    }

    /// If true, non-string JSON targeting a Utf8/LargeUtf8/Utf8View column is
    /// serialized to JSON text. If false (default), it is a type error.
    pub fn with_stringify_fallback(mut self, enabled: bool) -> Self {
        self.stringify_fallback = enabled;
        self
    }

    /// If false (default), unknown keys in interval objects are errors.
    pub fn with_lenient_interval_keys(mut self, enabled: bool) -> Self {
        self.lenient_interval_keys = enabled;
        self
    }

    /// Accepted string formats for Date32/Date64.
    pub fn with_date_format(mut self, format: DateFormat) -> Self {
        self.date_format = format;
        self
    }
}

/// If `src` is JSON null, stage the null (nullable) or fail; else `None` so the
/// caller proceeds to coerce.
fn stage_if_null<T: BuilderType>(
    src: &Value,
    ctx: &mut Ctx<'_, T>,
) -> Option<Coerced<JsonEncodeError>> {
    if src.is_null() {
        if ctx.field().is_nullable() {
            Some(Ok(ctx.set_null()))
        } else {
            Some(Err(JsonEncodeError::UnexpectedNull))
        }
    } else {
        None
    }
}

/// Generate a `coerce_<type>` that handles null then stages `$body` (an owned
/// native). `$body` may read `self`, `$s` (the `&Value`), and `$ctx`.
macro_rules! coerce_set {
    ($method:ident, $ty:ident, |$s:ident, $ctx:ident| $body:expr) => {
        fn $method(
            &self,
            $s: &Value,
            $ctx: &mut Ctx<'_, types::$ty>,
        ) -> Coerced<JsonEncodeError> {
            if let Some(done) = stage_if_null($s, $ctx) {
                return done;
            }
            let value = $body;
            Ok($ctx.set(value))
        }
    };
}

impl Codec for JsonCodec {
    type Row = Value;
    type Error = JsonEncodeError;
    type Source<'r> = &'r Value;

    fn locate<'r>(&self, field: &Field, row: &'r Value) -> Option<&'r Value> {
        row.get(field.name())
    }

    fn coerce_null(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::Null>,
    ) -> Coerced<JsonEncodeError> {
        // A Null column accepts only null; a present non-null value is a type error.
        if src.is_null() {
            Ok(ctx.set_null())
        } else {
            Err(unexpected("Null", src))
        }
    }

    coerce_set!(coerce_boolean, Boolean, |src, ctx| bool_native(src)?);
    coerce_set!(coerce_int8, Int8, |src, ctx| signed(src, "Int8")?);
    coerce_set!(coerce_int16, Int16, |src, ctx| signed(src, "Int16")?);
    coerce_set!(coerce_int32, Int32, |src, ctx| signed(src, "Int32")?);
    coerce_set!(coerce_int64, Int64, |src, ctx| signed(src, "Int64")?);
    coerce_set!(coerce_uint8, UInt8, |src, ctx| unsigned(src, "UInt8")?);
    coerce_set!(coerce_uint16, UInt16, |src, ctx| unsigned(src, "UInt16")?);
    coerce_set!(coerce_uint32, UInt32, |src, ctx| unsigned(src, "UInt32")?);
    coerce_set!(coerce_uint64, UInt64, |src, ctx| unsigned(src, "UInt64")?);
    coerce_set!(coerce_float16, Float16, |src, ctx| half::f16::from_f32(
        float(src, "Float16")? as f32
    ));
    coerce_set!(coerce_float32, Float32, |src, ctx| float(src, "Float32")? as f32);
    coerce_set!(coerce_float64, Float64, |src, ctx| float(src, "Float64")?);

    coerce_set!(coerce_time32, Time32, |src, ctx| {
        let unit = time_unit(ctx.field());
        time32_native(src, unit)?
    });
    coerce_set!(coerce_time64, Time64, |src, ctx| {
        let unit = time_unit(ctx.field());
        time64_native(src, unit)?
    });
    coerce_set!(coerce_duration, Duration, |src, ctx| {
        let unit = match ctx.field().data_type() {
            DataType::Duration(u) => *u,
            _ => unreachable!(),
        };
        duration_value(src, unit)?
    });

    #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
    coerce_set!(coerce_decimal32, Decimal32, |src, ctx| {
        let (p, s) = decimal_params(ctx.field());
        parse_decimal_type::<Decimal32Type>(src, p, s)?
    });
    #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
    coerce_set!(coerce_decimal64, Decimal64, |src, ctx| {
        let (p, s) = decimal_params(ctx.field());
        parse_decimal_type::<Decimal64Type>(src, p, s)?
    });
    coerce_set!(coerce_decimal128, Decimal128, |src, ctx| {
        let (p, s) = decimal_params(ctx.field());
        parse_decimal_type::<Decimal128Type>(src, p, s)?
    });
    coerce_set!(coerce_decimal256, Decimal256, |src, ctx| {
        let (p, s) = decimal_params(ctx.field());
        parse_decimal_type::<Decimal256Type>(src, p, s)?
    });

    // The rest read policy off `self`, which a macro body can't carry (hygiene),
    // so they're written out; all follow the same null-then-stage shape.
    fn coerce_utf8(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::Utf8>,
    ) -> Coerced<JsonEncodeError> {
        if let Some(done) = stage_if_null(src, ctx) {
            return done;
        }
        let value = self.utf8_native(src)?;
        Ok(ctx.set(value))
    }

    fn coerce_largeutf8(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::LargeUtf8>,
    ) -> Coerced<JsonEncodeError> {
        if let Some(done) = stage_if_null(src, ctx) {
            return done;
        }
        let value = self.utf8_native(src)?;
        Ok(ctx.set(value))
    }

    fn coerce_utf8view(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::Utf8View>,
    ) -> Coerced<JsonEncodeError> {
        if let Some(done) = stage_if_null(src, ctx) {
            return done;
        }
        let value = self.utf8_native(src)?;
        Ok(ctx.set(value))
    }

    fn coerce_binary(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::Binary>,
    ) -> Coerced<JsonEncodeError> {
        if let Some(done) = stage_if_null(src, ctx) {
            return done;
        }
        let value = self.binary_bytes(src, "Binary")?.into_boxed_slice();
        Ok(ctx.set(value))
    }

    fn coerce_largebinary(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::LargeBinary>,
    ) -> Coerced<JsonEncodeError> {
        if let Some(done) = stage_if_null(src, ctx) {
            return done;
        }
        let value = self.binary_bytes(src, "LargeBinary")?.into_boxed_slice();
        Ok(ctx.set(value))
    }

    fn coerce_binaryview(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::BinaryView>,
    ) -> Coerced<JsonEncodeError> {
        if let Some(done) = stage_if_null(src, ctx) {
            return done;
        }
        let value = self.binary_bytes(src, "BinaryView")?.into_boxed_slice();
        Ok(ctx.set(value))
    }

    fn coerce_fixedsizebinary(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::FixedSizeBinary>,
    ) -> Coerced<JsonEncodeError> {
        if let Some(done) = stage_if_null(src, ctx) {
            return done;
        }
        let size = match ctx.field().data_type() {
            DataType::FixedSizeBinary(n) => *n,
            _ => unreachable!(),
        };
        let bytes = self.binary_bytes(src, "FixedSizeBinary")?;
        if bytes.len() != size as usize {
            return Err(unexpected("FixedSizeBinary", src));
        }
        Ok(ctx.set(bytes))
    }

    fn coerce_date32(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::Date32>,
    ) -> Coerced<JsonEncodeError> {
        if let Some(done) = stage_if_null(src, ctx) {
            return done;
        }
        let value = date32_native(src, &self.date_format)?;
        Ok(ctx.set(value))
    }

    fn coerce_date64(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::Date64>,
    ) -> Coerced<JsonEncodeError> {
        if let Some(done) = stage_if_null(src, ctx) {
            return done;
        }
        let value = date64_native(src, &self.date_format)?;
        Ok(ctx.set(value))
    }

    fn coerce_timestamp(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::Timestamp>,
    ) -> Coerced<JsonEncodeError> {
        if let Some(done) = stage_if_null(src, ctx) {
            return done;
        }
        let unit = match ctx.field().data_type() {
            DataType::Timestamp(u, _) => *u,
            _ => unreachable!(),
        };
        let value = self.timestamp_native(src, unit)?;
        Ok(ctx.set(value))
    }

    fn coerce_interval(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::Interval>,
    ) -> Coerced<JsonEncodeError> {
        if let Some(done) = stage_if_null(src, ctx) {
            return done;
        }
        let unit = match ctx.field().data_type() {
            DataType::Interval(u) => *u,
            _ => unreachable!(),
        };
        let value = self.interval_native(src, unit)?;
        Ok(ctx.set(value))
    }

    fn coerce_list(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::List>,
    ) -> Coerced<JsonEncodeError> {
        if let Some(done) = stage_if_null(src, ctx) {
            return done;
        }
        let value = {
            let DataType::List(child) = ctx.field().data_type() else {
                unreachable!()
            };
            self.list_native(child, src)?
        };
        Ok(ctx.set(value))
    }

    fn coerce_largelist(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::LargeList>,
    ) -> Coerced<JsonEncodeError> {
        if let Some(done) = stage_if_null(src, ctx) {
            return done;
        }
        let value = {
            let DataType::LargeList(child) = ctx.field().data_type() else {
                unreachable!()
            };
            self.list_native(child, src)?
        };
        Ok(ctx.set(value))
    }

    fn coerce_fixedsizelist(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::FixedSizeList>,
    ) -> Coerced<JsonEncodeError> {
        if let Some(done) = stage_if_null(src, ctx) {
            return done;
        }
        let (child, size) = match ctx.field().data_type() {
            DataType::FixedSizeList(f, n) => (f.clone(), *n),
            _ => unreachable!(),
        };
        let value = self.fixed_list_native(&child, size, src)?;
        Ok(ctx.set(value))
    }

    fn coerce_struct(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::Struct>,
    ) -> Coerced<JsonEncodeError> {
        if let Some(done) = stage_if_null(src, ctx) {
            return done;
        }
        let value = {
            let DataType::Struct(fields) = ctx.field().data_type() else {
                unreachable!()
            };
            self.struct_native(fields, src)?
        };
        Ok(ctx.set(value))
    }

    fn coerce_map(
        &self,
        src: &Value,
        ctx: &mut Ctx<'_, types::Map>,
    ) -> Coerced<JsonEncodeError> {
        if let Some(done) = stage_if_null(src, ctx) {
            return done;
        }
        let value = {
            let DataType::Map(entry, _) = ctx.field().data_type() else {
                unreachable!()
            };
            self.map_native(entry, src)?
        };
        Ok(ctx.set(value))
    }
}

impl JsonCodec {
    /// Build the [`AnyValue`] for a non-null nested child of type `dt`. The
    /// fusion of the old datatype dispatch and value coercion, recursing for
    /// containers.
    fn encode_any(&self, dt: &DataType, v: &Value) -> Result<AnyValue, JsonEncodeError> {
        use DataType as D;
        Ok(match dt {
            D::Null => return Err(unexpected("Null", v)),
            D::Boolean => AnyValue::Boolean(bool_native(v)?),
            D::Int8 => AnyValue::Int8(signed(v, "Int8")?),
            D::Int16 => AnyValue::Int16(signed(v, "Int16")?),
            D::Int32 => AnyValue::Int32(signed(v, "Int32")?),
            D::Int64 => AnyValue::Int64(signed(v, "Int64")?),
            D::UInt8 => AnyValue::UInt8(unsigned(v, "UInt8")?),
            D::UInt16 => AnyValue::UInt16(unsigned(v, "UInt16")?),
            D::UInt32 => AnyValue::UInt32(unsigned(v, "UInt32")?),
            D::UInt64 => AnyValue::UInt64(unsigned(v, "UInt64")?),
            D::Float16 => AnyValue::Float16(half::f16::from_f32(float(v, "Float16")? as f32)),
            D::Float32 => AnyValue::Float32(float(v, "Float32")? as f32),
            D::Float64 => AnyValue::Float64(float(v, "Float64")?),
            D::Utf8 => AnyValue::Utf8(self.utf8_native(v)?),
            D::LargeUtf8 => AnyValue::LargeUtf8(self.utf8_native(v)?),
            D::Utf8View => AnyValue::Utf8View(self.utf8_native(v)?),
            D::Binary => AnyValue::Binary(self.binary_bytes(v, "Binary")?.into_boxed_slice()),
            D::LargeBinary => {
                AnyValue::LargeBinary(self.binary_bytes(v, "LargeBinary")?.into_boxed_slice())
            }
            D::BinaryView => {
                AnyValue::BinaryView(self.binary_bytes(v, "BinaryView")?.into_boxed_slice())
            }
            D::FixedSizeBinary(size) => {
                let bytes = self.binary_bytes(v, "FixedSizeBinary")?;
                if bytes.len() != *size as usize {
                    return Err(unexpected("FixedSizeBinary", v));
                }
                AnyValue::FixedSizeBinary(bytes)
            }
            D::Date32 => AnyValue::Date32(date32_native(v, &self.date_format)?),
            D::Date64 => AnyValue::Date64(date64_native(v, &self.date_format)?),
            D::Time32(unit) => AnyValue::Time32(time32_native(v, *unit)?),
            D::Time64(unit) => AnyValue::Time64(time64_native(v, *unit)?),
            D::Timestamp(unit, _) => AnyValue::Timestamp(self.timestamp_native(v, *unit)?),
            D::Duration(unit) => AnyValue::Duration(duration_value(v, *unit)?),
            D::Interval(unit) => AnyValue::Interval(self.interval_native(v, *unit)?),
            #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
            D::Decimal32(p, s) => AnyValue::Decimal32(parse_decimal_type::<Decimal32Type>(v, *p, *s)?),
            #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
            D::Decimal64(p, s) => AnyValue::Decimal64(parse_decimal_type::<Decimal64Type>(v, *p, *s)?),
            D::Decimal128(p, s) => {
                AnyValue::Decimal128(parse_decimal_type::<Decimal128Type>(v, *p, *s)?)
            }
            D::Decimal256(p, s) => {
                AnyValue::Decimal256(parse_decimal_type::<Decimal256Type>(v, *p, *s)?)
            }
            D::List(f) => AnyValue::List(self.list_native(f, v)?),
            D::LargeList(f) => AnyValue::LargeList(self.list_native(f, v)?),
            D::FixedSizeList(f, size) => {
                AnyValue::FixedSizeList(self.fixed_list_native(f, *size, v)?)
            }
            D::Struct(fields) => AnyValue::Struct(self.struct_native(fields, v)?),
            D::Map(entry, _) => AnyValue::Map(self.map_native(entry, v)?),
            other => return Err(JsonEncodeError::UnsupportedType(other.clone())),
        })
    }

    fn utf8_native(&self, v: &Value) -> Result<Box<str>, JsonEncodeError> {
        match v {
            Value::String(s) => Ok(s.as_str().into()),
            other if self.stringify_fallback => Ok(serde_json::to_string(other)?.into_boxed_str()),
            other => Err(unexpected("Utf8", other)),
        }
    }

    fn binary_bytes(&self, v: &Value, expected: &'static str) -> Result<Vec<u8>, JsonEncodeError> {
        match v {
            Value::String(s) => {
                let mut out = Vec::new();
                decode_binary_string(s, self.binary_strings, &mut out)?;
                Ok(out)
            }
            Value::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                stage_byte_array(arr, v, &mut out)?;
                Ok(out)
            }
            other => Err(unexpected(expected, other)),
        }
    }

    fn timestamp_native(&self, v: &Value, unit: TimeUnit) -> Result<i64, JsonEncodeError> {
        let str_div = unit_nanos(unit);
        match v {
            Value::String(s) => {
                let nanos = string_to_timestamp_nanos(s)
                    .map_err(|e| JsonEncodeError::InvalidTimestamp(e.to_string()))?;
                Ok(nanos.div_euclid(str_div))
            }
            Value::Number(n) => {
                numeric_timestamp(n, str_div, NumericPlan::resolve(self.numeric_timestamps, unit))
            }
            other => Err(unexpected("Timestamp", other)),
        }
    }

    fn interval_native(
        &self,
        v: &Value,
        unit: IntervalUnit,
    ) -> Result<IntervalState, JsonEncodeError> {
        match unit {
            IntervalUnit::YearMonth => match v {
                Value::Object(obj) => {
                    check_keys(obj, &["years", "months"], self.lenient_interval_keys)?;
                    let years = component_i32(obj, "years")?;
                    let months = component_i32(obj, "months")?;
                    let total = years
                        .checked_mul(12)
                        .and_then(|y| y.checked_add(months))
                        .ok_or_else(|| {
                            JsonEncodeError::InvalidInterval("interval months out of range".into())
                        })?;
                    Ok(IntervalState::YearMonth(total))
                }
                Value::Number(n) => {
                    let months =
                        n.as_i64().and_then(|i| i32::try_from(i).ok()).ok_or_else(|| {
                            JsonEncodeError::InvalidInterval(format!(
                                "total months {n} is not a valid i32"
                            ))
                        })?;
                    Ok(IntervalState::YearMonth(months))
                }
                other => Err(unexpected("Interval(YearMonth)", other)),
            },
            IntervalUnit::DayTime => match v {
                Value::Object(obj) => {
                    check_keys(obj, &["days", "milliseconds"], self.lenient_interval_keys)?;
                    let days = component_i32(obj, "days")?;
                    let millis = component_i32(obj, "milliseconds")?;
                    Ok(IntervalState::DayTime(IntervalDayTimeType::make_value(days, millis)))
                }
                other => Err(unexpected("Interval(DayTime)", other)),
            },
            IntervalUnit::MonthDayNano => match v {
                Value::Object(obj) => {
                    check_keys(
                        obj,
                        &["months", "days", "nanoseconds"],
                        self.lenient_interval_keys,
                    )?;
                    let months = component_i32(obj, "months")?;
                    let days = component_i32(obj, "days")?;
                    let nanos = component_i64(obj, "nanoseconds")?;
                    Ok(IntervalState::MonthDayNano(IntervalMonthDayNanoType::make_value(
                        months, days, nanos,
                    )))
                }
                other => Err(unexpected("Interval(MonthDayNano)", other)),
            },
        }
    }

    fn list_native(
        &self,
        child: &Field,
        v: &Value,
    ) -> Result<Vec<Option<AnyValue>>, JsonEncodeError> {
        let Value::Array(arr) = v else {
            return Err(unexpected("List", v));
        };
        self.list_items(child, arr)
    }

    fn fixed_list_native(
        &self,
        child: &Field,
        size: i32,
        v: &Value,
    ) -> Result<Vec<Option<AnyValue>>, JsonEncodeError> {
        let Value::Array(arr) = v else {
            return Err(unexpected("FixedSizeList", v));
        };
        if arr.len() != size as usize {
            return Err(unexpected("FixedSizeList", v));
        }
        self.list_items(child, arr)
    }

    fn list_items(
        &self,
        child: &Field,
        arr: &[Value],
    ) -> Result<Vec<Option<AnyValue>>, JsonEncodeError> {
        let child_dt = child.data_type();
        let nullable = child.is_nullable();
        let mut items = Vec::with_capacity(arr.len());
        for elem in arr {
            if elem.is_null() {
                if !nullable {
                    return Err(JsonEncodeError::UnexpectedNull);
                }
                items.push(None);
            } else {
                items.push(Some(self.encode_any(child_dt, elem)?));
            }
        }
        Ok(items)
    }

    fn struct_native(
        &self,
        fields: &Fields,
        v: &Value,
    ) -> Result<Vec<Option<AnyValue>>, JsonEncodeError> {
        let Value::Object(map) = v else {
            return Err(unexpected("Struct", v));
        };
        let mut cells = Vec::with_capacity(fields.len());
        for f in fields {
            let cv = map.get(f.name()).unwrap_or(&Value::Null);
            if cv.is_null() {
                if !f.is_nullable() {
                    return Err(in_key(f.name(), JsonEncodeError::UnexpectedNull));
                }
                cells.push(None);
            } else {
                cells.push(Some(
                    self.encode_any(f.data_type(), cv).map_err(|e| in_key(f.name(), e))?,
                ));
            }
        }
        Ok(cells)
    }

    fn map_native(
        &self,
        entry: &Field,
        v: &Value,
    ) -> Result<Vec<(String, Option<AnyValue>)>, JsonEncodeError> {
        let Value::Object(obj) = v else {
            return Err(unexpected("Map", v));
        };
        let DataType::Struct(entry_fields) = entry.data_type() else {
            return Err(JsonEncodeError::UnsupportedType(entry.data_type().clone()));
        };
        let value_field = &entry_fields[1];
        let value_dt = value_field.data_type();
        let nullable = value_field.is_nullable();
        let mut entries = Vec::with_capacity(obj.len());
        for (key, ev) in obj {
            if ev.is_null() {
                if !nullable {
                    return Err(in_key(key, JsonEncodeError::UnexpectedNull));
                }
                entries.push((key.clone(), None));
            } else {
                entries.push((
                    key.clone(),
                    Some(self.encode_any(value_dt, ev).map_err(|e| in_key(key, e))?),
                ));
            }
        }
        Ok(entries)
    }
}

/// How a `Json::Number` maps into a timestamp column, resolved against the unit.
#[derive(Debug, Clone, Copy)]
enum NumericPlan {
    Raw,
    Scaled { mul: i64, div: i64, src_ns: i64 },
    Reject,
}

impl NumericPlan {
    fn resolve(policy: Numeric, target: TimeUnit) -> Self {
        match policy {
            Numeric::ColumnUnit => NumericPlan::Raw,
            Numeric::Unit(src) => {
                let (src_ns, dst_ns) = (unit_nanos(src), unit_nanos(target));
                let (mul, div) = scale_factors(src_ns, dst_ns);
                NumericPlan::Scaled { mul, div, src_ns }
            }
            Numeric::Reject => NumericPlan::Reject,
        }
    }
}

/* --------------------------- field-shape readers --------------------------- */

fn time_unit(field: &Field) -> TimeUnit {
    match field.data_type() {
        DataType::Time32(u) | DataType::Time64(u) => *u,
        _ => unreachable!(),
    }
}

fn decimal_params(field: &Field) -> (u8, i8) {
    match field.data_type() {
        DataType::Decimal128(p, s) | DataType::Decimal256(p, s) => (*p, *s),
        #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
        DataType::Decimal32(p, s) | DataType::Decimal64(p, s) => (*p, *s),
        _ => unreachable!(),
    }
}

/* -------------------------------- scalars ------------------------------- */

fn bool_native(v: &Value) -> Result<bool, JsonEncodeError> {
    match v {
        Value::Bool(b) => Ok(*b),
        other => Err(unexpected("Boolean", other)),
    }
}

fn signed<T: TryFrom<i64>>(v: &Value, expected: &'static str) -> Result<T, JsonEncodeError> {
    match v {
        Value::Number(n) => n.as_i64().and_then(|i| T::try_from(i).ok()),
        _ => None,
    }
    .ok_or_else(|| unexpected(expected, v))
}

fn unsigned<T: TryFrom<u64>>(v: &Value, expected: &'static str) -> Result<T, JsonEncodeError> {
    match v {
        Value::Number(n) => n.as_u64().and_then(|i| T::try_from(i).ok()),
        _ => None,
    }
    .ok_or_else(|| unexpected(expected, v))
}

fn float(v: &Value, expected: &'static str) -> Result<f64, JsonEncodeError> {
    match v {
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
    .ok_or_else(|| unexpected(expected, v))
}

/* ------------------------------ timestamps ------------------------------ */

fn numeric_timestamp(
    n: &serde_json::Number,
    dst_ns: i64,
    plan: NumericPlan,
) -> Result<i64, JsonEncodeError> {
    if let Some(i) = n.as_i64() {
        return match plan {
            NumericPlan::Raw => Ok(i),
            NumericPlan::Scaled { mul, div, .. } => rescale(i, mul, div),
            NumericPlan::Reject => Err(JsonEncodeError::InvalidTimestamp(
                "numeric timestamps are rejected by the JsonCodec".into(),
            )),
        };
    }
    if let Some(f) = n.as_f64() {
        let src_ns = match plan {
            NumericPlan::Scaled { src_ns, .. } => src_ns,
            NumericPlan::Raw | NumericPlan::Reject => {
                return Err(JsonEncodeError::InvalidTimestamp(format!(
                    "fractional timestamp {f} is ambiguous; set numeric to Unit(..)"
                )));
            }
        };
        let nanos = f * src_ns as f64;
        if !nanos.is_finite() || nanos <= (i64::MIN as f64) || nanos >= (i64::MAX as f64) {
            return Err(JsonEncodeError::InvalidTimestamp(format!("timestamp {f} out of range")));
        }
        return Ok((nanos as i64).div_euclid(dst_ns));
    }
    Err(JsonEncodeError::InvalidTimestamp("invalid timestamp number".into()))
}

fn scale_factors(src_ns: i64, dst_ns: i64) -> (i64, i64) {
    if src_ns >= dst_ns {
        (src_ns / dst_ns, 1)
    } else {
        (1, dst_ns / src_ns)
    }
}

fn rescale(v: i64, mul: i64, div: i64) -> Result<i64, JsonEncodeError> {
    let v = if mul != 1 {
        v.checked_mul(mul)
            .ok_or_else(|| JsonEncodeError::InvalidTimestamp(format!("timestamp {v} out of range")))?
    } else {
        v
    };
    Ok(if div != 1 { v.div_euclid(div) } else { v })
}

fn unit_nanos(unit: TimeUnit) -> i64 {
    match unit {
        TimeUnit::Second => 1_000_000_000,
        TimeUnit::Millisecond => 1_000_000,
        TimeUnit::Microsecond => 1_000,
        TimeUnit::Nanosecond => 1,
    }
}

/* -------------------------------- dates -------------------------------- */

fn epoch() -> chrono::NaiveDate {
    chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap()
}

fn date32_native(v: &Value, fmt: &DateFormat) -> Result<i32, JsonEncodeError> {
    let date = parse_date(v, fmt)?;
    Ok((date - epoch()).num_days() as i32)
}

fn date64_native(v: &Value, fmt: &DateFormat) -> Result<i64, JsonEncodeError> {
    let date = parse_date(v, fmt)?;
    Ok((date - epoch()).num_days() * 86_400_000)
}

fn parse_date(v: &Value, fmt: &DateFormat) -> Result<chrono::NaiveDate, JsonEncodeError> {
    match v {
        Value::String(s) => match fmt {
            DateFormat::Iso8601 => chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d").map_err(|_| {
                JsonEncodeError::InvalidDate(format!(
                    "'{s}' is not an ISO 8601 date (%Y-%m-%d); use DateFormat::Custom for other formats"
                ))
            }),
            DateFormat::Custom(fmts) => fmts
                .iter()
                .find_map(|f| chrono::NaiveDate::parse_from_str(s, f).ok())
                .ok_or_else(|| {
                    JsonEncodeError::InvalidDate(format!(
                        "'{s}' matches none of the configured formats"
                    ))
                }),
        },
        Value::Number(n) => {
            let days = n
                .as_i64()
                .ok_or_else(|| JsonEncodeError::InvalidDate("invalid date number".into()))?;
            chrono::NaiveDate::from_num_days_from_ce_opt(days as i32 + 719163)
                .ok_or_else(|| JsonEncodeError::InvalidDate("invalid date value".into()))
        }
        _ => Err(JsonEncodeError::InvalidDate("invalid date format".into())),
    }
}

/* -------------------------------- times -------------------------------- */

fn parse_time(v: &Value) -> Result<chrono::NaiveTime, JsonEncodeError> {
    match v {
        Value::String(s) => chrono::NaiveTime::parse_from_str(s, "%H:%M:%S")
            .or_else(|_| chrono::NaiveTime::parse_from_str(s, "%H:%M:%S%.f"))
            .or_else(|_| chrono::NaiveTime::parse_from_str(s, "%H:%M"))
            .map_err(|e| JsonEncodeError::InvalidTime(format!("failed to parse time: {e}"))),
        Value::Number(n) => {
            let seconds = n
                .as_i64()
                .ok_or_else(|| JsonEncodeError::InvalidTime("invalid time number".into()))?;
            chrono::NaiveTime::from_num_seconds_from_midnight_opt(seconds as u32, 0)
                .ok_or_else(|| JsonEncodeError::InvalidTime("invalid time value".into()))
        }
        _ => Err(JsonEncodeError::InvalidTime("invalid time format".into())),
    }
}

fn time32_native(v: &Value, unit: TimeUnit) -> Result<i32, JsonEncodeError> {
    let time = parse_time(v)?;
    Ok(match unit {
        TimeUnit::Second => time.num_seconds_from_midnight() as i32,
        TimeUnit::Millisecond => {
            (time.num_seconds_from_midnight() * 1000 + time.nanosecond() / 1_000_000) as i32
        }
        _ => unreachable!("Time32 is only Second/Millisecond"),
    })
}

fn time64_native(v: &Value, unit: TimeUnit) -> Result<i64, JsonEncodeError> {
    let time = parse_time(v)?;
    Ok(match unit {
        TimeUnit::Microsecond => {
            time.num_seconds_from_midnight() as i64 * 1_000_000 + (time.nanosecond() / 1000) as i64
        }
        TimeUnit::Nanosecond => {
            time.num_seconds_from_midnight() as i64 * 1_000_000_000 + time.nanosecond() as i64
        }
        _ => unreachable!("Time64 is only Microsecond/Nanosecond"),
    })
}

/* ------------------------------ durations ------------------------------ */

fn duration_value(value: &Value, unit: TimeUnit) -> Result<i64, JsonEncodeError> {
    let invalid = JsonEncodeError::InvalidDuration;

    let (v, src_ns): (i64, i64) = match value {
        Value::Number(n) => {
            let v = n.as_i64().ok_or_else(|| invalid("invalid duration number".into()))?;
            return Ok(v);
        }
        Value::String(s) => {
            let s = s.trim();
            if let Some(rest) = s.strip_prefix("PT").or_else(|| s.strip_prefix("pt")) {
                parse_iso_time_duration(rest)?
            } else {
                let (num, ns) = if let Some(p) = s.strip_suffix("ns") {
                    (p, 1)
                } else if let Some(p) = s.strip_suffix("us").or_else(|| s.strip_suffix("µs")) {
                    (p, 1_000)
                } else if let Some(p) = s.strip_suffix("ms") {
                    (p, 1_000_000)
                } else if let Some(p) = s.strip_suffix('s') {
                    (p, 1_000_000_000)
                } else if let Some(p) = s.strip_suffix('m') {
                    (p, 60 * 1_000_000_000)
                } else if let Some(p) = s.strip_suffix('h') {
                    (p, 3_600 * 1_000_000_000)
                } else {
                    return Err(invalid(format!(
                        "'{s}' has no recognized duration suffix (ns/us/ms/s/m/h) and is not an ISO-8601 PT duration"
                    )));
                };
                let v = num.trim().parse::<i64>().map_err(|e| invalid(format!("'{s}': {e}")))?;
                (v, ns)
            }
        }
        other => return Err(invalid(format!("expected string or number, got {other}"))),
    };

    let dst_ns = unit_nanos(unit);
    if src_ns >= dst_ns {
        v.checked_mul(src_ns / dst_ns)
            .ok_or_else(|| invalid("duration out of range".into()))
    } else {
        let ratio = dst_ns / src_ns;
        if v % ratio != 0 {
            return Err(invalid(format!("duration is not representable in {unit:?} without loss")));
        }
        Ok(v / ratio)
    }
}

fn parse_iso_time_duration(rest: &str) -> Result<(i64, i64), JsonEncodeError> {
    let invalid = JsonEncodeError::InvalidDuration;
    if rest.is_empty() {
        return Err(invalid("empty ISO-8601 duration".into()));
    }
    let mut total_secs: i64 = 0;
    let mut num = String::new();
    for c in rest.chars() {
        if c.is_ascii_digit() || c == '-' {
            num.push(c);
        } else {
            let v = num
                .parse::<i64>()
                .map_err(|e| invalid(format!("ISO-8601 duration component: {e}")))?;
            num.clear();
            let secs_per = match c.to_ascii_uppercase() {
                'H' => 3_600,
                'M' => 60,
                'S' => 1,
                other => {
                    return Err(invalid(format!(
                        "unsupported ISO-8601 duration component '{other}'; calendar components (P1D, P1M, ...) need an Interval column"
                    )));
                }
            };
            total_secs = v
                .checked_mul(secs_per)
                .and_then(|part| total_secs.checked_add(part))
                .ok_or_else(|| invalid("ISO-8601 duration out of range".into()))?;
        }
    }
    if !num.is_empty() {
        return Err(invalid("trailing digits in ISO-8601 duration".into()));
    }
    Ok((total_secs, 1_000_000_000))
}

/* ------------------------------ intervals ------------------------------ */

fn check_keys(
    obj: &serde_json::Map<String, Value>,
    allowed: &[&str],
    lenient: bool,
) -> Result<(), JsonEncodeError> {
    if lenient {
        return Ok(());
    }
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(JsonEncodeError::InvalidInterval(format!(
                "unknown key '{key}'; expected one of {allowed:?}"
            )));
        }
    }
    Ok(())
}

fn component_i32(obj: &serde_json::Map<String, Value>, key: &str) -> Result<i32, JsonEncodeError> {
    component_i64(obj, key).and_then(|v| {
        i32::try_from(v)
            .map_err(|_| JsonEncodeError::InvalidInterval(format!("'{key}' value {v} out of range")))
    })
}

fn component_i64(obj: &serde_json::Map<String, Value>, key: &str) -> Result<i64, JsonEncodeError> {
    match obj.get(key) {
        None => Ok(0),
        Some(v) => v
            .as_i64()
            .ok_or_else(|| JsonEncodeError::InvalidInterval(format!("'{key}' must be an integer"))),
    }
}

/* ------------------------------- binary -------------------------------- */

fn decode_binary_string(
    s: &str,
    mode: BinaryStrings,
    out: &mut Vec<u8>,
) -> Result<(), JsonEncodeError> {
    match mode {
        BinaryStrings::Base64 => {
            use base64::Engine as _;
            let decoded = base64::engine::general_purpose::STANDARD.decode(s).map_err(|e| {
                JsonEncodeError::InvalidBinary(format!(
                    "invalid base64: {e} (set binary_strings to Utf8Bytes or Hex for other encodings)"
                ))
            })?;
            out.extend_from_slice(&decoded);
        }
        BinaryStrings::Utf8Bytes => out.extend_from_slice(s.as_bytes()),
        BinaryStrings::Hex => {
            if !s.len().is_multiple_of(2) {
                return Err(JsonEncodeError::InvalidBinary("odd-length hex string".into()));
            }
            for pair in s.as_bytes().as_chunks::<2>().0 {
                let hi = (pair[0] as char).to_digit(16);
                let lo = (pair[1] as char).to_digit(16);
                match (hi, lo) {
                    (Some(hi), Some(lo)) => out.push((hi * 16 + lo) as u8),
                    _ => {
                        return Err(JsonEncodeError::InvalidBinary(format!(
                            "invalid hex byte '{}{}'",
                            pair[0] as char, pair[1] as char
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

fn stage_byte_array(arr: &[Value], whole: &Value, out: &mut Vec<u8>) -> Result<(), JsonEncodeError> {
    for v in arr {
        let byte = v
            .as_u64()
            .and_then(|n| u8::try_from(n).ok())
            .ok_or_else(|| unexpected("Binary", whole))?;
        out.push(byte);
    }
    Ok(())
}

/* ------------------------------- decimals ------------------------------- */

fn parse_decimal_type<T: DecimalType>(
    v: &Value,
    precision: u8,
    scale: i8,
) -> Result<T::Native, JsonEncodeError> {
    match v {
        Value::String(s) => {
            parse_decimal::<T>(s, precision, scale).map_err(JsonEncodeError::InvalidDecimal)
        }
        Value::Number(n) => {
            let mut buf = String::new();
            write!(buf, "{n}").expect("formatting a Number into a String cannot fail");
            parse_decimal::<T>(&buf, precision, scale).map_err(JsonEncodeError::InvalidDecimal)
        }
        other => Err(unexpected("Decimal", other)),
    }
}
