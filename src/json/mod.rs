use std::sync::Arc;

use arrow::array::{ArrayBuilder, ArrayRef, RecordBatch};
use arrow::datatypes::{DataType as DT, Field, IntervalUnit, Schema, TimeUnit};
use arrow::error::ArrowError;
use base64::Engine;
use chrono::{FixedOffset, NaiveDateTime, TimeZone, Timelike};
use half::f16;
use serde_json::Value as Json;

use crate::core::{
    EncodeBuilder as EB, FieldBatchEncoder, FieldEncoder, FieldEncoderFactory, RowBatcher,
};

mod error;
use error::*;

pub struct JsonEncoder<I> {
    inner: FieldBatchEncoder<JsonFieldEncoder, I, Json>,
}

impl<I> JsonEncoder<I>
where I: Iterator<Item = Json>
{
    pub fn from_schema(
        schema: Arc<Schema>, values: I, batch_size: usize, capacity: usize,
    ) -> Result<Self, JsonEncodeError> {
        let inner = FieldBatchEncoder::<JsonFieldEncoder, I, Json>::from_schema(
            schema, values, batch_size, capacity,
        )?;
        Ok(Self { inner })
    }

    pub fn into_inner(self) -> (RowBatcher<JsonFieldEncoder, Json>, I) {
        self.inner.into_inner()
    }
}

impl<I> Iterator for JsonEncoder<I>
where
    I: Iterator<Item = Json>,
    JsonFieldEncoder: crate::core::FieldEncoderFactory<Json, Error = JsonEncodeError>,
    JsonEncodeError: From<ArrowError>,
{
    type Item = Result<RecordBatch, JsonEncodeError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }
}

/// Per-column encoder for `serde_json::Value` rows.
pub struct JsonFieldEncoder {
    field: Arc<Field>,
    builder: EB,
}

impl FieldEncoder<Json> for JsonFieldEncoder {
    type Error = JsonEncodeError;

    fn append(&mut self, row: &Json) -> Result<(), Self::Error> {
        append_json(&mut self.builder, &self.field, row)
    }

    fn finish(&mut self) -> ArrayRef {
        ArrayBuilder::finish(&mut self.builder)
    }
}

impl FieldEncoderFactory<Json> for JsonFieldEncoder {
    fn for_field(field: &Arc<Field>, capacity: usize) -> Result<Self, Self::Error> {
        let builder = EB::try_with_capacity(field.data_type(), capacity)?;
        Ok(Self {
            field: field.clone(),
            builder,
        })
    }
}

/// Appends a JSON value to the appropriate Arrow builder based on the field's data type.
pub fn append_json(
    encoder: &mut EB, field: &Arc<Field>, row: &Json,
) -> Result<(), JsonEncodeError> {
    let ctx = ErrorContext::new(field, row);
    let obj = row
        .as_object()
        .ok_or_else(|| ctx.data(DataErrorKind::TypeMismatch, "object".to_string()))?;
    let value = obj.get(field.name()).unwrap_or(&Json::Null);

    append_json_value(ctx.next(field.name(), field, value), encoder, field, value)
}

/// Internal function to append a JSON value that's already been extracted from the row object
fn append_json_value(
    ctx: ErrorContext<'_>, encoder: &mut EB, field: &Arc<Field>, value: &Json,
) -> Result<(), JsonEncodeError> {
    use DataErrorKind::*;

    // Null handling first
    if value.is_null() {
        if !field.is_nullable() {
            return Err(ctx.data(NullNotAllowed, "null"));
        }
        encoder.append_null();
        return Ok(());
    }

    match (encoder, field.data_type(), value) {
        (EB::Null(b), DT::Null, Json::Null) => {
            b.append_null();
            Ok(())
        }
        (EB::Bool(b), DT::Boolean, Json::Bool(v)) => {
            b.append_value(*v);
            Ok(())
        }
        // Signed integers
        (EB::I8(b), DT::Int8, Json::Number(n)) => {
            let val = n.as_i64().ok_or_else(|| ctx.data(Conversion, "i64"))?;
            if val < i8::MIN as i64 || val > i8::MAX as i64 {
                return Err(ctx.data(OutOfBounds, "i8"));
            }
            b.append_value(val as i8);
            Ok(())
        }
        (EB::I16(b), DT::Int16, Json::Number(n)) => {
            let val = n.as_i64().ok_or_else(|| ctx.data(Conversion, "i64"))?;
            if val < i16::MIN as i64 || val > i16::MAX as i64 {
                return Err(ctx.data(OutOfBounds, "i16"));
            }
            b.append_value(val as i16);
            Ok(())
        }
        (EB::I32(b), DT::Int32, Json::Number(n)) => {
            let val = n.as_i64().ok_or_else(|| ctx.data(Conversion, "i64"))?;
            if val < i32::MIN as i64 || val > i32::MAX as i64 {
                return Err(ctx.data(OutOfBounds, "i32"));
            }
            b.append_value(val as i32);
            Ok(())
        }
        (EB::I64(b), DT::Int64, Json::Number(n)) => {
            b.append_value(n.as_i64().ok_or_else(|| ctx.data(Conversion, "i64"))?);
            Ok(())
        }
        // Unsigned integers
        (EB::UI8(b), DT::UInt8, Json::Number(n)) => {
            let val = n.as_u64().ok_or_else(|| ctx.data(Conversion, "u64"))?;
            if val > u8::MAX as u64 {
                return Err(ctx.data(OutOfBounds, "u8"));
            }
            b.append_value(val as u8);
            Ok(())
        }
        (EB::UI16(b), DT::UInt16, Json::Number(n)) => {
            let val = n.as_u64().ok_or_else(|| ctx.data(Conversion, "u64"))?;
            if val > u16::MAX as u64 {
                return Err(ctx.data(OutOfBounds, "u16"));
            }
            b.append_value(val as u16);
            Ok(())
        }
        (EB::UI32(b), DT::UInt32, Json::Number(n)) => {
            let val = n.as_u64().ok_or_else(|| ctx.data(Conversion, "u64"))?;
            if val > u32::MAX as u64 {
                return Err(ctx.data(OutOfBounds, "u32"));
            }
            b.append_value(val as u32);
            Ok(())
        }
        (EB::UI64(b), DT::UInt64, Json::Number(n)) => {
            b.append_value(n.as_u64().ok_or_else(|| ctx.data(Conversion, "u64"))?);
            Ok(())
        }
        // Floats
        (EB::F16(b), DT::Float16, Json::Number(n)) => {
            b.append_value(f16::from_f64(
                n.as_f64().ok_or_else(|| ctx.data(Conversion, "f64"))?,
            ));
            Ok(())
        }
        (EB::F32(b), DT::Float32, Json::Number(n)) => {
            b.append_value(n.as_f64().ok_or_else(|| ctx.data(Conversion, "f64"))? as f32);
            Ok(())
        }
        (EB::F64(b), DT::Float64, Json::Number(n)) => {
            b.append_value(n.as_f64().ok_or_else(|| ctx.data(Conversion, "f64"))?);
            Ok(())
        }

        // Timestamp types
        (EB::TsSecond(b), DT::Timestamp(TimeUnit::Second, _tz), v) => {
            let dt = parse_timestamp_from_json(&ctx, v)?;
            b.append_value(dt.timestamp());
            Ok(())
        }
        (EB::TsMs(b), DT::Timestamp(TimeUnit::Millisecond, _tz), v) => {
            let dt = parse_timestamp_from_json(&ctx, v)?;
            b.append_value(dt.timestamp_millis());
            Ok(())
        }
        (EB::TsMicro(b), DT::Timestamp(TimeUnit::Microsecond, _tz), v) => {
            let dt = parse_timestamp_from_json(&ctx, v)?;
            b.append_value(dt.timestamp_micros());
            Ok(())
        }
        (EB::TsNano(b), DT::Timestamp(TimeUnit::Nanosecond, _tz), v) => {
            let dt = parse_timestamp_from_json(&ctx, v)?;
            b.append_value(dt.timestamp_nanos_opt().unwrap_or(0));
            Ok(())
        }

        // Date types
        (EB::Date32(b), DT::Date32, v) => {
            let date = parse_date_from_json(&ctx, v)?;
            let days_since_epoch =
                (date - chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap()).num_days();
            b.append_value(days_since_epoch as i32);
            Ok(())
        }
        (EB::Date64(b), DT::Date64, v) => {
            let date = parse_date_from_json(&ctx, v)?;
            let millis_since_epoch = (date - chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap())
                .num_days()
                * 86_400_000;
            b.append_value(millis_since_epoch);
            Ok(())
        }

        // Time types
        (EB::Time32Second(b), DT::Time32(TimeUnit::Second), v) => {
            let time = parse_time_from_json(&ctx, v)?;
            let seconds_since_midnight = time.num_seconds_from_midnight();
            b.append_value(seconds_since_midnight as i32);
            Ok(())
        }
        (EB::Time32Ms(b), DT::Time32(TimeUnit::Millisecond), v) => {
            let time = parse_time_from_json(&ctx, v)?;
            let millis_since_midnight =
                time.num_seconds_from_midnight() * 1000 + (time.nanosecond() / 1_000_000);
            b.append_value(millis_since_midnight as i32);
            Ok(())
        }
        (EB::Time64Micro(b), DT::Time64(TimeUnit::Microsecond), v) => {
            let time = parse_time_from_json(&ctx, v)?;
            let micros_since_midnight = time.num_seconds_from_midnight() as i64 * 1_000_000
                + (time.nanosecond() / 1000) as i64;
            b.append_value(micros_since_midnight);
            Ok(())
        }
        (EB::Time64Nano(b), DT::Time64(TimeUnit::Nanosecond), v) => {
            let time = parse_time_from_json(&ctx, v)?;
            let nanos_since_midnight =
                time.num_seconds_from_midnight() as i64 * 1_000_000_000 + time.nanosecond() as i64;
            b.append_value(nanos_since_midnight);
            Ok(())
        }

        // Duration types
        (EB::DurationSecond(b), DT::Duration(TimeUnit::Second), v) => {
            let duration_secs = parse_duration_from_json(&ctx, v)?;
            b.append_value(duration_secs);
            Ok(())
        }
        (EB::DurationMs(b), DT::Duration(TimeUnit::Millisecond), v) => {
            let duration_secs = parse_duration_from_json(&ctx, v)?;
            b.append_value(duration_secs * 1000);
            Ok(())
        }
        (EB::DurationMicro(b), DT::Duration(TimeUnit::Microsecond), v) => {
            let duration_secs = parse_duration_from_json(&ctx, v)?;
            b.append_value(duration_secs * 1_000_000);
            Ok(())
        }
        (EB::DurationNano(b), DT::Duration(TimeUnit::Nanosecond), v) => {
            let duration_secs = parse_duration_from_json(&ctx, v)?;
            b.append_value(duration_secs * 1_000_000_000);
            Ok(())
        }

        // Interval types
        (EB::IntervalYearMonth(b), DT::Interval(IntervalUnit::YearMonth), Json::Object(obj)) => {
            let years = obj.get("years").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            let months = obj.get("months").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            b.append_value(years * 12 + months);
            Ok(())
        }
        (EB::IntervalYearMonth(b), DT::Interval(IntervalUnit::YearMonth), Json::Number(n)) => {
            // Assume months
            b.append_value(n.as_i64().ok_or_else(|| ctx.data(Conversion, "i64"))? as i32);
            Ok(())
        }
        (EB::IntervalDayTime(b), DT::Interval(IntervalUnit::DayTime), Json::Object(obj)) => {
            let days = obj.get("days").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            let millis = obj
                .get("milliseconds")
                .and_then(|v| v.as_i64())
                .unwrap_or(0) as i32;
            let interval = arrow::datatypes::IntervalDayTimeType::make_value(days, millis);
            b.append_value(interval);
            Ok(())
        }
        (
            EB::IntervalMonthDayNano(b),
            DT::Interval(IntervalUnit::MonthDayNano),
            Json::Object(obj),
        ) => {
            let months = obj.get("months").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            let days = obj.get("days").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            let nanos = obj.get("nanoseconds").and_then(|v| v.as_i64()).unwrap_or(0);
            let interval =
                arrow::datatypes::IntervalMonthDayNanoType::make_value(months, days, nanos);
            b.append_value(interval);
            Ok(())
        }
        // Binary types
        (EB::Binary(b), DT::Binary, Json::String(s)) => {
            // Base64 decode or raw bytes from string
            if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(s) {
                b.append_value(&bytes);
            } else {
                // Fall back to raw bytes
                b.append_value(s.as_bytes());
            }
            Ok(())
        }
        (EB::Binary(b), DT::Binary, Json::Array(arr)) => {
            // Array of byte values
            let bytes: Result<Vec<u8>, _> = arr
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|n| if n <= 255 { Some(n as u8) } else { None })
                        .ok_or_else(|| ctx.data(Conversion, "u64"))
                })
                .collect();
            b.append_value(&bytes?);
            Ok(())
        }
        (EB::FixedSizeBinary(b), DT::FixedSizeBinary(size), Json::String(s)) => {
            // Base64 decode or raw bytes from string
            let bytes = if let Ok(decoded) = base64::engine::general_purpose::STANDARD.decode(s) {
                decoded
            } else {
                s.as_bytes().to_vec()
            };
            if bytes.len() != *size as usize {
                return Err(ctx.data(OutOfBounds, "size"));
            }
            b.append_value(&bytes)?;
            Ok(())
        }
        (EB::FixedSizeBinary(b), DT::FixedSizeBinary(size), Json::Array(arr)) => {
            // Array of byte values
            if arr.len() != *size as usize {
                return Err(ctx.data(OutOfBounds, "size"));
            }
            let bytes: Result<Vec<u8>, _> = arr
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|n| if n <= 255 { Some(n as u8) } else { None })
                        .ok_or_else(|| ctx.data(Conversion, "u64"))
                })
                .collect();
            b.append_value(&bytes?)?;
            Ok(())
        }
        (EB::LargeBinary(b), DT::LargeBinary, Json::String(s)) => {
            // Base64 decode or raw bytes from string
            if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(s) {
                b.append_value(&bytes);
            } else {
                // Fall back to raw bytes
                b.append_value(s.as_bytes());
            }
            Ok(())
        }
        (EB::LargeBinary(b), DT::LargeBinary, Json::Array(arr)) => {
            // Array of byte values
            let bytes: Result<Vec<u8>, _> = arr
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|n| if n <= 255 { Some(n as u8) } else { None })
                        .ok_or_else(|| ctx.data(Conversion, "u64"))
                })
                .collect();
            b.append_value(&bytes?);
            Ok(())
        }
        (EB::BinaryView(b), DT::BinaryView, Json::String(s)) => {
            // Base64 decode or raw bytes from string
            if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(s) {
                b.append_value(&bytes);
            } else {
                // Fall back to raw bytes
                b.append_value(s.as_bytes());
            }
            Ok(())
        }
        (EB::BinaryView(b), DT::BinaryView, Json::Array(arr)) => {
            // Array of byte values
            let bytes: Result<Vec<u8>, _> = arr
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|n| if n <= 255 { Some(n as u8) } else { None })
                        .ok_or_else(|| ctx.data(Conversion, "u64"))
                })
                .collect();
            b.append_value(&bytes?);
            Ok(())
        }

        // String types
        (EB::Str(b), DT::Utf8, Json::String(s)) => {
            b.append_value(s);
            Ok(())
        }
        (EB::Str(b), DT::Utf8, s) => {
            b.append_value(serde_json::to_string(s).map_err(|_| ctx.data(Serialize, "string"))?);
            Ok(())
        }
        (EB::LargeStr(b), DT::LargeUtf8, Json::String(s)) => {
            b.append_value(s);
            Ok(())
        }
        (EB::LargeStr(b), DT::LargeUtf8, s) => {
            b.append_value(serde_json::to_string(s).map_err(|_| ctx.data(Serialize, "string"))?);
            Ok(())
        }
        (EB::StrView(b), DT::Utf8View, Json::String(s)) => {
            b.append_value(s);
            Ok(())
        }
        (EB::StrView(b), DT::Utf8View, s) => {
            b.append_value(serde_json::to_string(s).map_err(|_| ctx.data(Serialize, "string"))?);
            Ok(())
        }

        // List
        (EB::List(b), DT::List(f), Json::Array(arr)) => {
            let values_b: &mut Box<EB> = b.values();
            for (i, elem) in arr.iter().enumerate() {
                if elem.is_null() {
                    if !f.is_nullable() {
                        return Err(ctx.data(NullNotAllowed, "null"));
                    }
                    values_b.append_null();
                } else {
                    append_json_value(ctx.next(i.to_string(), f, elem), values_b, f, elem)?;
                }
            }
            b.append(true)?;
            Ok(())
        }
        (EB::FixedSizeList(b), DT::FixedSizeList(f, size), Json::Array(arr)) => {
            if arr.len() != *size as usize {
                return Err(ctx.data(OutOfBounds, "size"));
            }
            let values_b: &mut Box<EB> = b.values();
            for (i, elem) in arr.iter().enumerate() {
                if elem.is_null() {
                    if !f.is_nullable() {
                        return Err(ctx.data(NullNotAllowed, "null"));
                    }
                    values_b.append_null();
                } else {
                    append_json_value(ctx.next(i.to_string(), f, elem), values_b, f, elem)?;
                }
            }
            b.append(true)?;
            Ok(())
        }

        // LargeList - same as List but with different builder
        (EB::LargeList(b), DT::LargeList(f), Json::Array(arr)) => {
            let values_b: &mut Box<EB> = b.values();
            for (i, elem) in arr.iter().enumerate() {
                if elem.is_null() {
                    if !f.is_nullable() {
                        return Err(ctx.data(NullNotAllowed, "null"));
                    }
                    values_b.append_null();
                } else {
                    append_json_value(ctx.next(i.to_string(), f, elem), values_b, f, elem)?;
                }
            }
            b.append(true)?;
            Ok(())
        }

        // Decimal types - parse from string or number
        // Decimal32 supported only with Arrow 56+
        #[cfg(feature = "arrow-56")]
        (EB::Decimal32(b), DT::Decimal32(_precision, scale), Json::Number(n)) => {
            let scaled_val = (n.as_f64().ok_or_else(|| ctx.data(Conversion, "f64"))?
                * 10_f64.powi(*scale as i32)) as i32;
            b.append_value(scaled_val);
            Ok(())
        }
        #[cfg(feature = "arrow-56")]
        (EB::Decimal32(b), DT::Decimal32(_precision, scale), Json::String(s)) => {
            let num: f64 = s.parse().map_err(|_| ctx.data(Conversion, "f64"))?;
            let scaled_val = (num * 10_f64.powi(*scale as i32)) as i32;
            b.append_value(scaled_val);
            Ok(())
        }

        (EB::Decimal128(b), DT::Decimal128(_precision, scale), Json::Number(n)) => {
            let scaled_val = (n.as_f64().ok_or_else(|| ctx.data(Conversion, "f64"))?
                * 10_f64.powi(*scale as i32)) as i128;
            b.append_value(scaled_val);
            Ok(())
        }
        (EB::Decimal128(b), DT::Decimal128(_precision, scale), Json::String(s)) => {
            let num: f64 = s.parse().map_err(|_| ctx.data(Conversion, "f64"))?;
            let scaled_val = (num * 10_f64.powi(*scale as i32)) as i128;
            b.append_value(scaled_val);
            Ok(())
        }

        (EB::Decimal256(b), DT::Decimal256(_precision, scale), Json::Number(n)) => {
            use arrow::datatypes::i256;
            let scaled_val = (n.as_f64().ok_or_else(|| ctx.data(Conversion, "f64"))?
                * 10_f64.powi(*scale as i32)) as i128;
            b.append_value(i256::from_i128(scaled_val));
            Ok(())
        }
        (EB::Decimal256(b), DT::Decimal256(_precision, scale), Json::String(s)) => {
            use arrow::datatypes::i256;
            let num: f64 = s.parse().map_err(|_| ctx.data(Conversion, "f64"))?;
            let scaled_val = (num * 10_f64.powi(*scale as i32)) as i128;
            b.append_value(i256::from_i128(scaled_val));
            Ok(())
        }

        // Dictionary - encode string values
        (EB::Dictionary(b), DT::Dictionary(_key_type, _value_type), Json::String(s)) => {
            b.append_value(s)?;
            Ok(())
        }

        // Map - encode as JSON object with key-value pairs
        (EB::Map(b), DT::Map(_field, _sorted), Json::Object(obj)) => {
            for (key, val) in obj {
                b.keys().append_value(key);
                if val.is_null() {
                    b.values().append_null();
                } else {
                    // Extract value field from map field structure
                    if let DT::Map(map_field, _) = field.data_type()
                        && let DT::Struct(struct_fields) = map_field.data_type()
                        && struct_fields.len() >= 2
                    {
                        let value_field = &struct_fields[1];
                        append_json_value(
                            ctx.next(key, value_field, val),
                            b.values(),
                            value_field,
                            val,
                        )?;
                    }
                }
            }
            b.append(true)?;
            Ok(())
        }

        // Struct
        (EB::Struct(b), DT::Struct(fields), Json::Object(map)) => {
            for (i, builder) in b.builders.iter_mut().enumerate() {
                let field = fields.get(i).unwrap();
                let value = map.get(field.name()).unwrap_or(&Json::Null);

                // Check for null and append
                if value.is_null() && !field.is_nullable() {
                    return Err(ctx.data(NullNotAllowed, "null"));
                }

                append_json_value(ctx.next(field.name(), field, value), builder, field, value)?;
            }
            b.append(true);
            Ok(())
        }
        _ => Err(ctx.data(TypeMismatch, "type mismatch")),
    }
}

// Helper functions for parsing date/time values
fn parse_timestamp_from_json(
    ctx: &ErrorContext<'_>, value: &Json,
) -> Result<chrono::DateTime<chrono::FixedOffset>, JsonEncodeError> {
    use DataErrorKind::*;
    match value {
        Json::String(s) => {
            // Try parsing ISO 8601 first, then RFC 2822
            chrono::DateTime::parse_from_rfc3339(s)
                .or_else(|_| chrono::DateTime::parse_from_rfc2822(s))
                .or_else(|_| {
                    NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S%.f")
                        .map(|naive| FixedOffset::east_opt(0).unwrap().from_utc_datetime(&naive))
                })
                .map_err(|_| ctx.data(InvalidTime, "timestamp"))
        }
        Json::Number(n) => {
            let timestamp = n
                .as_i64()
                .ok_or_else(|| ctx.data(InvalidTime, "timestamp"))?;

            // Detect if timestamp is in seconds or milliseconds
            // Timestamps after year 2001 (978307200) in seconds would be > 978307200
            // Timestamps in milliseconds would be much larger (> 978307200000)
            let (secs, nanos) = if timestamp > 1_000_000_000_000 {
                // Likely milliseconds - convert to seconds and nanoseconds
                let millis = timestamp % 1000;
                (timestamp / 1000, (millis * 1_000_000) as u32)
            } else {
                // Likely seconds
                (timestamp, 0)
            };

            chrono::DateTime::from_timestamp(secs, nanos)
                .map(|dt| dt.fixed_offset())
                .ok_or_else(|| ctx.data(InvalidTime, "timestamp"))
        }
        _ => Err(ctx.data(InvalidTime, "timestamp")),
    }
}

fn parse_date_from_json(
    ctx: &ErrorContext<'_>, value: &Json,
) -> Result<chrono::NaiveDate, JsonEncodeError> {
    use DataErrorKind::*;
    match value {
        Json::String(s) => {
            // Try parsing date string
            chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d")
                .or_else(|_| chrono::NaiveDate::parse_from_str(s, "%m/%d/%Y"))
                .or_else(|_| chrono::NaiveDate::parse_from_str(s, "%d/%m/%Y"))
                .map_err(|_e| ctx.data(InvalidDate, "date format"))
        }
        Json::Number(n) => {
            // Assume days since Unix epoch
            let days = n.as_i64().ok_or_else(|| ctx.data(InvalidDate, "date"))?;
            chrono::NaiveDate::from_num_days_from_ce_opt(days as i32 + 719163) // Unix epoch is 719163 days from CE
                .ok_or_else(|| ctx.data(InvalidDate, "date"))
        }
        _ => Err(ctx.data(InvalidDate, "date")),
    }
}

fn parse_time_from_json(
    ctx: &ErrorContext<'_>, value: &Json,
) -> Result<chrono::NaiveTime, JsonEncodeError> {
    use DataErrorKind::*;
    match value {
        Json::String(s) => {
            // Try parsing time string
            chrono::NaiveTime::parse_from_str(s, "%H:%M:%S")
                .or_else(|_| chrono::NaiveTime::parse_from_str(s, "%H:%M:%S%.f"))
                .or_else(|_| chrono::NaiveTime::parse_from_str(s, "%H:%M"))
                .map_err(|e| ctx.data(InvalidTime, format!("Failed to parse time: {}", e)))
        }
        Json::Number(n) => {
            // Assume seconds since midnight
            let seconds = n
                .as_i64()
                .ok_or_else(|| ctx.data(InvalidTime, "Invalid time number"))?;
            chrono::NaiveTime::from_num_seconds_from_midnight_opt(seconds as u32, 0)
                .ok_or_else(|| ctx.data(InvalidTime, "Invalid time value"))
        }
        _ => Err(ctx.data(InvalidTime, "Invalid time format")),
    }
}

fn parse_duration_from_json(ctx: &ErrorContext<'_>, value: &Json) -> Result<i64, JsonEncodeError> {
    use DataErrorKind::*;
    match value {
        Json::String(s) => {
            // Try parsing ISO 8601 duration format (P[n]Y[n]M[n]DT[n]H[n]M[n]S)
            // For simplicity, we'll support basic formats like "1h30m", "90s", etc.
            if s.ends_with('s') {
                s[..s.len() - 1]
                    .parse::<i64>()
                    .map_err(|_| ctx.data(InvalidDuration, "seconds"))
            } else if s.ends_with('m') {
                s[..s.len() - 1]
                    .parse::<i64>()
                    .map(|m| m * 60)
                    .map_err(|_| ctx.data(InvalidDuration, "minutes"))
            } else if s.ends_with('h') {
                s[..s.len() - 1]
                    .parse::<i64>()
                    .map(|h| h * 3600)
                    .map_err(|_| ctx.data(InvalidDuration, "hours"))
            } else {
                Err(ctx.data(InvalidDuration, "duration"))
            }
        }
        Json::Number(n) => n
            .as_i64()
            .ok_or_else(|| ctx.data(InvalidDuration, "duration")),
        _ => Err(ctx.data(InvalidDuration, "duration")),
    }
}

#[cfg(test)]
mod tests {
    use DataErrorKind::*;
    use arrow::array::RecordBatch;
    use arrow::datatypes::{Fields, Schema};
    use serde_json::json;

    use super::*;

    struct FieldType(Field);
    impl From<(&str, DT)> for FieldType {
        fn from((name, dt): (&str, DT)) -> Self {
            Self(Field::new(name, dt, false))
        }
    }
    impl From<(&str, DT, bool)> for FieldType {
        fn from((name, dt, nullable): (&str, DT, bool)) -> Self {
            Self(Field::new(name, dt, nullable))
        }
    }

    fn fields<T>(items: impl IntoIterator<Item = T>) -> Fields
    where T: Into<FieldType> {
        Fields::from(
            items
                .into_iter()
                .map(|item| item.into().0)
                .collect::<Vec<_>>(),
        )
    }

    fn schema<T>(items: impl IntoIterator<Item = T>) -> Arc<Schema>
    where T: Into<FieldType> {
        Arc::new(Schema::new(fields(items)))
    }

    /// Encode a single JSON value into one `RecordBatch` using a known schema.
    fn encode_single(schema: Arc<Schema>, value: Json) -> Result<RecordBatch, JsonEncodeError> {
        let iter = std::iter::once(value);
        let mut encoder = JsonEncoder::from_schema(schema, iter, 1024, 1024)?;
        match encoder.next() {
            Some(res) => res,
            None => panic!("JsonEncoder did not produce a RecordBatch"),
        }
    }

    fn assert_encode(schema: &Arc<Schema>, value: Json) {
        let result = encode_single(schema.clone(), value);
        match result {
            Ok(batch) => {
                assert_eq!(batch.num_rows(), 1);
                assert_eq!(batch.num_columns(), 1);
                assert_eq!(batch.column(0).data_type(), schema.field(0).data_type());
            }
            Err(e) => panic!("Failed: {}", e),
        }
    }

    fn assert_err(schema: &Arc<Schema>, value: Json, k: DataErrorKind) {
        let result = encode_single(schema.clone(), value);
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            JsonEncodeError::Data { kind, .. } if kind == k
        ));
    }

    // Integer boundary tests
    #[test]
    fn test_i8_boundaries() {
        let schm = schema([("i8", DT::Int8)]);
        assert_encode(&schm, json!({ "i8": 127 }));
        assert_encode(&schm, json!({ "i8": -128 }));
        assert_err(&schm, json!({ "i8": 128 }), OutOfBounds);
        assert_err(&schm, json!({ "i8": -129 }), OutOfBounds);
    }

    #[test]
    fn test_i16_boundaries() {
        let schm = schema([("i16", DT::Int16)]);
        assert_encode(&schm, json!({"i16": 32767}));
        assert_encode(&schm, json!({"i16": -32768}));
        assert_err(&schm, json!({"i16": 32768}), OutOfBounds);
        assert_err(&schm, json!({"i16": -32769}), OutOfBounds);
    }

    #[test]
    fn test_i32_boundaries() {
        let schm = schema([("i32", DT::Int32)]);
        assert_encode(&schm, json!({"i32": 2147483647}));
        assert_encode(&schm, json!({"i32": -2147483648i64}));
        assert_err(&schm, json!({"i32": 2147483648i64}), OutOfBounds);
        assert_err(&schm, json!({"i32": -2147483649i64}), OutOfBounds);
    }

    #[test]
    fn test_u8_boundaries() {
        let schm = schema([("u8", DT::UInt8)]);
        assert_encode(&schm, json!({"u8": 255}));
        assert_encode(&schm, json!({"u8": 0}));
        assert_err(&schm, json!({"u8": 256}), OutOfBounds);
    }

    #[test]
    fn test_u16_boundaries() {
        let schm = schema([("u16", DT::UInt16)]);
        assert_encode(&schm, json!({"u16": 65535}));
        assert_encode(&schm, json!({"u16": 0}));
        assert_err(&schm, json!({"u16": 65536}), OutOfBounds);
    }

    #[test]
    fn test_u32_boundaries() {
        let schm = schema([("u32", DT::UInt32)]);
        assert_encode(&schm, json!({"u32": 4294967295u64}));
        assert_encode(&schm, json!({"u32": 0}));
        assert_err(&schm, json!({"u32": 4294967296u64}), OutOfBounds);
    }

    // Float precision tests
    #[test]
    fn test_float16_precision() {
        let schm = schema([("f16", DT::Float16)]);
        assert_encode(&schm, json!({"f16": 65504.0}));
        assert_encode(&schm, json!({"f16": -65504.0}));
        assert_encode(&schm, json!({"f16": 0.00006103515625})); // min positive normal
    }

    #[test]
    fn test_float32_special_values() {
        let schm = schema([("f32", DT::Float32)]);
        assert_encode(&schm, json!({"f32": 3.4028235e38}));
        assert_encode(&schm, json!({"f32": -3.4028235e38}));
        assert_encode(&schm, json!({"f32": 1.175494e-38}));
    }

    // Timestamp tests
    #[test]
    fn test_timestamp_rfc3339() {
        let schm = schema([("ts", DT::Timestamp(TimeUnit::Second, None))]);
        assert_encode(&schm, json!({"ts": "2025-09-02T21:15:22Z"}));
    }

    #[test]
    fn test_timestamp_rfc2822() {
        let schm = schema([("ts", DT::Timestamp(TimeUnit::Second, None))]);
        assert_encode(&schm, json!({"ts": "Tue, 02 Sep 2025 21:15:22 +0000"}));
    }

    #[test]
    fn test_timestamp_naive() {
        let schm = schema([("ts", DT::Timestamp(TimeUnit::Second, None))]);
        assert_encode(&schm, json!({"ts": "2025-09-02T21:15:22.276"}));
    }

    #[test]
    fn test_timestamp_unix() {
        let schm = schema([("ts", DT::Timestamp(TimeUnit::Second, None))]);
        assert_encode(&schm, json!({"ts": 1756847722}));
    }

    #[test]
    fn test_timestamp_milliseconds() {
        let schm = schema([("ts", DT::Timestamp(TimeUnit::Millisecond, None))]);
        assert_encode(&schm, json!({"ts": "2025-09-02T21:15:22.276Z"}));
    }

    #[test]
    fn test_timestamp_microseconds() {
        let schm = schema([("ts", DT::Timestamp(TimeUnit::Microsecond, None))]);
        assert_encode(&schm, json!({"ts": "2025-09-02T21:15:22.276123Z"}));
    }

    #[test]
    fn test_timestamp_nanoseconds() {
        let schm = schema([("ts", DT::Timestamp(TimeUnit::Nanosecond, None))]);
        assert_encode(&schm, json!({"ts": "2025-09-02T21:15:22.276123456Z"}));
    }

    // Date tests
    #[test]
    fn test_date32_string_formats() {
        let schm = schema([("date", DT::Date32)]);
        assert_encode(&schm, json!({"date": "2025-09-02"}));
        assert_encode(&schm, json!({"date": "09/02/2025"}));
        assert_encode(&schm, json!({"date": "02/09/2025"}));
    }

    #[test]
    fn test_date32_numeric() {
        let schm = schema([("date", DT::Date32)]);
        assert_encode(&schm, json!({"date": 20335})); // days since epoch
    }

    #[test]
    fn test_date64_string() {
        let schm = schema([("date", DT::Date64)]);
        assert_encode(&schm, json!({"date": "2025-09-02"}));
    }

    // Time tests
    #[test]
    fn test_time32_second() {
        let schm = schema([("time", DT::Time32(TimeUnit::Second))]);
        assert_encode(&schm, json!({"time": "21:15:22"}));
        assert_encode(&schm, json!({"time": 76522})); // seconds since midnight
    }

    #[test]
    fn test_time32_millisecond() {
        let schm = schema([("time", DT::Time32(TimeUnit::Millisecond))]);
        assert_encode(&schm, json!({"time": "21:15:22.276"}));
        assert_encode(&schm, json!({"time": "21:15:22"}));
    }

    #[test]
    fn test_time64_microsecond() {
        let schm = schema([("time", DT::Time64(TimeUnit::Microsecond))]);
        assert_encode(&schm, json!({"time": "21:15:22.276123"}));
        assert_encode(&schm, json!({"time": "21:15"}));
    }

    #[test]
    fn test_time64_nanosecond() {
        let schm = schema([("time", DT::Time64(TimeUnit::Nanosecond))]);
        assert_encode(&schm, json!({"time": "21:15:22.276123456"}));
    }

    // Duration tests
    #[test]
    fn test_duration_seconds() {
        let schm = schema([("dur", DT::Duration(TimeUnit::Second))]);
        assert_encode(&schm, json!({"dur": "90s"}));
        assert_encode(&schm, json!({"dur": 90}));
    }

    #[test]
    fn test_duration_minutes() {
        let schm = schema([("dur", DT::Duration(TimeUnit::Second))]);
        assert_encode(&schm, json!({"dur": "2m"}));
    }

    #[test]
    fn test_duration_hours() {
        let schm = schema([("dur", DT::Duration(TimeUnit::Second))]);
        assert_encode(&schm, json!({"dur": "1h"}));
    }

    #[test]
    fn test_duration_milliseconds() {
        let schm = schema([("dur", DT::Duration(TimeUnit::Millisecond))]);
        assert_encode(&schm, json!({"dur": "90s"}));
        assert_encode(&schm, json!({"dur": 90000}));
    }

    // Interval tests
    #[test]
    fn test_interval_year_month_object() {
        let schm = schema([("interval", DT::Interval(IntervalUnit::YearMonth))]);
        assert_encode(&schm, json!({"interval": {"years": 2, "months": 3}}));
    }

    #[test]
    fn test_interval_year_month_number() {
        let schm = schema([("interval", DT::Interval(IntervalUnit::YearMonth))]);
        assert_encode(&schm, json!({"interval": 27})); // 27 months
    }

    #[test]
    fn test_interval_day_time() {
        let schm = schema([("interval", DT::Interval(IntervalUnit::DayTime))]);
        assert_encode(
            &schm,
            json!({"interval": {"days": 5, "milliseconds": 3600000}}),
        );
    }

    #[test]
    fn test_interval_month_day_nano() {
        let schm = schema([("interval", DT::Interval(IntervalUnit::MonthDayNano))]);
        assert_encode(
            &schm,
            json!({"interval": {"months": 1, "days": 15, "nanoseconds": 1000000}}),
        );
    }

    // Binary tests
    #[test]
    fn test_binary_base64() {
        let schm = schema([("bin", DT::Binary)]);
        assert_encode(&schm, json!({"bin": "SGVsbG8gV29ybGQ="})); // "Hello World"
    }

    #[test]
    fn test_binary_raw_string() {
        let schm = schema([("bin", DT::Binary)]);
        assert_encode(&schm, json!({"bin": "raw bytes"}));
    }

    #[test]
    fn test_binary_array() {
        let schm = schema([("bin", DT::Binary)]);
        assert_encode(&schm, json!({"bin": [72, 101, 108, 108, 111]})); // "Hello"
    }

    #[test]
    fn test_fixed_size_binary_base64() {
        let schm = schema([("bin", DT::FixedSizeBinary(5))]);
        assert_encode(&schm, json!({"bin": "SGVsbG8="})); // "Hello" (5 bytes)
    }

    #[test]
    fn test_fixed_size_binary_array() {
        let schm = schema([("bin", DT::FixedSizeBinary(3))]);
        assert_encode(&schm, json!({"bin": [65, 66, 67]}));
        assert_err(&schm, json!({"bin": [65, 66]}), OutOfBounds);
    }

    #[test]
    fn test_large_binary() {
        let schm = schema([("bin", DT::LargeBinary)]);
        assert_encode(&schm, json!({"bin": "SGVsbG8gV29ybGQ="}));
        assert_encode(&schm, json!({"bin": [72, 101, 108, 108, 111]}));
    }

    #[test]
    fn test_binary_view() {
        let schm = schema([("bin", DT::BinaryView)]);
        assert_encode(&schm, json!({"bin": "SGVsbG8gV29ybGQ="}));
        assert_encode(&schm, json!({"bin": [72, 101, 108, 108, 111]}));
    }

    // String tests
    #[test]
    fn test_utf8_string() {
        let schm = schema([("str", DT::Utf8)]);
        assert_encode(&schm, json!({"str": "Hello"}));
        assert_encode(&schm, json!({"str": ""}));
    }

    #[test]
    fn test_utf8_json_object() {
        let schm = schema([("str", DT::Utf8)]);
        assert_encode(&schm, json!({"str": {"nested": "value"}}));
    }

    #[test]
    fn test_utf8_json_array() {
        let schm = schema([("str", DT::Utf8)]);
        assert_encode(&schm, json!({"str": [1, 2, 3]}));
    }

    #[test]
    fn test_large_utf8() {
        let schm = schema([("str", DT::LargeUtf8)]);
        assert_encode(&schm, json!({"str": "Large string"}));
    }

    #[test]
    fn test_utf8_view() {
        let schm = schema([("str", DT::Utf8View)]);
        assert_encode(&schm, json!({"str": "View string"}));
    }

    // List tests
    #[test]
    fn test_list_i32() {
        let schm = schema([(
            "list",
            DT::List(Arc::new(Field::new("item", DT::Int32, false))),
        )]);
        assert_encode(&schm, json!({"list": [1, 2, 3, 4, 5]}));
    }

    #[test]
    fn test_list_nullable_elements() {
        let schm = schema([(
            "list",
            DT::List(Arc::new(Field::new("item", DT::Int32, true))),
        )]);
        assert_encode(&schm, json!({"list": [1, null, 3, null, 5]}));
    }

    #[test]
    fn test_list_non_nullable_with_null() {
        let schm = schema([(
            "list",
            DT::List(Arc::new(Field::new("item", DT::Int32, false))),
        )]);
        assert_err(&schm, json!({"list": [1, null, 3]}), NullNotAllowed);
    }

    #[test]
    fn test_list_empty() {
        let schm = schema([(
            "list",
            DT::List(Arc::new(Field::new("item", DT::Int32, false))),
        )]);
        assert_encode(&schm, json!({"list": []}));
    }

    // Null tests
    #[test]
    fn test_null_type() {
        let schm = schema([("null", DT::Null, true)]);
        assert_encode(&schm, json!({"null": null}));
    }

    #[test]
    fn test_nullable_field_with_value() {
        let schm = schema([("val", DT::Int32, true)]);
        assert_encode(&schm, json!({"val": 42}));
        assert_encode(&schm, json!({"val": null}));
    }

    #[test]
    fn test_non_nullable_missing_field() {
        let schm = schema([("val", DT::Int32)]);
        assert_err(&schm, json!({}), NullNotAllowed);
    }

    // Struct tests
    #[test]
    fn test_struct_simple() {
        let schm = schema([(
            "person",
            DT::Struct(fields([
                ("name", DT::Utf8),
                ("age", DT::Int32),
                ("active", DT::Boolean),
            ])),
        )]);
        assert_encode(
            &schm,
            json!({"person": {"name": "Alice", "age": 30, "active": true}}),
        );
    }

    #[test]
    fn test_struct_nullable_fields() {
        let schm = schema([(
            "person",
            DT::Struct(fields([
                ("name", DT::Utf8, false),
                ("age", DT::Int32, true),
                ("email", DT::Utf8, true),
            ])),
        )]);
        assert_encode(
            &schm,
            json!({"person": {"name": "Bob", "age": null, "email": "bob@example.com"}}),
        );
        assert_encode(
            &schm,
            json!({"person": {"name": "Charlie", "age": 25, "email": null}}),
        );
    }

    #[test]
    fn test_struct_nested() {
        let address_type = DT::Struct(fields([
            ("street", DT::Utf8, false),
            ("city", DT::Utf8, false),
            ("zip", DT::Int32, true),
        ]));
        let person_type = DT::Struct(fields([
            ("name", DT::Utf8, false),
            ("address", address_type, false),
        ]));
        let schm = schema([("person", person_type)]);
        assert_encode(
            &schm,
            json!({
                "person": {
                    "name": "Alice",
                    "address": {
                        "street": "123 Main St",
                        "city": "Springfield",
                        "zip": 12345
                    }
                }
            }),
        );
    }

    #[test]
    fn test_struct_missing_required_field() {
        let struct_type = DT::Struct(fields([
            ("name", DT::Utf8, false),
            ("age", DT::Int32, false),
        ]));
        let schm = schema([("person", struct_type)]);
        assert_err(&schm, json!({"person": {"name": "Alice"}}), NullNotAllowed);
    }

    #[test]
    fn test_struct_with_list() {
        let struct_type = DT::Struct(fields([
            ("name", DT::Utf8, false),
            (
                "scores",
                DT::List(Arc::new(Field::new("item", DT::Int32, false))),
                false,
            ),
        ]));
        let schm = schema([("student", struct_type)]);
        assert_encode(
            &schm,
            json!({"student": {"name": "Alice", "scores": [90, 85, 88, 92]}}),
        );
    }

    #[test]
    fn test_struct_empty_object() {
        let struct_type = DT::Struct(fields([
            ("opt1", DT::Utf8, true),
            ("opt2", DT::Int32, true),
        ]));
        let schm = schema([("config", struct_type)]);
        assert_encode(&schm, json!({"config": {}}));
    }

    #[test]
    fn test_type_mismatch_bool() {
        let schm = schema([("bool", DT::Boolean, false)]);
        assert_err(&schm, json!({"bool": "true"}), TypeMismatch);
    }

    #[test]
    fn test_type_mismatch_number() {
        let schm = schema([("i32", DT::Int32)]);
        assert_err(&schm, json!({"i32": "123"}), TypeMismatch);
    }

    #[test]
    fn test_invalid_binary_byte_value() {
        let schm = schema([("bin", DT::Binary)]);
        assert_err(&schm, json!({"bin": [256]}), Conversion);
    }

    // Additional edge case tests
    #[test]
    fn test_list_deeply_nested() {
        let inner_list = DT::List(Arc::new(Field::new("item", DT::Int32, false)));
        let outer_list = DT::List(Arc::new(Field::new("inner", inner_list, false)));
        let schm = schema([("nested_list", outer_list)]);
        assert_encode(&schm, json!({"nested_list": [[1, 2], [3, 4, 5], []]}));
    }

    #[test]
    fn test_empty_string_variants() {
        let utf8_schema = schema([("str", DT::Utf8)]);
        assert_encode(&utf8_schema, json!({"str": ""}));

        let large_utf8_schema = schema([("str", DT::LargeUtf8)]);
        assert_encode(&large_utf8_schema, json!({"str": ""}));

        let utf8_view_schema = schema([("str", DT::Utf8View)]);
        assert_encode(&utf8_view_schema, json!({"str": ""}));
    }

    #[test]
    fn test_binary_empty() {
        let schm = schema([("bin", DT::Binary)]);
        assert_encode(&schm, json!({"bin": ""})); //g
        assert_encode(&schm, json!({"bin": []})); // empty array
    }

    #[test]
    fn test_timestamp_edge_cases() {
        let schm = schema([("ts", DT::Timestamp(TimeUnit::Nanosecond, None))]);
        assert_encode(&schm, json!({"ts": "1970-01-01T00:00:00Z"}));
        assert_encode(&schm, json!({"ts": 0})); // unix timestamp 0
    }

    #[test]
    fn test_float_special_values() {
        // Test with JSON numbers that might cause precision issues
        let f32_schema = schema([("f32", DT::Float32)]);
        assert_encode(&f32_schema, json!({"f32": 0.1})); // Known precision issue in f32

        let f64_schema = schema([("f64", DT::Float64)]);
        assert_encode(&f64_schema, json!({"f64": 1.7976931348623157e308})); // near f64::MAX
    }

    #[test]
    fn test_interval_edge_cases() {
        // Test IntervalYearMonth with zero values
        let s = schema([("interval", DT::Interval(IntervalUnit::YearMonth))]);
        assert_encode(&s, json!({"interval": {"years": 0, "months": 0}}));
        assert_encode(&s, json!({"interval": 0}));
        let s = schema([("interval", DT::Interval(IntervalUnit::DayTime))]);
        assert_encode(&s, json!({"interval": {"days": 0, "milliseconds": 0}}));
    }

    #[test]
    fn test_struct_with_all_nullable() {
        let struct_type = DT::Struct(fields([
            ("opt1", DT::Utf8, true),
            ("opt2", DT::Int32, true),
            ("opt3", DT::Boolean, true),
        ]));
        let schm = schema([("optional_struct", struct_type)]);
        assert_encode(
            &schm,
            json!({"optional_struct": {"opt1": null, "opt2": null, "opt3": null}}),
        );
    }

    #[test]
    fn test_list_of_strings() {
        let schm = schema([(
            "string_list",
            DT::List(Arc::new(Field::new("item", DT::Utf8, false))),
        )]);
        assert_encode(&schm, json!({"string_list": ["hello", "world", "!"]}));
    }

    #[test]
    fn test_large_types_consistency() {
        // Test that LargeBinary and Binary handle the same data consistently
        let binary_schema = schema([("bin", DT::Binary)]);
        let large_binary_schema = schema([("bin", DT::LargeBinary)]);
        let binary_view_schema = schema([("bin", DT::BinaryView)]);

        let test_data = json!({"bin": "SGVsbG8gV29ybGQ="});
        assert_encode(&binary_schema, test_data.clone());
        assert_encode(&large_binary_schema, test_data.clone());
        assert_encode(&binary_view_schema, test_data);
    }

    // Tests for new DataType variants

    #[test]
    fn test_fixed_size_list() {
        let schm = schema([(
            "fixed_list",
            DT::FixedSizeList(Arc::new(Field::new("item", DT::Int32, false)), 3),
        )]);
        assert_encode(&schm, json!({"fixed_list": [1, 2, 3]}));

        // Test wrong size - should fail
        assert_err(&schm, json!({"fixed_list": [1, 2]}), OutOfBounds);
    }

    #[test]
    fn test_large_list() {
        let schm = schema([(
            "large_list",
            DT::LargeList(Arc::new(Field::new("item", DT::Utf8, false))),
        )]);
        assert_encode(
            &schm,
            json!({"large_list": ["hello", "world", "large", "list"]}),
        );
    }

    #[cfg(feature = "arrow-56")]
    #[test]
    fn test_decimal32() {
        let schm = schema([("dec32", DT::Decimal32(6, 2))]);
        assert_encode(&schm, json!({"dec32": 123.45}));
        assert_encode(&schm, json!({"dec32": "456.78"}));
    }

    #[test]
    fn test_decimal128() {
        let schm = schema([("dec128", DT::Decimal128(28, 6))]);
        assert_encode(&schm, json!({"dec128": 123456789.123456}));
        assert_encode(&schm, json!({"dec128": "987654321.654321"}));
    }

    #[test]
    fn test_decimal256() {
        let schm = schema([("dec256", DT::Decimal256(38, 8))]);
        assert_encode(&schm, json!({"dec256": 12_345_678_901_234.123}));
        assert_encode(&schm, json!({"dec256": "98765432109876.87654321"}));
    }

    #[test]
    fn test_dictionary_string() {
        let schm = schema([(
            "dict",
            DT::Dictionary(Box::new(DT::Int32), Box::new(DT::Utf8)),
        )]);
        assert_encode(&schm, json!({"dict": "apple"}));
        assert_encode(&schm, json!({"dict": "banana"}));
        assert_encode(&schm, json!({"dict": "apple"})); // repeat value
    }

    #[test]
    fn test_map_simple() {
        let entries_field = Field::new(
            "entries",
            DT::Struct(
                vec![
                    Field::new("key", DT::Utf8, false),
                    Field::new("value", DT::Int32, true),
                ]
                .into(),
            ),
            false,
        );

        let schm = schema([("map", DT::Map(Arc::new(entries_field), false))]);
        assert_encode(
            &schm,
            json!({"map": {"name": 100, "age": 25, "score": null}}),
        );
    }

    #[test]
    fn test_nested_structures() {
        // Test FixedSizeList of Structs
        let struct_type = DT::Struct(
            vec![
                Field::new("x", DT::Int32, false),
                Field::new("y", DT::Int32, false),
            ]
            .into(),
        );

        let schm = schema([(
            "points",
            DT::FixedSizeList(Arc::new(Field::new("point", struct_type, false)), 2),
        )]);
        assert_encode(
            &schm,
            json!({"points": [{"x": 1, "y": 2}, {"x": 3, "y": 4}]}),
        );
    }

    #[test]
    fn test_decimal_precision_edge_cases() {
        // Test zero scale
        let schm = schema([("dec", DT::Decimal128(10, 0))]);
        assert_encode(&schm, json!({"dec": 12345}));
        assert_encode(&schm, json!({"dec": "67890"}));
    }

    #[test]
    fn test_large_list_empty() {
        let schm = schema([(
            "large_list",
            DT::LargeList(Arc::new(Field::new("item", DT::Boolean, false))),
        )]);
        assert_encode(&schm, json!({"large_list": []}));
    }

    #[test]
    fn test_large_list_with_nullable_elements() {
        let schm = schema([(
            "nullable_large_list",
            DT::LargeList(Arc::new(Field::new("item", DT::Float64, true))),
            false,
        )]);
        assert_encode(
            &schm,
            json!({"nullable_large_list": [1.1, null, 3.3, null, 5.5]}),
        );
    }

    #[test]
    fn test_dictionary_with_nulls() {
        let schm = schema([(
            "nullable_dict",
            DT::Dictionary(Box::new(DT::Int32), Box::new(DT::Utf8)),
            true,
        )]);
        // This will test null handling for dictionary fields
        assert_encode(&schm, json!({"nullable_dict": null}));
    }
}
