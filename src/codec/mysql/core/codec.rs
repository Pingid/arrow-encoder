//! A [`Codec`] over MySQL values, in typed or text form.

use half::f16;

use crate::arrow::datatypes::{
    DataType, Decimal128Type, Decimal256Type, DecimalType, Field, TimeUnit,
};
#[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
use crate::arrow::datatypes::{Decimal32Type, Decimal64Type};
use crate::codec::decimal::{parse_decimal, precision_and_scale};
use crate::codec::time::{Instant, unit};
use crate::encode::{Codec, Coerced, Ctx};
use crate::types;

use super::{MysqlDate, MysqlDateTime, MysqlErr, MysqlRow, MysqlTime, MysqlValueRef};

const MICROS_PER_DAY: i64 = 86_400_000_000;

/// Encodes MySQL values. A value that doesn't fit the column's arrow type is an
/// error, with these conversions between types allowed:
///
/// * numbers, dates and times from their text form, which is how plain queries
///   deliver every value;
/// * integers in float, decimal and text columns, and 0 and 1 in boolean columns;
/// * floats in decimal columns (rounded to the scale);
/// * dates in timestamp columns, and the reverse at midnight;
/// * anything but binary data in text columns.
///
/// Dates and times are taken to be UTC in a column with a time zone.
#[derive(Debug, Default, Clone, Copy)]
pub struct MysqlCodec {
    zero_dates_as_null: bool,
}

impl MysqlCodec {
    /// Whether the "zero date" `0000-00-00`, which older databases use for
    /// missing dates, becomes null in date and timestamp columns. Off by default:
    /// it is an error.
    pub fn with_zero_dates_as_null(mut self, enabled: bool) -> Self {
        self.zero_dates_as_null = enabled;
        self
    }

    fn is_null_date(&self, value: MysqlValueRef<'_>) -> bool {
        self.zero_dates_as_null
            && match value {
                MysqlValueRef::Date(date) => date == MysqlDate::default(),
                MysqlValueRef::DateTime(at) => at.date == MysqlDate::default(),
                MysqlValueRef::Bytes(text) => text.starts_with(b"0000-00-00"),
                _ => false,
            }
    }
}

/// Implements a `coerce_<type>`: NULL is null, anything else goes to `$body`.
macro_rules! coerce {
    ($method:ident, $ty:ident, |$value:ident, $ctx:ident| $body:expr) => {
        coerce!($method, $ty, |_codec, $value, $ctx| if false => $body);
    };
    ($method:ident, $ty:ident, |$codec:ident, $value:ident, $ctx:ident| if $null:expr => $body:expr) => {
        fn $method<'r>(
            &self,
            $value: MysqlValueRef<'r>,
            $ctx: &mut Ctx<'_, types::$ty>,
        ) -> Coerced<MysqlErr> {
            let $codec = self;
            if $value == MysqlValueRef::Null || $null {
                return Ok($ctx.set_null());
            }
            let value = $body;
            Ok($ctx.set(value))
        }
    };
}

/// Arrow types no MySQL value converts to. Deferring instead would turn the
/// value into a null.
macro_rules! unsupported {
    ($($method:ident, $ty:ident;)*) => {
        $(
            fn $method<'r>(
                &self,
                value: MysqlValueRef<'r>,
                ctx: &mut Ctx<'_, types::$ty>,
            ) -> Coerced<MysqlErr> {
                match value {
                    MysqlValueRef::Null => Ok(ctx.set_null()),
                    _ => Err(MysqlErr::Unsupported(stringify!($ty))),
                }
            }
        )*
    };
}

impl Codec for MysqlCodec {
    type Row = MysqlRow;
    type Error = MysqlErr;
    type Source<'r> = MysqlValueRef<'r>;

    fn locate<'r>(&self, field: &Field, row: &'r MysqlRow) -> Option<MysqlValueRef<'r>> {
        let (_, value) = row.columns.iter().find(|(name, _)| name == field.name())?;
        Some(value.as_ref())
    }

    /// Column names may repeat (`SELECT a.id, b.id`), so the column at the same
    /// position wins if its name matches; otherwise look it up by name.
    fn locate_at<'r>(
        &self,
        index: usize,
        field: &Field,
        row: &'r MysqlRow,
    ) -> Option<MysqlValueRef<'r>> {
        match row.columns.get(index) {
            Some((name, value)) if name == field.name() => Some(value.as_ref()),
            _ => self.locate(field, row),
        }
    }

    // A TINYINT(1) can hold other numbers too; those would be lost.
    coerce!(coerce_boolean, Boolean, |value, ctx| match integer::<i64>(value, "boolean")? {
        0 => false,
        1 => true,
        _ => return Err(invalid("boolean", value)),
    });
    coerce!(coerce_int8, Int8, |value, ctx| integer(value, "Int8")?);
    coerce!(coerce_int16, Int16, |value, ctx| integer(value, "Int16")?);
    coerce!(coerce_int32, Int32, |value, ctx| integer(value, "Int32")?);
    coerce!(coerce_int64, Int64, |value, ctx| integer(value, "Int64")?);
    coerce!(coerce_uint8, UInt8, |value, ctx| integer(value, "UInt8")?);
    coerce!(coerce_uint16, UInt16, |value, ctx| integer(value, "UInt16")?);
    coerce!(coerce_uint32, UInt32, |value, ctx| integer(value, "UInt32")?);
    coerce!(coerce_uint64, UInt64, |value, ctx| integer(value, "UInt64")?);

    coerce!(coerce_float16, Float16, |value, ctx| {
        let wide = float(value, "Float16")?;
        in_range(f16::from_f64(wide), wide, f16::is_finite).ok_or_else(|| invalid("Float16", value))?
    });
    coerce!(coerce_float32, Float32, |value, ctx| {
        let wide = float(value, "Float32")?;
        in_range(wide as f32, wide, f32::is_finite).ok_or_else(|| invalid("Float32", value))?
    });
    coerce!(coerce_float64, Float64, |value, ctx| float(value, "Float64")?);

    #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
    coerce!(coerce_decimal32, Decimal32, |value, ctx| {
        decimal::<Decimal32Type>(value, ctx.field())?
    });
    #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
    coerce!(coerce_decimal64, Decimal64, |value, ctx| {
        decimal::<Decimal64Type>(value, ctx.field())?
    });
    coerce!(coerce_decimal128, Decimal128, |value, ctx| {
        decimal::<Decimal128Type>(value, ctx.field())?
    });
    coerce!(coerce_decimal256, Decimal256, |value, ctx| {
        decimal::<Decimal256Type>(value, ctx.field())?
    });

    coerce!(coerce_utf8, Utf8, |value, ctx| text(value)?);
    coerce!(coerce_largeutf8, LargeUtf8, |value, ctx| text(value)?);
    coerce!(coerce_utf8view, Utf8View, |value, ctx| text(value)?);

    coerce!(coerce_binary, Binary, |value, ctx| bytes(value)?.into());
    coerce!(coerce_largebinary, LargeBinary, |value, ctx| bytes(value)?.into());
    coerce!(coerce_binaryview, BinaryView, |value, ctx| bytes(value)?.into());
    coerce!(coerce_fixedsizebinary, FixedSizeBinary, |value, ctx| {
        let bytes = bytes(value)?;
        match ctx.field().data_type() {
            DataType::FixedSizeBinary(size) if bytes.len() == *size as usize => bytes.to_vec(),
            _ => return Err(invalid("FixedSizeBinary", value)),
        }
    });

    coerce!(coerce_date32, Date32, |codec, value, ctx| if codec.is_null_date(value) => days(value)?);
    coerce!(coerce_date64, Date64, |codec, value, ctx| if codec.is_null_date(value) => {
        days(value)? as i64 * 86_400_000
    });
    coerce!(coerce_timestamp, Timestamp, |codec, value, ctx| if codec.is_null_date(value) => {
        let instant = instant(value, "timestamp")?;
        instant.to_unix(unit(ctx.field())).ok_or_else(|| invalid("timestamp", value))?
    });
    coerce!(coerce_time32, Time32, |value, ctx| {
        // A day is at most 86.4 million milliseconds.
        time_of_day(value, unit(ctx.field()))? as i32
    });
    coerce!(coerce_time64, Time64, |value, ctx| time_of_day(value, unit(ctx.field()))?);
    coerce!(coerce_duration, Duration, |value, ctx| {
        micros_to(unit(ctx.field()), time(value, "duration")?.total_micros())
            .ok_or_else(|| invalid("duration", value))?
    });

    unsupported! {
        coerce_null, Null;
        coerce_interval, Interval;
        coerce_list, List;
        coerce_largelist, LargeList;
        coerce_fixedsizelist, FixedSizeList;
        coerce_struct, Struct;
        coerce_map, Map;
    }
}

fn unexpected(expected: &'static str, found: MysqlValueRef<'_>) -> MysqlErr {
    let found = match found {
        MysqlValueRef::Null => "NULL",
        MysqlValueRef::Int(_) | MysqlValueRef::UInt(_) => "an integer",
        MysqlValueRef::Float(_) | MysqlValueRef::Double(_) => "a float",
        MysqlValueRef::Bytes(_) => "a string",
        MysqlValueRef::Date(_) => "a DATE",
        MysqlValueRef::DateTime(_) => "a DATETIME",
        MysqlValueRef::Time(_) => "a TIME",
    };
    MysqlErr::UnexpectedType { expected, found }
}

fn invalid(expected: &'static str, value: MysqlValueRef<'_>) -> MysqlErr {
    let value = match value {
        MysqlValueRef::Null => "NULL".into(),
        MysqlValueRef::Int(v) => v.to_string(),
        MysqlValueRef::UInt(v) => v.to_string(),
        MysqlValueRef::Float(v) => format!("{v:?}"),
        MysqlValueRef::Double(v) => format!("{v:?}"),
        MysqlValueRef::Bytes(v) => match str::from_utf8(v) {
            Ok(text) => format!("{text:?}"),
            Err(_) => format!("{} bytes", v.len()),
        },
        MysqlValueRef::Date(v) => v.to_string(),
        MysqlValueRef::DateTime(v) => v.to_string(),
        MysqlValueRef::Time(v) => v.to_string(),
    };
    MysqlErr::InvalidValue { expected, value }
}

fn integer<T: TryFrom<i128>>(
    value: MysqlValueRef<'_>,
    expected: &'static str,
) -> Result<T, MysqlErr> {
    let wide: Option<i128> = match value {
        MysqlValueRef::Int(v) => Some(v.into()),
        MysqlValueRef::UInt(v) => Some(v.into()),
        MysqlValueRef::Bytes(v) => str::from_utf8(v).ok().and_then(|v| v.parse().ok()),
        other => return Err(unexpected(expected, other)),
    };
    wide.and_then(|v| T::try_from(v).ok()).ok_or_else(|| invalid(expected, value))
}

fn float(value: MysqlValueRef<'_>, expected: &'static str) -> Result<f64, MysqlErr> {
    let float = match value {
        MysqlValueRef::Float(v) => Some(v.into()),
        MysqlValueRef::Double(v) => Some(v),
        // Beyond 2^53 not every integer has a double.
        MysqlValueRef::Int(v) => Some(v as f64).filter(|f| *f as i128 == v as i128),
        MysqlValueRef::UInt(v) => Some(v as f64).filter(|f| *f as i128 == v as i128),
        // MySQL has no infinity or NaN, but `parse` would take them.
        MysqlValueRef::Bytes(v) => {
            str::from_utf8(v).ok().and_then(|v| v.parse().ok()).filter(|f: &f64| f.is_finite())
        }
        other => return Err(unexpected(expected, other)),
    };
    float.ok_or_else(|| invalid(expected, value))
}

/// `narrow`, unless narrowing turned a finite value into infinity.
fn in_range<T: Copy>(narrow: T, wide: f64, is_finite: impl Fn(T) -> bool) -> Option<T> {
    (is_finite(narrow) || !wide.is_finite()).then_some(narrow)
}

fn decimal<T: DecimalType>(
    value: MysqlValueRef<'_>,
    field: &Field,
) -> Result<T::Native, MysqlErr> {
    let (precision, scale) = precision_and_scale(field);
    let parse = |text: &str| parse_decimal::<T>(text, precision, scale);
    let digits = scale.max(0) as usize;
    let parsed = match value {
        MysqlValueRef::Bytes(v) => parse(str::from_utf8(v)?),
        MysqlValueRef::Int(v) => parse(&v.to_string()),
        MysqlValueRef::UInt(v) => parse(&v.to_string()),
        // Rounded, not truncated: 0.29 * 100 is 28.999999999999996.
        MysqlValueRef::Float(v) if v.is_finite() => parse(&format!("{v:.digits$}")),
        MysqlValueRef::Double(v) if v.is_finite() => parse(&format!("{v:.digits$}")),
        MysqlValueRef::Float(_) | MysqlValueRef::Double(_) => return Err(invalid("decimal", value)),
        other => return Err(unexpected("decimal", other)),
    };
    parsed.map_err(|_| invalid("decimal", value))
}

fn text(value: MysqlValueRef<'_>) -> Result<Box<str>, MysqlErr> {
    Ok(match value {
        MysqlValueRef::Null => return Err(unexpected("text", value)),
        MysqlValueRef::Bytes(v) => str::from_utf8(v)?.into(),
        MysqlValueRef::Int(v) => v.to_string().into(),
        MysqlValueRef::UInt(v) => v.to_string().into(),
        MysqlValueRef::Float(v) => format!("{v:?}").into(),
        MysqlValueRef::Double(v) => format!("{v:?}").into(),
        MysqlValueRef::Date(v) => v.to_string().into(),
        MysqlValueRef::DateTime(v) => v.to_string().into(),
        MysqlValueRef::Time(v) => v.to_string().into(),
    })
}

fn bytes(value: MysqlValueRef<'_>) -> Result<&[u8], MysqlErr> {
    match value {
        MysqlValueRef::Bytes(v) => Ok(v),
        other => Err(unexpected("binary", other)),
    }
}

fn instant(value: MysqlValueRef<'_>, expected: &'static str) -> Result<Instant, MysqlErr> {
    let from_fields = |MysqlDateTime { date, hour, minute, second, micros }| {
        let nanos = (micros < 1_000_000).then(|| micros * 1_000)?;
        Instant::from_fields((date.year, date.month, date.day), (hour, minute, second), nanos)
    };
    let instant = match value {
        MysqlValueRef::Date(date) => from_fields(MysqlDateTime { date, ..Default::default() }),
        MysqlValueRef::DateTime(at) => from_fields(at),
        MysqlValueRef::Bytes(text) => Instant::from_text(str::from_utf8(text)?),
        other => return Err(unexpected(expected, other)),
    };
    instant.ok_or_else(|| invalid(expected, value))
}

fn days(value: MysqlValueRef<'_>) -> Result<i32, MysqlErr> {
    instant(value, "date")?.to_days().ok_or_else(|| invalid("date", value))
}

fn time(value: MysqlValueRef<'_>, expected: &'static str) -> Result<MysqlTime, MysqlErr> {
    match value {
        MysqlValueRef::Time(time) => Ok(time),
        MysqlValueRef::Bytes(text) => {
            MysqlTime::from_text(str::from_utf8(text)?).ok_or_else(|| invalid(expected, value))
        }
        other => Err(unexpected(expected, other)),
    }
}

/// A TIME that is a time of day; it can also be negative or past 24 hours.
fn time_of_day(value: MysqlValueRef<'_>, unit: TimeUnit) -> Result<i64, MysqlErr> {
    Some(time(value, "time of day")?.total_micros())
        .filter(|micros| (0..MICROS_PER_DAY).contains(micros))
        .and_then(|micros| micros_to(unit, micros))
        .ok_or_else(|| invalid("time of day", value))
}

/// Rounds down to a coarser unit, as for timestamps.
fn micros_to(unit: TimeUnit, micros: i64) -> Option<i64> {
    Instant::from_unix(micros, TimeUnit::Microsecond).to_unix(unit)
}
