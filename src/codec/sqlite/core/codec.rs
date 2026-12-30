//! A [`Codec`] over SQLite values. SQLite types values, not columns, so each
//! value is matched against the column's arrow type as it arrives.

use half::f16;

use crate::arrow::datatypes::{
    DataType, Decimal128Type, Decimal256Type, DecimalType, Field, TimeUnit,
};
#[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
use crate::arrow::datatypes::{Decimal32Type, Decimal64Type};
use crate::codec::decimal::{parse_decimal, precision_and_scale};
use crate::codec::time::{Instant, time_of_day, unit};
use crate::encode::{Codec, Coerced, Ctx};
use crate::types;

use super::SqliteErr;

/// A value borrowed from a row, by its SQLite storage class.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SqliteValueRef<'r> {
    Null,
    Integer(i64),
    Real(f64),
    /// SQLite doesn't guarantee that text is valid UTF-8; it is checked on use.
    Text(&'r [u8]),
    Blob(&'r [u8]),
}

/// An owned value, by its SQLite storage class.
#[derive(Debug, Clone, PartialEq)]
pub enum SqliteValue {
    Null,
    Integer(i64),
    Real(f64),
    Text(String),
    Blob(Vec<u8>),
}

impl SqliteValue {
    fn as_ref(&self) -> SqliteValueRef<'_> {
        match self {
            Self::Null => SqliteValueRef::Null,
            Self::Integer(v) => SqliteValueRef::Integer(*v),
            Self::Real(v) => SqliteValueRef::Real(*v),
            Self::Text(v) => SqliteValueRef::Text(v.as_bytes()),
            Self::Blob(v) => SqliteValueRef::Blob(v),
        }
    }
}

/// An owned row: the way in for SQLite libraries without an adapter here.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct SqliteRow {
    columns: Vec<(String, SqliteValue)>,
}

impl SqliteRow {
    /// A row from its column names and values, in the query's order.
    pub fn new<N: Into<String>>(columns: impl IntoIterator<Item = (N, SqliteValue)>) -> Self {
        let columns = columns.into_iter().map(|(name, value)| (name.into(), value));
        Self { columns: columns.collect() }
    }
}

/// Encodes SQLite values. A value that doesn't fit the column's arrow type is an
/// error, with these conversions between types allowed:
///
/// * integers in float, decimal and text columns, and in boolean columns, where
///   any but 0 is true;
/// * reals in decimal columns (rounded to the scale) and text columns;
/// * text in binary columns, as its bytes;
/// * dates and timestamps from any form SQLite's date functions take: ISO-8601
///   text, integer Unix timestamps, real Julian day numbers. Times are UTC
///   unless the text has an offset.
#[derive(Debug, Clone, Copy)]
pub struct SqliteCodec {
    integer_timestamps: TimeUnit,
}

impl Default for SqliteCodec {
    fn default() -> Self {
        Self { integer_timestamps: TimeUnit::Second }
    }
}

impl SqliteCodec {
    /// The unit of integers in date and timestamp columns. Defaults to seconds,
    /// SQLite's own convention; many programs store milliseconds.
    pub fn with_integer_timestamps(mut self, unit: TimeUnit) -> Self {
        self.integer_timestamps = unit;
        self
    }

    fn instant(&self, value: SqliteValueRef<'_>, expected: &'static str) -> Result<Instant, SqliteErr> {
        let instant = match value {
            SqliteValueRef::Text(text) => Instant::from_text(str::from_utf8(text)?),
            SqliteValueRef::Integer(v) => Some(Instant::from_unix(v, self.integer_timestamps)),
            SqliteValueRef::Real(v) => Instant::from_julian_day(v),
            other => return Err(unexpected(expected, other)),
        };
        instant.ok_or_else(|| invalid(expected, value))
    }

    fn days(&self, value: SqliteValueRef<'_>) -> Result<i32, SqliteErr> {
        self.instant(value, "date")?.to_days().ok_or_else(|| invalid("date", value))
    }
}

/// Implements a `coerce_<type>`: NULL is null, anything else goes to `$body`.
macro_rules! coerce {
    ($method:ident, $ty:ident, |$codec:pat_param, $value:ident, $ctx:ident| $body:expr) => {
        fn $method<'r>(
            &self,
            $value: SqliteValueRef<'r>,
            $ctx: &mut Ctx<'_, types::$ty>,
        ) -> Coerced<SqliteErr> {
            if $value == SqliteValueRef::Null {
                return Ok($ctx.set_null());
            }
            let $codec = self;
            let value = $body;
            Ok($ctx.set(value))
        }
    };
}

/// Arrow types no SQLite value converts to. Deferring instead would turn the
/// value into a null.
macro_rules! unsupported {
    ($($method:ident, $ty:ident;)*) => {
        $(
            fn $method<'r>(
                &self,
                value: SqliteValueRef<'r>,
                ctx: &mut Ctx<'_, types::$ty>,
            ) -> Coerced<SqliteErr> {
                match value {
                    SqliteValueRef::Null => Ok(ctx.set_null()),
                    _ => Err(SqliteErr::Unsupported(stringify!($ty))),
                }
            }
        )*
    };
}

impl Codec for SqliteCodec {
    type Row = SqliteRow;
    type Error = SqliteErr;
    type Source<'r> = SqliteValueRef<'r>;

    fn locate<'r>(&self, field: &Field, row: &'r SqliteRow) -> Option<SqliteValueRef<'r>> {
        let (_, value) = row.columns.iter().find(|(name, _)| name == field.name())?;
        Some(value.as_ref())
    }

    /// Column names may repeat (`SELECT a.id, b.id`), so the column at the same
    /// position wins if its name matches; otherwise look it up by name.
    fn locate_at<'r>(
        &self,
        index: usize,
        field: &Field,
        row: &'r SqliteRow,
    ) -> Option<SqliteValueRef<'r>> {
        match row.columns.get(index) {
            Some((name, value)) if name == field.name() => Some(value.as_ref()),
            _ => self.locate(field, row),
        }
    }

    coerce!(coerce_boolean, Boolean, |_, value, ctx| integer::<i64>(value, "boolean")? != 0);
    coerce!(coerce_int8, Int8, |_, value, ctx| integer(value, "Int8")?);
    coerce!(coerce_int16, Int16, |_, value, ctx| integer(value, "Int16")?);
    coerce!(coerce_int32, Int32, |_, value, ctx| integer(value, "Int32")?);
    coerce!(coerce_int64, Int64, |_, value, ctx| integer(value, "Int64")?);
    coerce!(coerce_uint8, UInt8, |_, value, ctx| integer(value, "UInt8")?);
    coerce!(coerce_uint16, UInt16, |_, value, ctx| integer(value, "UInt16")?);
    coerce!(coerce_uint32, UInt32, |_, value, ctx| integer(value, "UInt32")?);
    coerce!(coerce_uint64, UInt64, |_, value, ctx| integer(value, "UInt64")?);

    coerce!(coerce_float16, Float16, |_, value, ctx| {
        let wide = float(value, "Float16")?;
        in_range(f16::from_f64(wide), wide, f16::is_finite).ok_or_else(|| invalid("Float16", value))?
    });
    coerce!(coerce_float32, Float32, |_, value, ctx| {
        let wide = float(value, "Float32")?;
        in_range(wide as f32, wide, f32::is_finite).ok_or_else(|| invalid("Float32", value))?
    });
    coerce!(coerce_float64, Float64, |_, value, ctx| float(value, "Float64")?);

    #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
    coerce!(coerce_decimal32, Decimal32, |_, value, ctx| {
        decimal::<Decimal32Type>(value, ctx.field())?
    });
    #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
    coerce!(coerce_decimal64, Decimal64, |_, value, ctx| {
        decimal::<Decimal64Type>(value, ctx.field())?
    });
    coerce!(coerce_decimal128, Decimal128, |_, value, ctx| {
        decimal::<Decimal128Type>(value, ctx.field())?
    });
    coerce!(coerce_decimal256, Decimal256, |_, value, ctx| {
        decimal::<Decimal256Type>(value, ctx.field())?
    });

    coerce!(coerce_utf8, Utf8, |_, value, ctx| text(value)?);
    coerce!(coerce_largeutf8, LargeUtf8, |_, value, ctx| text(value)?);
    coerce!(coerce_utf8view, Utf8View, |_, value, ctx| text(value)?);

    coerce!(coerce_binary, Binary, |_, value, ctx| bytes(value)?.into());
    coerce!(coerce_largebinary, LargeBinary, |_, value, ctx| bytes(value)?.into());
    coerce!(coerce_binaryview, BinaryView, |_, value, ctx| bytes(value)?.into());
    coerce!(coerce_fixedsizebinary, FixedSizeBinary, |_, value, ctx| {
        let bytes = bytes(value)?;
        match ctx.field().data_type() {
            DataType::FixedSizeBinary(size) if bytes.len() == *size as usize => bytes.to_vec(),
            _ => return Err(invalid("FixedSizeBinary", value)),
        }
    });

    coerce!(coerce_date32, Date32, |codec, value, ctx| codec.days(value)?);
    coerce!(coerce_date64, Date64, |codec, value, ctx| codec.days(value)? as i64 * 86_400_000);
    coerce!(coerce_timestamp, Timestamp, |codec, value, ctx| {
        let instant = codec.instant(value, "timestamp")?;
        instant.to_unix(unit(ctx.field())).ok_or_else(|| invalid("timestamp", value))?
    });
    coerce!(coerce_time32, Time32, |_, value, ctx| {
        let units = time(value, unit(ctx.field()))?;
        // A day is at most 86.4 million milliseconds.
        units as i32
    });
    coerce!(coerce_time64, Time64, |_, value, ctx| time(value, unit(ctx.field()))?);

    unsupported! {
        coerce_null, Null;
        coerce_duration, Duration;
        coerce_interval, Interval;
        coerce_list, List;
        coerce_largelist, LargeList;
        coerce_fixedsizelist, FixedSizeList;
        coerce_struct, Struct;
        coerce_map, Map;
    }
}

fn unexpected(expected: &'static str, found: SqliteValueRef<'_>) -> SqliteErr {
    let found = match found {
        SqliteValueRef::Null => "NULL",
        SqliteValueRef::Integer(_) => "INTEGER",
        SqliteValueRef::Real(_) => "REAL",
        SqliteValueRef::Text(_) => "TEXT",
        SqliteValueRef::Blob(_) => "BLOB",
    };
    SqliteErr::UnexpectedType { expected, found }
}

fn invalid(expected: &'static str, value: SqliteValueRef<'_>) -> SqliteErr {
    let value = match value {
        SqliteValueRef::Null => "NULL".into(),
        SqliteValueRef::Integer(v) => v.to_string(),
        SqliteValueRef::Real(v) => format!("{v:?}"),
        SqliteValueRef::Text(v) => format!("{:?}", String::from_utf8_lossy(v)),
        SqliteValueRef::Blob(v) => format!("a blob of {} bytes", v.len()),
    };
    SqliteErr::InvalidValue { expected, value }
}

fn integer<T: TryFrom<i64>>(
    value: SqliteValueRef<'_>,
    expected: &'static str,
) -> Result<T, SqliteErr> {
    match value {
        SqliteValueRef::Integer(v) => T::try_from(v).map_err(|_| invalid(expected, value)),
        other => Err(unexpected(expected, other)),
    }
}

fn float(value: SqliteValueRef<'_>, expected: &'static str) -> Result<f64, SqliteErr> {
    match value {
        SqliteValueRef::Real(v) => Ok(v),
        // Beyond 2^53 not every integer has a double.
        SqliteValueRef::Integer(v) if v as f64 as i128 == v as i128 => Ok(v as f64),
        SqliteValueRef::Integer(_) => Err(invalid(expected, value)),
        other => Err(unexpected(expected, other)),
    }
}

/// `narrow`, unless narrowing turned a finite value into infinity.
fn in_range<T: Copy>(narrow: T, wide: f64, is_finite: impl Fn(T) -> bool) -> Option<T> {
    (is_finite(narrow) || !wide.is_finite()).then_some(narrow)
}

fn decimal<T: DecimalType>(
    value: SqliteValueRef<'_>,
    field: &Field,
) -> Result<T::Native, SqliteErr> {
    let (precision, scale) = precision_and_scale(field);
    let parsed = match value {
        SqliteValueRef::Integer(v) => parse_decimal::<T>(&v.to_string(), precision, scale),
        // Rounded, not truncated: 0.29 * 100 is 28.999999999999996.
        SqliteValueRef::Real(v) if v.is_finite() => {
            parse_decimal::<T>(&format!("{v:.*}", scale.max(0) as usize), precision, scale)
        }
        SqliteValueRef::Text(v) => parse_decimal::<T>(str::from_utf8(v)?, precision, scale),
        SqliteValueRef::Real(_) => return Err(invalid("decimal", value)),
        other => return Err(unexpected("decimal", other)),
    };
    parsed.map_err(|_| invalid("decimal", value))
}

fn text(value: SqliteValueRef<'_>) -> Result<Box<str>, SqliteErr> {
    Ok(match value {
        SqliteValueRef::Text(v) => str::from_utf8(v)?.into(),
        SqliteValueRef::Integer(v) => v.to_string().into(),
        // `{:?}` keeps the ".0" that tells a real from an integer.
        SqliteValueRef::Real(v) => format!("{v:?}").into(),
        other => return Err(unexpected("text", other)),
    })
}

fn bytes(value: SqliteValueRef<'_>) -> Result<&[u8], SqliteErr> {
    match value {
        SqliteValueRef::Blob(v) | SqliteValueRef::Text(v) => Ok(v),
        other => Err(unexpected("blob", other)),
    }
}

fn time(value: SqliteValueRef<'_>, unit: TimeUnit) -> Result<i64, SqliteErr> {
    match value {
        SqliteValueRef::Text(v) => {
            time_of_day(str::from_utf8(v)?, unit).ok_or_else(|| invalid("time", value))
        }
        other => Err(unexpected("time", other)),
    }
}
