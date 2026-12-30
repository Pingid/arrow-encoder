//! A [`Codec`] over PostgreSQL binary wire rows.
//!
//! Where `JsonCodec` locates a self-describing `&Value`,
//! this codec's [`Source`](Codec::Source) is a [`PgField`]: raw wire bytes plus
//! the column's type OID, with SQL `NULL` modeled as absent bytes. Decode is
//! driven by the target arrow type (the OID only disambiguates textual/decimal
//! encodings), reusing the pure decoders in
//! [`decoder`].

use postgres_types::{Kind, Type};

use crate::arrow::datatypes::{
    DataType, Decimal128Type, Decimal256Type, DecimalType, Field, IntervalMonthDayNano, TimeUnit,
};
use super::{PgErr, decoder};
use crate::codec::decimal::parse_decimal;
use crate::encode::{Codec, Coerced, Ctx};
use crate::types::{self, AnyValue, IntervalState};

/// One located Postgres column: its type OID and raw binary value. `bytes` is
/// `None` for SQL `NULL`.
#[derive(Debug, Clone, Copy)]
pub struct PgField<'r> {
    pub oid: u32,
    pub bytes: Option<&'r [u8]>,
}

/// A column of an in-memory Postgres row: name, type OID, and the binary value
/// (`None` = SQL `NULL`).
#[derive(Debug, Clone)]
pub struct PgColumn {
    pub name: String,
    pub oid: u32,
    pub value: Option<Vec<u8>>,
}

/// A decoded-from-the-wire Postgres row, addressed by column name.
#[derive(Debug, Default, Clone)]
pub struct PgRow {
    pub columns: Vec<PgColumn>,
}

impl PgRow {
    pub fn new(columns: impl IntoIterator<Item = PgColumn>) -> Self {
        Self {
            columns: columns.into_iter().collect(),
        }
    }

    fn get(&self, name: &str) -> Option<PgField<'_>> {
        self.columns.iter().find(|c| c.name == name).map(PgColumn::field)
    }
}

impl PgColumn {
    fn field(&self) -> PgField<'_> {
        PgField {
            oid: self.oid,
            bytes: self.value.as_deref(),
        }
    }
}

/// A [`Codec`] over [`PgRow`].
#[derive(Debug, Default, Clone, Copy)]
pub struct PgCodec;

/// Handle SQL NULL (`bytes: None`) by staging a null, else run `$body` (an owned
/// native) and stage it.
macro_rules! coerce_bytes {
    ($method:ident, $ty:ident, |$b:ident, $ctx:ident| $body:expr) => {
        fn $method<'r>(
            &self,
            src: PgField<'r>,
            $ctx: &mut Ctx<'_, types::$ty>,
        ) -> Coerced<PgErr> {
            Ok(match src.bytes {
                None => $ctx.set_null(),
                Some($b) => {
                    let value = $body;
                    $ctx.set(value)
                }
            })
        }
    };
}

/// Arrow types this codec can't produce. Deferring instead would turn the value
/// into a null.
macro_rules! unsupported {
    ($($(#[$attr:meta])* $method:ident, $ty:ident;)*) => {
        $(
            $(#[$attr])*
            fn $method<'r>(
                &self,
                src: PgField<'r>,
                ctx: &mut Ctx<'_, types::$ty>,
            ) -> Coerced<PgErr> {
                match src.bytes {
                    None => Ok(ctx.set_null()),
                    Some(_) => Err(unsupported_target(src.oid, ctx.field().data_type())),
                }
            }
        )*
    };
}

impl Codec for PgCodec {
    type Row = PgRow;
    type Error = PgErr;
    type Source<'r> = PgField<'r>;

    fn locate<'r>(&self, field: &Field, row: &'r Self::Row) -> Option<Self::Source<'r>> {
        row.get(field.name())
    }

    /// Column names may repeat (`SELECT a.id, b.id`), so the column at the same
    /// position wins if its name matches; otherwise look it up by name.
    fn locate_at<'r>(
        &self,
        index: usize,
        field: &Field,
        row: &'r Self::Row,
    ) -> Option<Self::Source<'r>> {
        match row.columns.get(index) {
            Some(column) if column.name == *field.name() => Some(column.field()),
            _ => self.locate(field, row),
        }
    }

    coerce_bytes!(coerce_boolean, Boolean, |b, ctx| decoder::bool_from_sql(b)?);
    coerce_bytes!(coerce_int16, Int16, |b, ctx| decoder::int2_from_sql(b)?);
    coerce_bytes!(coerce_int32, Int32, |b, ctx| decoder::int4_from_sql(b)?);
    coerce_bytes!(coerce_int64, Int64, |b, ctx| decoder::int8_from_sql(b)?);
    coerce_bytes!(coerce_uint32, UInt32, |b, ctx| decoder::oid_from_sql(b)?);
    coerce_bytes!(coerce_uint64, UInt64, |b, ctx| decoder::lsn_from_sql(b)?);
    coerce_bytes!(coerce_float32, Float32, |b, ctx| decoder::float4_from_sql(b)?);
    coerce_bytes!(coerce_float64, Float64, |b, ctx| decoder::float8_from_sql(b)?);
    coerce_bytes!(coerce_date32, Date32, |b, ctx| decoder::read_date32(b)?);

    coerce_bytes!(coerce_time64, Time64, |b, ctx| {
        let unit = match ctx.field().data_type() {
            DataType::Time64(u) => *u,
            _ => unreachable!(),
        };
        scale_from_micros(decoder::time_from_sql(b)?, unit)?
    });
    coerce_bytes!(coerce_timestamp, Timestamp, |b, ctx| {
        let unit = match ctx.field().data_type() {
            DataType::Timestamp(u, _) => *u,
            _ => unreachable!(),
        };
        scale_from_micros(decoder::read_timestamp_micros(b)?, unit)?
    });
    coerce_bytes!(coerce_interval, Interval, |b, ctx| interval_native(b)?);

    coerce_bytes!(coerce_binary, Binary, |b, ctx| b.to_vec().into_boxed_slice());
    coerce_bytes!(coerce_largebinary, LargeBinary, |b, ctx| b.to_vec().into_boxed_slice());
    coerce_bytes!(coerce_binaryview, BinaryView, |b, ctx| b.to_vec().into_boxed_slice());

    unsupported! {
        coerce_null, Null;
        coerce_int8, Int8;
        coerce_uint8, UInt8;
        coerce_uint16, UInt16;
        coerce_float16, Float16;
        coerce_date64, Date64;
        coerce_time32, Time32;
        coerce_duration, Duration;
        coerce_fixedsizebinary, FixedSizeBinary;
        #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
        coerce_decimal32, Decimal32;
        #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
        coerce_decimal64, Decimal64;
        coerce_fixedsizelist, FixedSizeList;
        coerce_struct, Struct;
        coerce_map, Map;
    }

    // OID-routed textual/decimal coercions read `src.oid`, which a macro body
    // can't carry (hygiene), so they're written out.
    fn coerce_utf8<'r>(
        &self,
        src: PgField<'r>,
        ctx: &mut Ctx<'_, types::Utf8>,
    ) -> Coerced<PgErr> {
        Ok(match src.bytes {
            None => ctx.set_null(),
            Some(b) => ctx.set(text_by_oid(src.oid, b)?.into_boxed_str()),
        })
    }

    fn coerce_largeutf8<'r>(
        &self,
        src: PgField<'r>,
        ctx: &mut Ctx<'_, types::LargeUtf8>,
    ) -> Coerced<PgErr> {
        Ok(match src.bytes {
            None => ctx.set_null(),
            Some(b) => ctx.set(text_by_oid(src.oid, b)?.into_boxed_str()),
        })
    }

    fn coerce_utf8view<'r>(
        &self,
        src: PgField<'r>,
        ctx: &mut Ctx<'_, types::Utf8View>,
    ) -> Coerced<PgErr> {
        Ok(match src.bytes {
            None => ctx.set_null(),
            Some(b) => ctx.set(text_by_oid(src.oid, b)?.into_boxed_str()),
        })
    }

    fn coerce_decimal128<'r>(
        &self,
        src: PgField<'r>,
        ctx: &mut Ctx<'_, types::Decimal128>,
    ) -> Coerced<PgErr> {
        Ok(match src.bytes {
            None => ctx.set_null(),
            Some(b) => {
                let (p, s) = decimal_params(ctx.field());
                ctx.set(decimal_from_text::<Decimal128Type>(src.oid, b, p, s)?)
            }
        })
    }

    fn coerce_decimal256<'r>(
        &self,
        src: PgField<'r>,
        ctx: &mut Ctx<'_, types::Decimal256>,
    ) -> Coerced<PgErr> {
        Ok(match src.bytes {
            None => ctx.set_null(),
            Some(b) => {
                let (p, s) = decimal_params(ctx.field());
                ctx.set(decimal_from_text::<Decimal256Type>(src.oid, b, p, s)?)
            }
        })
    }

    fn coerce_list<'r>(
        &self,
        src: PgField<'r>,
        ctx: &mut Ctx<'_, types::List>,
    ) -> Coerced<PgErr> {
        Ok(match src.bytes {
            None => ctx.set_null(),
            Some(b) => {
                let value = {
                    let DataType::List(child) = ctx.field().data_type() else {
                        unreachable!()
                    };
                    self.list_items(child, src.oid, b)?
                };
                ctx.set(value)
            }
        })
    }

    fn coerce_largelist<'r>(
        &self,
        src: PgField<'r>,
        ctx: &mut Ctx<'_, types::LargeList>,
    ) -> Coerced<PgErr> {
        Ok(match src.bytes {
            None => ctx.set_null(),
            Some(b) => {
                let value = {
                    let DataType::LargeList(child) = ctx.field().data_type() else {
                        unreachable!()
                    };
                    self.list_items(child, src.oid, b)?
                };
                ctx.set(value)
            }
        })
    }
}

impl PgCodec {
    /// Decode a non-NULL PG wire value of arrow type `dt` (element OID `oid`)
    /// into an [`AnyValue`]. Drives list-element recursion.
    fn decode_any(&self, dt: &DataType, oid: u32, b: &[u8]) -> Result<AnyValue, PgErr> {
        use DataType as D;
        Ok(match dt {
            D::Boolean => AnyValue::Boolean(decoder::bool_from_sql(b)?),
            D::Int16 => AnyValue::Int16(decoder::int2_from_sql(b)?),
            D::Int32 => AnyValue::Int32(decoder::int4_from_sql(b)?),
            D::Int64 => AnyValue::Int64(decoder::int8_from_sql(b)?),
            D::UInt32 => AnyValue::UInt32(decoder::oid_from_sql(b)?),
            D::UInt64 => AnyValue::UInt64(decoder::lsn_from_sql(b)?),
            D::Float32 => AnyValue::Float32(decoder::float4_from_sql(b)?),
            D::Float64 => AnyValue::Float64(decoder::float8_from_sql(b)?),
            D::Date32 => AnyValue::Date32(decoder::read_date32(b)?),
            D::Time64(u) => AnyValue::Time64(scale_from_micros(decoder::time_from_sql(b)?, *u)?),
            D::Timestamp(u, _) => {
                AnyValue::Timestamp(scale_from_micros(decoder::read_timestamp_micros(b)?, *u)?)
            }
            D::Interval(_) => AnyValue::Interval(interval_native(b)?),
            D::Utf8 => AnyValue::Utf8(text_by_oid(oid, b)?.into_boxed_str()),
            D::LargeUtf8 => AnyValue::LargeUtf8(text_by_oid(oid, b)?.into_boxed_str()),
            D::Utf8View => AnyValue::Utf8View(text_by_oid(oid, b)?.into_boxed_str()),
            D::Binary => AnyValue::Binary(b.to_vec().into_boxed_slice()),
            D::LargeBinary => AnyValue::LargeBinary(b.to_vec().into_boxed_slice()),
            D::BinaryView => AnyValue::BinaryView(b.to_vec().into_boxed_slice()),
            D::Decimal128(p, s) => {
                AnyValue::Decimal128(decimal_from_text::<Decimal128Type>(oid, b, *p, *s)?)
            }
            D::Decimal256(p, s) => {
                AnyValue::Decimal256(decimal_from_text::<Decimal256Type>(oid, b, *p, *s)?)
            }
            D::List(child) => AnyValue::List(self.list_items(child, oid, b)?),
            D::LargeList(child) => AnyValue::LargeList(self.list_items(child, oid, b)?),
            other => {
                return Err(PgErr::Unsupported(format!("unsupported list element type: {other}")));
            }
        })
    }

    fn list_items(
        &self,
        child: &Field,
        array_oid: u32,
        bytes: &[u8],
    ) -> Result<Vec<Option<AnyValue>>, PgErr> {
        let elem_oid = element_oid(array_oid);
        let child_dt = child.data_type();
        let mut items = Vec::new();
        decoder::for_each_array_element(bytes, |item| -> Result<(), PgErr> {
            match item {
                None if !child.is_nullable() => {
                    return Err(PgErr::Encode(format!(
                        "null element in array of non-nullable '{}'",
                        child.name()
                    )));
                }
                None => items.push(None),
                Some(b) => items.push(Some(self.decode_any(child_dt, elem_oid, b)?)),
            }
            Ok(())
        })?;
        Ok(items)
    }
}

fn unsupported_target(oid: u32, target: &DataType) -> PgErr {
    let source = Type::from_oid(oid).map_or_else(|| format!("type {oid}"), |t| t.name().into());
    PgErr::Unsupported(format!("{source} into an arrow {target} column"))
}

/// The element type OID of a PG array type OID, or `0` if unknown.
fn element_oid(array_oid: u32) -> u32 {
    match Type::from_oid(array_oid).map(|t| t.kind().clone()) {
        Some(Kind::Array(elem)) => elem.oid(),
        _ => 0,
    }
}

/// `value * mul / div` with flooring division (pre-epoch values keep exact unit
/// boundaries), scaling microseconds to the column's `TimeUnit`.
fn scale_from_micros(v: i64, unit: TimeUnit) -> Result<i64, PgErr> {
    let (mul, div) = match unit {
        TimeUnit::Second => (1, 1_000_000),
        TimeUnit::Millisecond => (1, 1_000),
        TimeUnit::Microsecond => (1, 1),
        TimeUnit::Nanosecond => (1_000, 1),
    };
    let v = if mul != 1 {
        v.checked_mul(mul)
            .ok_or_else(|| PgErr::Encode("temporal value out of range".into()))?
    } else {
        v
    };
    Ok(if div != 1 { v.div_euclid(div) } else { v })
}

fn interval_native(b: &[u8]) -> Result<IntervalState, PgErr> {
    let (months, days, nanos) = decoder::interval_from_sql(b)?;
    Ok(IntervalState::MonthDayNano(IntervalMonthDayNano::new(months, days, nanos)))
}

fn decimal_params(field: &Field) -> (u8, i8) {
    match field.data_type() {
        DataType::Decimal128(p, s) | DataType::Decimal256(p, s) => (*p, *s),
        _ => unreachable!(),
    }
}

fn decimal_from_text<T: DecimalType>(
    oid: u32,
    b: &[u8],
    precision: u8,
    scale: i8,
) -> Result<T::Native, PgErr> {
    let mut buf = String::new();
    text_into(oid, b, &mut buf)?;
    Ok(parse_decimal::<T>(&buf, precision, scale)?)
}

/// Render a textual PG value to a `String`, choosing the decoder by the value's
/// OID (numeric, uuid, jsonb, geometry, ranges, …); anything else is raw text.
fn text_by_oid(oid: u32, b: &[u8]) -> Result<String, PgErr> {
    let mut out = String::new();
    text_into(oid, b, &mut out)?;
    Ok(out)
}

fn text_into(oid: u32, b: &[u8], out: &mut String) -> Result<(), PgErr> {
    let tp = Type::from_oid(oid);
    match tp {
        Some(t) if t == Type::JSONB => decoder::write_jsonb(b, out)?,
        Some(t) if t == Type::CHAR => decoder::write_char(b, out)?,
        Some(t) if t == Type::UUID => decoder::write_uuid(b, out)?,
        Some(t) if t == Type::NUMERIC => decoder::write_numeric(b, out)?,
        Some(t) if t == Type::MONEY => decoder::write_money(b, out)?,
        Some(t) if t == Type::BIT || t == Type::VARBIT => decoder::write_bit_string(b, out)?,
        Some(t) if t == Type::TIMETZ => decoder::write_timetz(b, out)?,
        Some(t) if t == Type::POINT => decoder::write_point(b, out)?,
        Some(t) if t == Type::LSEG => decoder::write_lseg(b, out)?,
        Some(t) if t == Type::PATH => decoder::write_path(b, out)?,
        Some(t) if t == Type::BOX => decoder::write_box(b, out)?,
        Some(t) if t == Type::POLYGON => decoder::write_polygon(b, out)?,
        Some(t) if t == Type::LINE => decoder::write_line(b, out)?,
        Some(t) if t == Type::CIRCLE => decoder::write_circle(b, out)?,
        Some(t) if t == Type::CIDR || t == Type::INET => decoder::write_inet(b, out)?,
        Some(t) if t == Type::MACADDR || t == Type::MACADDR8 => decoder::write_mac(b, out)?,
        Some(t) if t == Type::INT4_RANGE => decoder::write_int4_range(b, out)?,
        Some(t) if t == Type::INT8_RANGE => decoder::write_int8_range(b, out)?,
        Some(t) if t == Type::NUM_RANGE => decoder::write_num_range(b, out)?,
        Some(t) if t == Type::TS_RANGE => decoder::write_ts_range(b, out)?,
        Some(t) if t == Type::TSTZ_RANGE => decoder::write_tstz_range(b, out)?,
        Some(t) if t == Type::DATE_RANGE => decoder::write_date_range(b, out)?,
        // text / varchar / name / xml / json / jsonpath / unknown / anything else
        _ => decoder::write_text(b, out)?,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::arrow::array::{
        Array, Date32Array, Int32Array, ListArray, StringArray, TimestampMicrosecondArray,
    };
    use crate::arrow::datatypes::{DataType, Field, FieldRef, Schema, TimeUnit};
    use crate::encode::Batcher;

    use super::*;

    const INT4: u32 = 23;
    const TEXT: u32 = 25;
    const DATE: u32 = 1082;
    const TIMESTAMP: u32 = 1114;
    const UUID: u32 = 2950;
    const INT4_ARRAY: u32 = 1007;

    fn field(name: &str, dt: DataType, nullable: bool) -> FieldRef {
        Arc::new(Field::new(name, dt, nullable))
    }

    fn col(name: &str, oid: u32, value: Option<Vec<u8>>) -> PgColumn {
        PgColumn { name: name.to_string(), oid, value }
    }

    #[test]
    fn decodes_wire_bytes_into_columns() {
        let fields = vec![
            field("id", DataType::Int32, false),
            field("name", DataType::Utf8, true),
        ];
        let mut batcher = Batcher::new(PgCodec, fields, 8);

        batcher
            .push(&PgRow::new([
                col("id", INT4, Some(42i32.to_be_bytes().to_vec())),
                col("name", TEXT, Some(b"ada".to_vec())),
            ]))
            .unwrap();
        batcher
            .push(&PgRow::new([
                col("id", INT4, Some(7i32.to_be_bytes().to_vec())),
                col("name", TEXT, None), // SQL NULL
            ]))
            .unwrap();

        let batch = batcher.finish().unwrap();
        assert_eq!(batch.num_rows(), 2);

        let ids = batch.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(ids.value(0), 42);
        assert_eq!(ids.value(1), 7);

        let names = batch.column(1).as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(names.value(0), "ada");
        assert!(names.is_null(1));
    }

    #[test]
    fn missing_required_column_errors() {
        let fields = vec![field("id", DataType::Int32, false)];
        let mut batcher = Batcher::new(PgCodec, fields, 8);

        let err = batcher.push(&PgRow::default()).unwrap_err().to_string();
        assert!(err.contains("missing required field: id"), "{err}");
    }

    #[test]
    fn decodes_temporal_with_epoch_shift() {
        let fields = vec![
            field("d", DataType::Date32, true),
            field("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
        ];
        let mut batcher = Batcher::new(PgCodec, fields, 8);

        batcher
            .push(&PgRow::new([
                col("d", DATE, Some(0i32.to_be_bytes().to_vec())),
                col("ts", TIMESTAMP, Some(0i64.to_be_bytes().to_vec())),
            ]))
            .unwrap();

        let batch = batcher.finish().unwrap();
        let d = batch.column(0).as_any().downcast_ref::<Date32Array>().unwrap();
        assert_eq!(d.value(0), 10_957);
        let ts = batch
            .column(1)
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .unwrap();
        assert_eq!(ts.value(0), 946_684_800_000_000);
    }

    #[test]
    fn utf8_column_decodes_by_oid() {
        let fields = vec![
            field("note", DataType::Utf8, true),
            field("id", DataType::Utf8, true),
        ];
        let mut batcher = Batcher::new(PgCodec, fields, 8);

        batcher
            .push(&PgRow::new([
                col("note", TEXT, Some(b"hello".to_vec())),
                col("id", UUID, Some(vec![0u8; 16])),
            ]))
            .unwrap();

        let batch = batcher.finish().unwrap();
        let note = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(note.value(0), "hello");
        let id = batch.column(1).as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(id.value(0), "00000000-0000-0000-0000-000000000000");
    }

    #[test]
    fn decodes_int_array() {
        let item = Arc::new(Field::new("item", DataType::Int32, true));
        let fields = vec![field("xs", DataType::List(item), true)];
        let mut batcher = Batcher::new(PgCodec, fields, 8);

        // PG binary array: ndim=1, has_null=0, elem_oid=INT4, dim len=2 lower=1,
        // then each element: len(4) + value.
        let mut wire = Vec::new();
        wire.extend_from_slice(&1i32.to_be_bytes()); // ndim
        wire.extend_from_slice(&0i32.to_be_bytes()); // flags (has null)
        wire.extend_from_slice(&INT4.to_be_bytes()); // element oid
        wire.extend_from_slice(&2i32.to_be_bytes()); // dim length
        wire.extend_from_slice(&1i32.to_be_bytes()); // lower bound
        for v in [10i32, 20i32] {
            wire.extend_from_slice(&4i32.to_be_bytes());
            wire.extend_from_slice(&v.to_be_bytes());
        }

        batcher.push(&PgRow::new([col("xs", INT4_ARRAY, Some(wire))])).unwrap();

        let batch = batcher.finish().unwrap();
        let lists = batch.column(0).as_any().downcast_ref::<ListArray>().unwrap();
        let first = lists.value(0);
        let ints = first.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(ints.len(), 2);
        assert_eq!(ints.value(0), 10);
        assert_eq!(ints.value(1), 20);
    }

    fn ids(names: &[&str], row: &PgRow) -> Vec<i32> {
        let fields = names.iter().map(|name| field(name, DataType::Int32, false)).collect();
        let mut batcher = Batcher::new(PgCodec, fields, 8);
        batcher.push(row).unwrap();
        let batch = batcher.finish().unwrap();
        let value = |i| batch.column(i).as_any().downcast_ref::<Int32Array>().unwrap().value(0);
        (0..names.len()).map(value).collect()
    }

    #[test]
    fn repeated_column_names_read_by_position() {
        let int = |name, v: i32| col(name, INT4, Some(v.to_be_bytes().to_vec()));
        let row = PgRow::new([int("id", 1), int("id", 2)]);
        assert_eq!(ids(&["id", "id"], &row), [1, 2]);
    }

    #[test]
    fn reordered_schema_reads_by_name() {
        let int = |name, v: i32| col(name, INT4, Some(v.to_be_bytes().to_vec()));
        let row = PgRow::new([int("a", 1), int("b", 2), int("c", 3)]);
        assert_eq!(ids(&["c", "a"], &row), [3, 1]);
    }

    /// Wire form of the one-dimensional array `{1,NULL}`.
    fn array_with_null() -> Vec<u8> {
        let mut wire = Vec::new();
        for v in [1i32, 1, INT4 as i32, 2, 1, 4, 1, -1] {
            wire.extend_from_slice(&v.to_be_bytes());
        }
        wire
    }

    #[test]
    fn null_in_non_nullable_column_is_a_row_error() {
        use crate::encode::{BatchError, Encoder, OnRowError};

        let schema = Schema::new(vec![
            field("s", DataType::Utf8, true),
            field("n", DataType::Int32, false),
        ]);
        let row = |n: Option<i32>| {
            PgRow::new([
                col("s", TEXT, None),
                col("n", INT4, n.map(|n| n.to_be_bytes().to_vec())),
            ])
        };
        let rows = [row(Some(1)), row(None), row(Some(3))];
        let encoder = || Encoder::new(PgCodec, &schema).unwrap();

        let results: Vec<_> = encoder().encode(&rows).collect();
        assert!(
            matches!(&results[0], Err(BatchError::Row { column, row: 1, .. }) if &**column == "n"),
            "{results:?}"
        );
        assert_eq!(results[1].as_ref().unwrap().num_rows(), 2);

        let mut batches = encoder().with_on_row_error(OnRowError::Skip).encode(&rows);
        let batch = batches.next().unwrap().unwrap();
        let n = batch.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(n.values(), &[1, 3]);
        assert!(batches.next().is_none());
        assert_eq!(batches.skipped(), 1);
    }

    #[test]
    fn null_in_array_of_non_nullable_items_is_a_row_error() {
        use crate::encode::{BatchError, Encoder};

        for nullable in [true, false] {
            let item = field("item", DataType::Int32, nullable);
            let schema = Schema::new(vec![field("xs", DataType::List(item), true)]);
            let mut encoder = Encoder::new(PgCodec, &schema).unwrap();
            let pushed = encoder.push(&PgRow::new([col("xs", INT4_ARRAY, Some(array_with_null()))]));
            if nullable {
                pushed.unwrap();
                assert_eq!(encoder.flush().unwrap().unwrap().num_rows(), 1);
            } else {
                assert!(matches!(pushed, Err(BatchError::Row { .. })), "{:?}", encoder.flush());
            }
        }
    }

    /// Every arrow type either decodes or is a row error: a value never turns
    /// into a null. The wire bytes fit no particular type, so other decode errors
    /// are fine here.
    #[test]
    fn values_never_become_null() {
        use DataType as D;
        let item = field("item", D::Int32, true);
        let entries = D::Struct(vec![field("k", D::Utf8, false), field("v", D::Int32, true)].into());
        let unsupported = [
            D::Null, D::Int8, D::UInt8, D::UInt16, D::Float16, D::Date64,
            D::Time32(TimeUnit::Second), D::Duration(TimeUnit::Second), D::FixedSizeBinary(4),
            #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
            D::Decimal32(5, 0),
            #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
            D::Decimal64(5, 0),
            D::FixedSizeList(item.clone(), 1), D::Struct(vec![item.clone()].into()),
            D::Map(field("entries", entries, false), false),
        ];
        let supported = [
            D::Boolean, D::Int16, D::Int32, D::Int64, D::UInt32, D::UInt64, D::Float32, D::Float64,
            D::Date32, D::Time64(TimeUnit::Microsecond), D::Timestamp(TimeUnit::Microsecond, None),
            D::Interval(crate::arrow::datatypes::IntervalUnit::MonthDayNano), D::Utf8, D::LargeUtf8,
            D::Utf8View, D::Binary, D::LargeBinary, D::BinaryView, D::Decimal128(5, 0),
            D::Decimal256(5, 0), D::List(item.clone()), D::LargeList(item),
        ];
        let push = |dt: &DataType, value: Option<Vec<u8>>| {
            let mut b = Batcher::new(PgCodec, vec![field("c", dt.clone(), true)], 1);
            b.push(&PgRow::new([col("c", INT4, value)]))?;
            Ok::<_, PgErr>(b.finish()?.column(0).logical_null_count())
        };
        let five = || Some(5i32.to_be_bytes().to_vec());

        for dt in &unsupported {
            let error = push(dt, five()).unwrap_err();
            assert!(matches!(error, PgErr::Unsupported(_)), "{dt}: {error}");
            assert!(error.to_string().contains("int4 into an arrow"), "{error}");
        }
        for dt in &supported {
            assert!(!matches!(push(dt, five()), Ok(1..) | Err(PgErr::Unsupported(_))), "{dt}");
        }
        for dt in unsupported.iter().chain(&supported) {
            assert_eq!(push(dt, None).unwrap(), 1, "{dt}");
        }
    }
}
