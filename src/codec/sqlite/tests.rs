use std::sync::Arc;

use crate::arrow::array::{ArrayRef, AsArray};
#[cfg(any(feature = "sqlite-rusqlite", feature = "sqlite-sqlx"))]
use crate::arrow::array::{Array, RecordBatch};
use crate::arrow::datatypes::*;
use crate::arrow::util::display::array_value_to_string;
use crate::encode::{BatchError, Encoder};

use super::*;

/// One value through a nullable column of `data_type`, as arrow displays it
/// (`""` = null).
fn encode_with(codec: SqliteCodec, data_type: DataType, value: SqliteValue) -> Result<String, String> {
    let schema = Schema::new(vec![Field::new("c", data_type, true)]);
    let mut encoder = Encoder::new(codec, &schema).unwrap();
    match encoder.push(&SqliteRow::new([("c", value)])) {
        Ok(_) => {}
        Err(BatchError::Row { source, .. }) => return Err(source.to_string()),
        Err(other) => panic!("not a row error: {other}"),
    }
    let batch = encoder.flush().unwrap().unwrap();
    Ok(array_value_to_string(batch.column(0), 0).unwrap())
}

fn encode(data_type: DataType, value: SqliteValue) -> Result<String, String> {
    encode_with(SqliteCodec::default(), data_type, value)
}

fn int(v: i64) -> SqliteValue {
    SqliteValue::Integer(v)
}
fn real(v: f64) -> SqliteValue {
    SqliteValue::Real(v)
}
fn text(v: &str) -> SqliteValue {
    SqliteValue::Text(v.into())
}
fn blob(v: &[u8]) -> SqliteValue {
    SqliteValue::Blob(v.into())
}

const MICROS: DataType = DataType::Timestamp(TimeUnit::Microsecond, None);

#[test]
fn values_convert() {
    use DataType as D;
    for (data_type, value, expected) in [
        (D::Boolean, int(1), "true"),
        (D::Boolean, int(0), "false"),
        (D::Int8, int(-128), "-128"),
        (D::Int64, int(i64::MIN), "-9223372036854775808"),
        (D::UInt32, int(4_294_967_295), "4294967295"),
        (D::Float64, real(1.5), "1.5"),
        (D::Float64, int(3), "3.0"),
        (D::Float32, real(1.5), "1.5"),
        (D::Float16, real(1.5), "1.5"),
        (D::Utf8, text("héllo"), "héllo"),
        (D::LargeUtf8, int(42), "42"),
        (D::Utf8View, real(2.0), "2.0"),
        (D::Binary, blob(&[0xde, 0xad]), "dead"),
        (D::BinaryView, text("A"), "41"),
        (D::FixedSizeBinary(2), blob(&[1, 2]), "0102"),
        (D::Decimal128(10, 2), int(5), "5.00"),
        (D::Decimal128(10, 2), text("1.25"), "1.25"),
        // 28.999999999999996: arithmetic noise rounds away.
        (D::Decimal128(10, 2), real(0.29 * 100.0), "29.00"),
        (D::Decimal256(10, 2), real(-1.5), "-1.50"),
        (D::Date32, text("2024-02-29"), "2024-02-29"),
        (D::Date32, int(86_400), "1970-01-02"),
        (D::Date64, text("1970-01-02"), "1970-01-02T00:00:00"),
        (D::Time32(TimeUnit::Second), text("23:59"), "23:59:00"),
        (D::Time64(TimeUnit::Microsecond), text("01:02:03.5"), "01:02:03.500"),
        (MICROS, text("2024-01-02 03:04:05"), "2024-01-02T03:04:05"),
        (MICROS, text("2024-01-02T03:04:05+01:00"), "2024-01-02T02:04:05"),
        (MICROS, text("9999-12-31"), "9999-12-31T00:00:00"),
        (MICROS, int(1), "1970-01-01T00:00:01"),
        (MICROS, real(2_440_588.0), "1970-01-01T12:00:00"),
    ] {
        let label = format!("{value:?} as {data_type}");
        assert_eq!(encode(data_type, value).as_deref(), Ok(expected), "{label}");
    }
}

#[test]
fn unfit_values_are_row_errors() {
    use DataType as D;
    let item = Arc::new(Field::new("item", D::Int64, true));
    for (data_type, value, expected) in [
        (D::Int8, int(128), "invalid Int8 value: 128"),
        (D::UInt64, int(-1), "invalid UInt64 value: -1"),
        (D::Int64, real(1.0), "expected a Int64 value, found REAL"),
        (D::Int64, text("1"), "expected a Int64 value, found TEXT"),
        (D::Boolean, text("true"), "expected a boolean value, found TEXT"),
        // 2^53 + 1 has no double.
        (D::Float64, int(9_007_199_254_740_993), "invalid Float64 value: 9007199254740993"),
        (D::Float32, real(1e300), "invalid Float32 value: 1e300"),
        (D::Float16, real(1e6), "invalid Float16 value: 1000000.0"),
        (D::Utf8, blob(b"text"), "expected a text value, found BLOB"),
        (D::Binary, int(1), "expected a blob value, found INTEGER"),
        (D::FixedSizeBinary(2), blob(&[1]), "invalid FixedSizeBinary value: a blob of 1 bytes"),
        (D::Decimal128(3, 2), int(10), "invalid decimal value: 10"),
        (D::Decimal128(10, 2), real(f64::INFINITY), "invalid decimal value: inf"),
        (D::Decimal128(10, 2), text("abc"), "invalid decimal value: \"abc\""),
        (D::Date32, text("2024-01-01 10:00"), "invalid date value: \"2024-01-01 10:00\""),
        (D::Time64(TimeUnit::Nanosecond), int(1), "expected a time value, found INTEGER"),
        (MICROS, text("yesterday"), "invalid timestamp value: \"yesterday\""),
        (MICROS, blob(&[]), "expected a timestamp value, found BLOB"),
        (MICROS, int(i64::MAX), "invalid timestamp value: 9223372036854775807"),
        // Not silently null.
        (D::List(item), text("[1]"), "SQLite values can't be encoded as List"),
        (D::Duration(TimeUnit::Second), int(1), "SQLite values can't be encoded as Duration"),
        (D::Null, int(1), "SQLite values can't be encoded as Null"),
    ] {
        let label = format!("{value:?} as {data_type}");
        assert_eq!(encode(data_type, value), Err(expected.into()), "{label}");
    }
}

#[test]
fn null_is_null_in_every_type() {
    use DataType as D;
    let item = Arc::new(Field::new("item", D::Int64, true));
    for data_type in [D::Null, D::Int64, D::Utf8, D::Decimal128(5, 1), MICROS, D::List(item)] {
        assert_eq!(encode(data_type, SqliteValue::Null).as_deref(), Ok(""));
    }
}

#[test]
fn integer_timestamp_unit() {
    let codec = SqliteCodec::default().with_integer_timestamps(TimeUnit::Millisecond);
    assert_eq!(encode_with(codec, MICROS, int(1500)).unwrap(), "1970-01-01T00:00:01.500");
    assert_eq!(encode_with(codec, DataType::Date32, int(86_400_000)).unwrap(), "1970-01-02");
}

#[test]
fn repeated_column_names_go_by_position() {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("id", DataType::Int64, false),
    ]);
    let row = SqliteRow::new([("id", int(1)), ("id", int(2))]);
    let batch = Encoder::new(SqliteCodec::default(), &schema).unwrap().encode([row]).next();
    assert_eq!(ints(batch.unwrap().unwrap().column(1)), [2]);
}

fn ints(array: &ArrayRef) -> Vec<i64> {
    array.as_primitive::<Int64Type>().values().to_vec()
}

/// A table with the common declared types. Row 1 has a value in every column,
/// row 2 only NULLs.
#[cfg(any(feature = "sqlite-rusqlite", feature = "sqlite-sqlx"))]
const SETUP: &str = "
    CREATE TABLE t (
        i INTEGER, r REAL, s VARCHAR(20), b BLOB, flag BOOLEAN,
        d DATE, tm TIME, at DATETIME
    );
    INSERT INTO t VALUES (
        7, 1.5, 'héllo', x'dead', 1, '2024-02-29', '01:02:03', '2024-01-02 03:04:05'
    );
    INSERT INTO t DEFAULT VALUES;
";

#[cfg(any(feature = "sqlite-rusqlite", feature = "sqlite-sqlx"))]
fn check_table(batch: &RecordBatch) {
    let types: Vec<_> = batch.schema().fields().iter().map(|f| f.data_type().clone()).collect();
    let time = DataType::Time64(TimeUnit::Microsecond);
    assert_eq!(types, [
        DataType::Int64, DataType::Float64, DataType::Utf8, DataType::Binary, DataType::Boolean,
        DataType::Date32, time, MICROS,
    ]);
    let row = |index| -> Vec<String> {
        batch.columns().iter().map(|c| array_value_to_string(c, index).unwrap()).collect()
    };
    assert_eq!(row(0), [
        "7", "1.5", "héllo", "dead", "true", "2024-02-29", "01:02:03", "2024-01-02T03:04:05",
    ]);
    assert!(batch.columns().iter().all(|c| c.is_null(1)));
}

/// Types `count(*)`, which has no declared type, by its name in the result.
#[cfg(any(feature = "sqlite-rusqlite", feature = "sqlite-sqlx"))]
struct CountMapping;

#[cfg(any(feature = "sqlite-rusqlite", feature = "sqlite-sqlx"))]
impl SqliteTypeMapping for CountMapping {
    fn resolve(&self, column: &str, decl_type: Option<&str>) -> Option<DataType> {
        match column {
            "n" => Some(DataType::Int64),
            _ => DefaultSqliteTypeMapping.resolve(column, decl_type),
        }
    }
}

#[cfg(feature = "sqlite-rusqlite")]
mod rusqlite {
    use ::rusqlite::Connection;

    use super::*;
    use crate::arrow::record_batch::RecordBatchReader;
    use crate::encode::OnRowError;

    fn db(sql: &str) -> Connection {
        let db = Connection::open_in_memory().unwrap();
        db.execute_batch(sql).unwrap();
        db
    }

    fn int_schema(names: &[&str]) -> Schema {
        Schema::new(names.iter().map(|n| Field::new(*n, DataType::Int64, true)).collect::<Vec<_>>())
    }

    #[test]
    fn schema_and_rows_from_statement() {
        let db = db(SETUP);
        let mut stmt = db.prepare("SELECT * FROM t").unwrap();
        let encoder = Encoder::from_stmt(&stmt).unwrap();
        let batches: Vec<_> = encoder.encode_rusqlite(stmt.query([]).unwrap()).collect();
        assert_eq!(batches.len(), 1);
        check_table(batches[0].as_ref().unwrap());
    }

    #[test]
    fn columns_without_a_type_need_a_mapping() {
        let db = db("CREATE TABLE t (x, id UUID)");
        let mut stmt = db.prepare("SELECT count(*) AS n FROM t").unwrap();
        let Err(error) = Encoder::from_stmt(&stmt) else { panic!("n has no declared type") };
        assert!(error.to_string().contains("'n' (no declared type)"), "{error}");

        let encoder = Encoder::from_stmt_with(&CountMapping, &stmt).unwrap();
        let batch = encoder.encode_rusqlite(stmt.query([]).unwrap()).next().unwrap().unwrap();
        assert_eq!(ints(batch.column(0)), [0]);

        let stmt = db.prepare("SELECT id FROM t").unwrap();
        let Err(error) = Encoder::from_stmt(&stmt) else { panic!("UUID has no mapping") };
        assert!(error.to_string().contains("'id' (declared as UUID)"), "{error}");
    }

    #[test]
    fn batches_and_row_errors() {
        let db = db("CREATE TABLE t (x INTEGER);
                     INSERT INTO t VALUES (1), ('oops'), (3), (4);");
        let mut stmt = db.prepare("SELECT x FROM t").unwrap();

        let encoder = Encoder::from_stmt(&stmt).unwrap().with_batch_size(2);
        let results: Vec<_> = encoder.encode_rusqlite(stmt.query([]).unwrap()).collect();
        assert_eq!(results.len(), 3);
        assert!(matches!(&results[0], Err(BatchError::Row { row: 1, .. })), "{results:?}");
        assert_eq!(ints(results[1].as_ref().unwrap().column(0)), [1, 3]);
        assert_eq!(ints(results[2].as_ref().unwrap().column(0)), [4]);

        let encoder = Encoder::from_stmt(&stmt).unwrap().with_on_row_error(OnRowError::Skip);
        let mut batches = encoder.encode_rusqlite(stmt.query([]).unwrap());
        assert_eq!(ints(batches.next().unwrap().unwrap().column(0)), [1, 3, 4]);
        assert!(batches.next().is_none());
        assert_eq!(batches.skipped(), 1);
    }

    #[test]
    fn a_failing_query_ends_the_batches() {
        let db = db("CREATE TABLE t (x INTEGER); INSERT INTO t VALUES (1), (-9223372036854775808);");
        // abs() of the smallest integer overflows, on the second row.
        let mut stmt = db.prepare("SELECT abs(x) AS n FROM t").unwrap();
        let encoder = Encoder::new(SqliteCodec::default(), &int_schema(&["n"])).unwrap();
        let mut batches = encoder.encode_rusqlite(stmt.query([]).unwrap());
        let error = batches.next().unwrap().unwrap_err();
        assert!(matches!(error, BatchError::Source(SqliteEncodeError::Rusqlite(_))), "{error}");
        assert!(batches.next().is_none());
    }

    #[test]
    fn column_selection() {
        let db = db("CREATE TABLE t (a INTEGER, b INTEGER); INSERT INTO t VALUES (1, 2);");
        let encode = |sql: &str, encoder: Encoder<SqliteCodec>| {
            let mut stmt = db.prepare(sql).unwrap();
            let batch = encoder.encode_rusqlite(stmt.query([]).unwrap()).next().unwrap().unwrap();
            batch.columns().iter().map(|c| ints(c)[0]).collect::<Vec<_>>()
        };
        let encoder = |names| Encoder::new(SqliteCodec::default(), &int_schema(names)).unwrap();
        assert_eq!(encode("SELECT a, b FROM t", encoder(&["b", "a"])), [2, 1]);
        assert_eq!(encode("SELECT a AS x, b AS x FROM t", encoder(&["x", "x"])), [1, 2]);
        let renamed = encoder(&["z"]).rename("z", "b").unwrap();
        assert_eq!(encode("SELECT a, b FROM t", renamed), [2]);
    }

    /// The statement is prepared, then the table changes: SQLite prepares it
    /// again when it runs, with other columns.
    #[test]
    fn columns_changed_since_prepare() {
        let db = db("CREATE TABLE t (a INTEGER, b INTEGER); INSERT INTO t VALUES (1, 2);");
        let mut stmt = db.prepare("SELECT * FROM t").unwrap();
        let encoder = Encoder::from_stmt(&stmt).unwrap();
        db.execute_batch("ALTER TABLE t DROP COLUMN a").unwrap();
        let batch = encoder.encode_rusqlite(stmt.query([]).unwrap()).next().unwrap().unwrap();
        assert!(batch.column(0).is_null(0));
        assert_eq!(ints(batch.column(1)), [2]);
    }

    #[test]
    fn invalid_utf8_is_a_row_error() {
        let db = db("");
        let mut stmt = db.prepare("SELECT CAST(x'ff' AS TEXT) AS s").unwrap();
        let schema = Schema::new(vec![Field::new("s", DataType::Utf8, true)]);
        let encoder = Encoder::new(SqliteCodec::default(), &schema).unwrap();
        let error = encoder.encode_rusqlite(stmt.query([]).unwrap()).next().unwrap().unwrap_err();
        assert!(error.is_row(), "{error}");
    }

    #[test]
    fn codec_settings_reach_the_rows() {
        let db = db("");
        let mut stmt = db.prepare("SELECT 1500 AS at").unwrap();
        let codec = SqliteCodec::default().with_integer_timestamps(TimeUnit::Millisecond);
        let schema = Schema::new(vec![Field::new("at", MICROS, true)]);
        let encoder = Encoder::new(codec, &schema).unwrap();
        let batch = encoder.encode_rusqlite(stmt.query([]).unwrap()).next().unwrap().unwrap();
        assert_eq!(batch.column(0).as_primitive::<TimestampMicrosecondType>().value(0), 1_500_000);
    }

    #[test]
    fn record_batch_reader() {
        let db = db(SETUP);
        let mut stmt = db.prepare("SELECT * FROM t").unwrap();
        let encoder = Encoder::from_stmt(&stmt).unwrap();
        let mut reader = encoder.encode_rusqlite(stmt.query([]).unwrap()).into_reader();
        assert_eq!(reader.schema().fields().len(), 8);
        check_table(&reader.next().unwrap().unwrap());
    }
}

#[cfg(feature = "sqlite-sqlx")]
mod sqlx {
    use ::sqlx::{Connection, Executor, SqliteConnection, Statement};
    use futures::{StreamExt, TryStreamExt};

    use super::*;

    async fn db(sql: &str) -> SqliteConnection {
        let mut db = SqliteConnection::connect("sqlite::memory:").await.unwrap();
        ::sqlx::raw_sql(sql).execute(&mut db).await.unwrap();
        db
    }

    #[tokio::test]
    async fn schema_and_rows_from_statement() {
        let mut db = db(SETUP).await;
        let stmt = db.prepare("SELECT * FROM t").await.unwrap();
        let encoder = Encoder::from_stmt(&stmt).unwrap();
        let batches: Vec<_> =
            encoder.encode_rows(stmt.query().fetch(&mut db)).try_collect().await.unwrap();
        assert_eq!(batches.len(), 1);
        check_table(&batches[0]);
    }

    #[tokio::test]
    async fn columns_without_a_type_need_a_mapping() {
        let mut db = db("CREATE TABLE t (x)").await;
        let stmt = db.prepare("SELECT count(*) AS n FROM t").await.unwrap();
        let Err(error) = Encoder::from_stmt(&stmt) else { panic!("n has no declared type") };
        assert!(error.to_string().contains("'n' (no declared type)"), "{error}");

        let encoder = Encoder::from_stmt_with(&CountMapping, &stmt).unwrap();
        let mut batches = encoder.encode_rows(stmt.query().fetch(&mut db));
        assert_eq!(ints(batches.next().await.unwrap().unwrap().column(0)), [0]);
    }

    /// Values are read by their own type, not the column's.
    #[tokio::test]
    async fn row_errors_and_source_errors() {
        let mut db = db("CREATE TABLE t (x INTEGER);
                         INSERT INTO t VALUES (1), ('oops'), (3), (-9223372036854775808);").await;
        let stmt = db.prepare("SELECT x FROM t LIMIT 3").await.unwrap();
        let encoder = Encoder::from_stmt(&stmt).unwrap();
        let results: Vec<_> = encoder.encode_rows(stmt.query().fetch(&mut db)).collect().await;
        assert!(matches!(&results[0], Err(BatchError::Row { row: 1, .. })), "{results:?}");
        assert_eq!(ints(results[1].as_ref().unwrap().column(0)), [1, 3]);

        let stmt = db.prepare("SELECT abs(x) AS n FROM t WHERE x < 0").await.unwrap();
        let encoder = Encoder::from_stmt_with(&CountMapping, &stmt).unwrap();
        let results: Vec<_> = encoder.encode_rows(stmt.query().fetch(&mut db)).collect().await;
        assert!(
            matches!(&results[..], [Err(BatchError::Source(SqliteEncodeError::Sqlx(_)))]),
            "{results:?}"
        );
    }

    #[tokio::test]
    async fn repeated_and_renamed_columns() {
        let mut db = db("CREATE TABLE t (a INTEGER, b INTEGER); INSERT INTO t VALUES (1, 2);").await;
        let stmt = db.prepare("SELECT a AS x, b AS x, b AS y FROM t").await.unwrap();
        let schema = Schema::new(
            ["x", "x", "z"].map(|name| Field::new(name, DataType::Int64, true)).to_vec(),
        );
        let encoder = Encoder::new(SqliteCodec::default(), &schema).unwrap();
        let encoder = encoder.rename("z", "y").unwrap();
        let batch = encoder.encode_rows(stmt.query().fetch(&mut db)).next().await;
        let batch = batch.unwrap().unwrap();
        let values: Vec<_> = batch.columns().iter().map(|c| ints(c)[0]).collect();
        assert_eq!(values, [1, 2, 2]);
    }
}
