use std::sync::Arc;

use crate::arrow::array::AsArray;
use crate::arrow::datatypes::*;
use crate::arrow::util::display::array_value_to_string;
use crate::encode::{BatchError, Encoder};

use super::*;

/// One value through a nullable column of `data_type`, as arrow displays it
/// (`""` = null).
fn encode_with(codec: MysqlCodec, data_type: DataType, value: MysqlValue) -> Result<String, String> {
    let schema = Schema::new(vec![Field::new("c", data_type, true)]);
    let mut encoder = Encoder::new(codec, &schema).unwrap();
    match encoder.push(&MysqlRow::new([("c", value)])) {
        Ok(_) => {}
        Err(BatchError::Row { source, .. }) => return Err(source.to_string()),
        Err(other) => panic!("not a row error: {other}"),
    }
    let batch = encoder.flush().unwrap().unwrap();
    Ok(array_value_to_string(batch.column(0), 0).unwrap())
}

fn encode(data_type: DataType, value: MysqlValue) -> Result<String, String> {
    encode_with(MysqlCodec::default(), data_type, value)
}

fn text(v: &str) -> MysqlValue {
    MysqlValue::Bytes(v.into())
}
fn date(year: u16, month: u8, day: u8) -> MysqlValue {
    MysqlValue::Date(MysqlDate { year, month, day })
}
fn datetime(year: u16, month: u8, day: u8, hour: u8, micros: u32) -> MysqlValue {
    let date = MysqlDate { year, month, day };
    MysqlValue::DateTime(MysqlDateTime { date, hour, micros, ..Default::default() })
}
fn time(negative: bool, hours: u32, micros: u32) -> MysqlValue {
    MysqlValue::Time(MysqlTime { negative, hours, micros, ..Default::default() })
}

const MICROS: DataType = DataType::Timestamp(TimeUnit::Microsecond, None);
const TIME: DataType = DataType::Time64(TimeUnit::Microsecond);

#[test]
fn values_convert() {
    use DataType as D;
    use MysqlValue::*;
    for (data_type, value, expected) in [
        (D::Boolean, Int(1), "true"),
        (D::Boolean, text("0"), "false"),
        (D::Int8, Int(-128), "-128"),
        (D::Int64, text("-9223372036854775808"), "-9223372036854775808"),
        (D::UInt32, text("0042"), "42"), // ZEROFILL
        (D::UInt64, UInt(u64::MAX), "18446744073709551615"),
        (D::Float32, Float(0.1), "0.1"),
        (D::Float64, Double(1.5), "1.5"),
        (D::Float64, text("-1.5e3"), "-1500.0"),
        (D::Float64, UInt(3), "3.0"),
        (D::Float16, Float(1.5), "1.5"),
        (D::Decimal128(10, 2), text("-1.25"), "-1.25"),
        (D::Decimal128(10, 2), Int(5), "5.00"),
        // 28.999999999999996: arithmetic noise rounds away.
        (D::Decimal128(10, 2), Double(0.29 * 100.0), "29.00"),
        (D::Decimal256(65, 0), text(&"9".repeat(65)), &"9".repeat(65)),
        (D::Utf8, text("héllo"), "héllo"),
        (D::LargeUtf8, Int(-7), "-7"),
        (D::Utf8, Float(0.1), "0.1"),
        (D::Utf8, date(0, 0, 0), "0000-00-00"),
        (D::Utf8View, datetime(2024, 1, 2, 3, 4), "2024-01-02 03:00:00.000004"),
        (D::Utf8, time(true, 838, 0), "-838:00:00"),
        (D::Binary, MysqlValue::Bytes(vec![0xde, 0xad]), "dead"),
        (D::FixedSizeBinary(2), text("AB"), "4142"),
        (D::Date32, date(2024, 2, 29), "2024-02-29"),
        (D::Date32, datetime(2024, 2, 29, 0, 0), "2024-02-29"),
        (D::Date64, text("1970-01-02"), "1970-01-02T00:00:00"),
        (MICROS, date(9999, 12, 31), "9999-12-31T00:00:00"),
        (MICROS, datetime(1969, 12, 31, 23, 500_000), "1969-12-31T23:00:00.500"),
        (MICROS, text("2024-01-02 03:04:05.000006"), "2024-01-02T03:04:05.000006"),
        (TIME, time(false, 23, 5), "23:00:00.000005"),
        (D::Time32(TimeUnit::Second), text("01:02:03.9"), "01:02:03"),
    ] {
        let label = format!("{value:?} as {data_type}");
        assert_eq!(encode(data_type, value).as_deref(), Ok(expected), "{label}");
    }
}

/// Arrow versions display durations differently, so by value.
#[test]
fn times_as_durations() {
    let schema =
        Schema::new(vec![Field::new("c", DataType::Duration(TimeUnit::Microsecond), true)]);
    let rows = [text("-01:00:00"), time(false, 100, 1)].map(|v| MysqlRow::new([("c", v)]));
    let batch = Encoder::new(MysqlCodec::default(), &schema).unwrap().encode(rows).next();
    let batch = batch.unwrap().unwrap();
    let micros = batch.column(0).as_primitive::<DurationMicrosecondType>();
    assert_eq!(micros.values(), &[-3_600_000_000, 360_000_000_001]);
}

#[test]
fn unfit_values_are_row_errors() {
    use DataType as D;
    use MysqlValue::*;
    let item = Arc::new(Field::new("item", D::Int64, true));
    for (data_type, value, expected) in [
        (D::Boolean, Int(2), "invalid boolean value: 2"),
        (D::Int8, Int(128), "invalid Int8 value: 128"),
        (D::Int64, UInt(u64::MAX), "invalid Int64 value: 18446744073709551615"),
        (D::UInt64, Int(-1), "invalid UInt64 value: -1"),
        (D::Int64, text("1.0"), "invalid Int64 value: \"1.0\""),
        (D::Int64, Double(1.0), "expected a Int64 value, found a float"),
        (D::Int64, MysqlValue::Bytes(vec![0xff]), "invalid Int64 value: 1 bytes"),
        // 2^53 + 1 has no double.
        (D::Float64, Int(9_007_199_254_740_993), "invalid Float64 value: 9007199254740993"),
        (D::Float64, UInt(u64::MAX), "invalid Float64 value: 18446744073709551615"),
        (D::Float64, text("inf"), "invalid Float64 value: \"inf\""),
        (D::Float64, text("1e999"), "invalid Float64 value: \"1e999\""),
        (D::Float32, Double(1e300), "invalid Float32 value: 1e300"),
        (D::Decimal128(3, 2), text("10"), "invalid decimal value: \"10\""),
        (D::Binary, Int(1), "expected a binary value, found an integer"),
        (D::FixedSizeBinary(2), text("A"), "invalid FixedSizeBinary value: \"A\""),
        (D::Date32, datetime(2024, 1, 1, 10, 0), "invalid date value: 2024-01-01 10:00:00"),
        (D::Date32, date(0, 0, 0), "invalid date value: 0000-00-00"),
        (MICROS, text("0000-00-00 00:00:00"), "invalid timestamp value: \"0000-00-00 00:00:00\""),
        (MICROS, date(2024, 2, 0), "invalid timestamp value: 2024-02-00"),
        (MICROS, datetime(2024, 1, 1, 0, u32::MAX), "invalid timestamp value: 2024-01-01 00:00:00.4294967295"),
        (MICROS, Int(1), "expected a timestamp value, found an integer"),
        (TIME, time(true, 1, 0), "invalid time of day value: -01:00:00"),
        (TIME, text("24:00:00"), "invalid time of day value: \"24:00:00\""),
        // Not silently null.
        (D::List(item), text("[1]"), "MySQL values can't be encoded as List"),
        (D::Null, Int(1), "MySQL values can't be encoded as Null"),
    ] {
        let label = format!("{value:?} as {data_type}");
        assert_eq!(encode(data_type, value), Err(expected.into()), "{label}");
    }
    let not_utf8 = encode(D::Utf8, MysqlValue::Bytes(vec![0xff])).unwrap_err();
    assert!(not_utf8.contains("not valid UTF-8"), "{not_utf8}");
}

#[test]
fn null_is_null_in_every_type() {
    use DataType as D;
    let item = Arc::new(Field::new("item", D::Int64, true));
    for data_type in [D::Null, D::Int64, D::Utf8, D::Decimal128(5, 1), MICROS, D::List(item)] {
        assert_eq!(encode(data_type, MysqlValue::Null).as_deref(), Ok(""));
    }
}

#[test]
fn zero_dates_as_null() {
    let codec = MysqlCodec::default().with_zero_dates_as_null(true);
    let zero = "0000-00-00 00:00:00";
    for data_type in [DataType::Date32, DataType::Date64, MICROS] {
        for value in [date(0, 0, 0), datetime(0, 0, 0, 0, 0), text(zero)] {
            assert_eq!(encode_with(codec, data_type.clone(), value).as_deref(), Ok(""));
        }
        // Only the zero date stands for a missing one.
        assert!(encode_with(codec, data_type, date(2024, 0, 0)).is_err());
    }
    assert_eq!(encode_with(codec, DataType::Utf8, text(zero)).as_deref(), Ok(zero));
}

#[test]
fn repeated_column_names_go_by_position() {
    let id = Field::new("id", DataType::Int64, false);
    let schema = Schema::new(vec![id.clone(), id]);
    let row = MysqlRow::new([("id", MysqlValue::Int(1)), ("id", MysqlValue::Int(2))]);
    let batch = Encoder::new(MysqlCodec::default(), &schema).unwrap().encode([row]).next();
    let batch = batch.unwrap().unwrap();
    assert_eq!(batch.column(1).as_primitive::<Int64Type>().values(), &[2]);
}

/// Tests against a server: `just test-mysql`.
#[cfg(any(feature = "mysql-async", feature = "mysql-sqlx", feature = "mysql-sync"))]
mod live {
    use super::*;
    use crate::arrow::array::{Array, RecordBatch};

    fn url() -> String {
        std::env::var("MYSQL_URL").unwrap_or("mysql://test:test@127.0.0.1:3306/test".into())
    }

    /// Per session, so the tests can run at the same time.
    const SETUP: [&str; 4] = [
        // Allow zero dates.
        "SET sql_mode = '', time_zone = '+00:00'",
        "CREATE TEMPORARY TABLE t (
            id INT PRIMARY KEY, flag BOOLEAN,
            i8 TINYINT, u8 TINYINT UNSIGNED, i16 SMALLINT, u16 SMALLINT UNSIGNED,
            i24 MEDIUMINT, u24 MEDIUMINT UNSIGNED, i32 INT, u32 INT UNSIGNED,
            i64 BIGINT, u64 BIGINT UNSIGNED, f32 FLOAT, f64 DOUBLE,
            num DECIMAL(10, 2), unum DECIMAL(5, 5) UNSIGNED, big DECIMAL(65, 30),
            bits BIT(10), y YEAR, d DATE, at DATETIME(6), ts TIMESTAMP, tm TIME(3),
            c CHAR(5), vc VARCHAR(20), txt TEXT, cased VARCHAR(20) COLLATE utf8mb4_bin,
            bin BINARY(2), vb VARBINARY(9), bl BLOB,
            e ENUM('a', 'b'), st SET('x', 'y'), j JSON
        )",
        "INSERT INTO t VALUES (
            1, TRUE, -128, 255, -32768, 65535, -8388608, 16777215, -2147483648, 4294967295,
            -9223372036854775808, 18446744073709551615, 0.1, -2.5e100,
            -1.25, 0.12345, 12345678901234567890123456789012345.000000000000000000000000000001,
            b'1000000011', 2024, '2024-02-29', '2024-01-02 03:04:05.000006',
            '2024-01-02 03:04:05', '23:59:59.125', 'abc', 'héllo', 'text', 'Cased',
            x'00ff', x'dead', x'beef', 'b', 'x,y', '{\"k\": 1}'
        )",
        // Midnight, zero and 1: the binary protocol leaves trailing zeros out.
        "INSERT INTO t (id, flag, i64, f64, bits, d, at, ts, tm, vc, bl) VALUES (
            2, FALSE, 0, 0, 0, '0001-01-01', '2024-01-02', '2024-01-02 03:04:05', 0, '', ''
        ), (3, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL)",
    ];

    /// `sqlx` doesn't report the size of a DECIMAL, and takes text with a binary
    /// collation for binary data.
    fn check_table(batch: &RecordBatch, sqlx: bool) {
        use DataType as D;
        let sized = |tp| if sqlx { D::Utf8 } else { tp };
        let cased = if sqlx { (D::Binary, "4361736564") } else { (D::Utf8, "Cased") };
        let expected = [
            ("id", D::Int32, "1", "2"),
            ("flag", D::Boolean, "true", "false"),
            ("i8", D::Int8, "-128", ""),
            ("u8", D::UInt8, "255", ""),
            ("i16", D::Int16, "-32768", ""),
            ("u16", D::UInt16, "65535", ""),
            ("i24", D::Int32, "-8388608", ""),
            ("u24", D::UInt32, "16777215", ""),
            ("i32", D::Int32, "-2147483648", ""),
            ("u32", D::UInt32, "4294967295", ""),
            ("i64", D::Int64, "-9223372036854775808", "0"),
            ("u64", D::UInt64, "18446744073709551615", ""),
            ("f32", D::Float32, "0.1", ""),
            ("f64", D::Float64, "-2.5e100", "0.0"),
            ("num", sized(D::Decimal128(10, 2)), "-1.25", ""),
            ("unum", sized(D::Decimal128(5, 5)), "0.12345", ""),
            (
                "big",
                sized(D::Decimal256(65, 30)),
                "12345678901234567890123456789012345.000000000000000000000000000001",
                "",
            ),
            ("bits", D::UInt64, "515", "0"),
            ("y", D::UInt16, "2024", ""),
            ("d", D::Date32, "2024-02-29", "0001-01-01"),
            ("at", MICROS, "2024-01-02T03:04:05.000006", "2024-01-02T00:00:00"),
            ("ts", MICROS, "2024-01-02T03:04:05", "2024-01-02T03:04:05"),
            ("tm", TIME, "23:59:59.125", "00:00:00"),
            ("c", D::Utf8, "abc", ""),
            ("vc", D::Utf8, "héllo", ""),
            ("txt", D::Utf8, "text", ""),
            ("cased", cased.0, cased.1, ""),
            ("bin", D::Binary, "00ff", ""),
            ("vb", D::Binary, "dead", ""),
            ("bl", D::Binary, "beef", ""),
            ("e", D::Utf8, "b", ""),
            ("st", D::Utf8, "x,y", ""),
            ("j", D::Utf8, "{\"k\": 1}", ""),
        ];
        assert_eq!(batch.num_columns(), expected.len());
        assert_eq!(batch.num_rows(), 3);
        for (i, (name, data_type, first, second)) in expected.into_iter().enumerate() {
            let column = batch.column(i);
            assert_eq!(batch.schema().field(i).name(), name);
            assert_eq!(*column.data_type(), data_type, "{name}");
            assert_eq!(array_value_to_string(column, 0).unwrap(), first, "{name}");
            assert_eq!(array_value_to_string(column, 1).unwrap(), second, "{name}");
            assert_eq!(column.is_null(2), name != "id", "{name}");
        }
        // Empty strings aren't nulls.
        assert!(batch.column_by_name("vc").unwrap().is_valid(1));
        assert!(batch.column_by_name("bl").unwrap().is_valid(1));
    }

    fn schema(columns: &[(&str, DataType)]) -> Schema {
        let field = |(name, tp): &(&str, DataType)| Field::new(*name, tp.clone(), true);
        Schema::new(columns.iter().map(field).collect::<Vec<_>>())
    }

    /// One row: a zero date, a negative interval, and a repeated column name.
    const ODDITIES: &str = "SELECT CAST('0000-00-00' AS DATE) AS zero, zd,
        CAST('-100:00:01' AS TIME) AS span, 1 AS x, 2 AS x, 3 AS last FROM odd";
    const ODDITIES_SETUP: [&str; 3] = [
        SETUP[0],
        "CREATE TEMPORARY TABLE odd (zd DATETIME)",
        "INSERT INTO odd VALUES ('0000-00-00')",
    ];

    fn oddities_encoder() -> Encoder<MysqlCodec> {
        let schema = schema(&[
            ("renamed", DataType::Int64),
            ("zd", MICROS),
            ("span", DataType::Duration(TimeUnit::Second)),
            ("x", DataType::Int64),
            ("x", DataType::Int64),
        ]);
        let codec = MysqlCodec::default().with_zero_dates_as_null(true);
        Encoder::new(codec, &schema).unwrap().rename("renamed", "last").unwrap()
    }

    fn check_oddities(batch: &RecordBatch) {
        let int = |i| batch.column(i).as_primitive::<Int64Type>().value(0);
        assert_eq!([int(0), int(3), int(4)], [3, 1, 2]);
        assert!(batch.column(1).is_null(0));
        assert_eq!(batch.column(2).as_primitive::<DurationSecondType>().value(0), -360_001);
    }

    #[cfg(feature = "mysql-sync")]
    mod sync {
        use ::mysql::prelude::Queryable;
        use ::mysql::{Conn, Opts};

        use super::*;
        use crate::arrow::record_batch::RecordBatchReader;
        use crate::encode::OnRowError;

        fn db(setup: &[&str]) -> Conn {
            let mut db = Conn::new(Opts::from_url(&url()).unwrap()).unwrap();
            for sql in setup {
                db.query_drop(sql).unwrap();
            }
            db
        }

        #[test]
        #[ignore]
        fn every_type_in_both_protocols() {
            let mut db = db(&SETUP);
            let stmt = db.prep("SELECT * FROM t ORDER BY id").unwrap();
            let encoder = || Encoder::from_stmt(&stmt).unwrap();

            let binary: Vec<_> =
                encoder().encode_mysql(db.exec_iter(&stmt, ()).unwrap()).collect();
            assert_eq!(binary.len(), 1);
            check_table(binary[0].as_ref().unwrap(), false);

            let text = db.query_iter("SELECT * FROM t ORDER BY id").unwrap();
            let mut reader = encoder().encode_mysql(text).into_reader();
            assert_eq!(reader.schema().fields().len(), 33);
            check_table(&reader.next().unwrap().unwrap(), false);
            assert!(reader.next().is_none());
        }

        #[test]
        #[ignore]
        fn oddities() {
            let mut db = db(&ODDITIES_SETUP);
            let rows = db.exec_iter(ODDITIES, ()).unwrap();
            check_oddities(&oddities_encoder().encode_mysql(rows).next().unwrap().unwrap());
            let rows = db.query_iter(ODDITIES).unwrap();
            check_oddities(&oddities_encoder().encode_mysql(rows).next().unwrap().unwrap());
        }

        #[test]
        #[ignore]
        fn batches_and_errors() {
            let mut db = db(&[
                "CREATE TEMPORARY TABLE n (x TINYINT(1))",
                "INSERT INTO n VALUES (1), (7), (0), (1)",
            ]);
            let stmt = db.prep("SELECT x FROM n").unwrap();

            let encoder = Encoder::from_stmt(&stmt).unwrap().with_batch_size(2);
            let results: Vec<_> =
                encoder.encode_mysql(db.exec_iter(&stmt, ()).unwrap()).collect();
            assert_eq!(results.len(), 3);
            assert!(matches!(&results[0], Err(BatchError::Row { row: 1, .. })), "{results:?}");
            assert_eq!(results[1].as_ref().unwrap().num_rows(), 2);
            assert_eq!(results[2].as_ref().unwrap().num_rows(), 1);

            let encoder = Encoder::from_stmt(&stmt).unwrap().with_on_row_error(OnRowError::Skip);
            let mut batches = encoder.encode_mysql(db.exec_iter(&stmt, ()).unwrap());
            assert_eq!(batches.next().unwrap().unwrap().num_rows(), 3);
            assert!(batches.next().is_none());
            assert_eq!(batches.skipped(), 1);
            drop(batches);

            // The second row overflows, after the first has been sent.
            let failing = "SELECT 9223372036854775806 + x AS n FROM n";
            let encoder = Encoder::new(
                MysqlCodec::default(),
                &schema(&[("n", DataType::Int64)]),
            );
            let results: Vec<_> =
                encoder.unwrap().encode_mysql(db.query_iter(failing).unwrap()).collect();
            assert!(
                matches!(&results[..], [Err(BatchError::Source(MysqlEncodeError::Mysql(_)))]),
                "{results:?}"
            );
        }

        #[test]
        #[ignore]
        fn unmapped_types_are_errors() {
            let mut db = db(&[]);
            let stmt = db.prep("SELECT POINT(1, 2) AS p").unwrap();
            let Err(error) = Encoder::from_stmt(&stmt) else { panic!("no mapping for POINT") };
            assert!(error.to_string().contains("'p' (Geometry)"), "{error}");

            struct Raw;
            impl MysqlTypeMapping for Raw {
                fn resolve(&self, column: &str, tp: MysqlType) -> Option<DataType> {
                    match tp {
                        MysqlType::Geometry => Some(DataType::Binary),
                        _ => DefaultMysqlTypeMapping.resolve(column, tp),
                    }
                }
            }
            let encoder = Encoder::from_stmt_with(&Raw, &stmt).unwrap();
            let batch = encoder.encode_mysql(db.exec_iter(&stmt, ()).unwrap()).next();
            // A 4-byte SRID, then 21 bytes of WKB.
            assert_eq!(batch.unwrap().unwrap().column(0).as_binary::<i32>().value(0).len(), 25);
        }
    }

    #[cfg(feature = "mysql-async")]
    mod mysql_async {
        use ::mysql_async::prelude::Queryable;
        use ::mysql_async::{Conn, Row};
        use futures::TryStreamExt;

        use super::*;

        async fn db(setup: &[&str]) -> Conn {
            let mut db = Conn::from_url(url()).await.unwrap();
            for sql in setup {
                db.query_drop(*sql).await.unwrap();
            }
            db
        }

        #[tokio::test]
        #[ignore]
        async fn every_type_in_both_protocols() {
            let mut db = db(&SETUP).await;
            let stmt = db.prep("SELECT * FROM t ORDER BY id").await.unwrap();
            let encoder = || Encoder::from_stmt(&stmt).unwrap();

            let rows = db.exec_stream::<Row, _, _>(&stmt, ()).await.unwrap();
            let binary: Vec<_> = encoder().encode_mysql_async(rows).try_collect().await.unwrap();
            assert_eq!(binary.len(), 1);
            check_table(&binary[0], false);

            let rows = db.query_stream::<Row, _>("SELECT * FROM t ORDER BY id").await.unwrap();
            let text: Vec<_> = encoder().encode_mysql_async(rows).try_collect().await.unwrap();
            check_table(&text[0], false);
        }

        #[tokio::test]
        #[ignore]
        async fn oddities() {
            let mut db = db(&ODDITIES_SETUP).await;
            let rows = db.exec_stream::<Row, _, _>(ODDITIES, ()).await.unwrap();
            let batch = oddities_encoder().encode_mysql_async(rows).try_next().await;
            check_oddities(&batch.unwrap().unwrap());
        }
    }

    #[cfg(feature = "mysql-sqlx")]
    mod sqlx {
        use ::sqlx::{Connection, Executor, MySqlConnection, Statement, raw_sql};
        use futures::TryStreamExt;

        use super::*;

        async fn db(setup: &[&str]) -> MySqlConnection {
            let mut db = MySqlConnection::connect(&url()).await.unwrap();
            for sql in setup {
                db.execute(raw_sql(sql)).await.unwrap();
            }
            db
        }

        #[tokio::test]
        #[ignore]
        async fn every_type_in_both_protocols() {
            let mut db = db(&SETUP).await;
            let stmt = db.prepare("SELECT * FROM t ORDER BY id").await.unwrap();
            let encoder = || Encoder::from_stmt(&stmt).unwrap();

            let rows = stmt.query().fetch(&mut db);
            let binary: Vec<_> = encoder().encode_rows(rows).try_collect().await.unwrap();
            assert_eq!(binary.len(), 1);
            check_table(&binary[0], true);

            let rows = raw_sql("SELECT * FROM t ORDER BY id").fetch(&mut db);
            let text: Vec<_> = encoder().encode_rows(rows).try_collect().await.unwrap();
            check_table(&text[0], true);
        }

        #[tokio::test]
        #[ignore]
        async fn oddities() {
            let mut db = db(&ODDITIES_SETUP).await;
            let rows = ::sqlx::query(ODDITIES).fetch(&mut db);
            let batch = oddities_encoder().encode_rows(rows).try_next().await;
            check_oddities(&batch.unwrap().unwrap());
            let rows = raw_sql(ODDITIES).fetch(&mut db);
            let batch = oddities_encoder().encode_rows(rows).try_next().await;
            check_oddities(&batch.unwrap().unwrap());
        }

        /// sqlx itself reads a zero date as NULL; here the codec decides.
        #[tokio::test]
        #[ignore]
        async fn zero_dates_are_errors_by_default() {
            let mut db = db(&ODDITIES_SETUP).await;
            let encoder =
                Encoder::new(MysqlCodec::default(), &schema(&[("zd", MICROS)])).unwrap();
            let rows = ::sqlx::query("SELECT zd FROM odd").fetch(&mut db);
            let error = encoder.encode_rows(rows).try_next().await.unwrap_err();
            assert!(error.is_row(), "{error}");
        }
    }
}
