//! sqlx glue: derive an arrow schema from a prepared statement (via the core
//! [`PgTypeMapping`]) and decode sqlx rows in place with [`PgCodec`]'s
//! coercions, through [`Encoder::encode_rows`].

use futures::{Stream, StreamExt};
use postgres_types::{Kind, Type};
use sqlx::postgres::{PgRow as SqlxRow, PgStatement, PgValueFormat};
use sqlx::{Column as _, Row, Statement, TypeInfo, ValueRef};

use crate::arrow::datatypes::{Field, Schema};
use crate::arrow::error::ArrowError;
use crate::codec::postgres::core::{
    DefaultPgTypeMapping, PgCodec, PgColumn, PgErr, PgField, PgRow, PgTypeMapping,
};
use crate::codec::delegate_coercions;
use crate::encode::{BatchStream, Codec, Coerced, Ctx, Encoder, Prepared, PreparedWith};
use crate::types::{self, macros};

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PostgresEncodeError {
    #[error(transparent)]
    PgErr(#[from] PgErr),
    #[error("SQLx error: {0}")]
    Sqlx(#[from] sqlx::Error),
    #[error(
        "column '{column}' ({pg_type}) arrived in text format; only binary-format \
         values can be decoded (prepared statements fetch in binary format)"
    )]
    TextFormat { column: String, pg_type: Type },
    #[error("Failed to read value bytes: {0}")]
    Value(String),
    #[error(transparent)]
    Arrow(#[from] ArrowError),
}

/// The PG type of a statement column, synthesizing a by-name type for OIDs
/// outside the built-in set (custom enums, domains, extension types) so a
/// custom [`PgTypeMapping`] can resolve them.
fn column_type(col: &sqlx::postgres::PgColumn) -> Result<Type, PostgresEncodeError> {
    let oid = col
        .type_info()
        .oid()
        .ok_or_else(|| PgErr::Unsupported(format!("Unknown OID for column {}", col.name())))?
        .0;
    Ok(Type::from_oid(oid).unwrap_or_else(|| {
        Type::new(col.type_info().name().to_string(), oid, Kind::Simple, String::new())
    }))
}

/// Derive the arrow schema for a prepared statement under `mapping`.
/// Unmapped types error here (never a placeholder column).
pub fn schema_from_stmt_with<M: PgTypeMapping>(
    mapping: &M,
    stmt: &PgStatement<'_>,
) -> Result<Schema, PostgresEncodeError> {
    let fields = stmt
        .columns()
        .iter()
        .map(|col| {
            let tp = column_type(col)?;
            let dt = mapping.resolve(&tp).ok_or_else(|| {
                PgErr::Unsupported(format!("no arrow mapping for postgres type {}", tp.name()))
            })?;
            Ok(Field::new(col.name(), dt, true))
        })
        .collect::<Result<Vec<_>, PostgresEncodeError>>()?;
    Ok(Schema::new(fields))
}

impl Prepared for PgStatement<'_> {
    type Codec = PgCodec;
    type Error = PostgresEncodeError;

    fn schema(&self) -> Result<Schema, PostgresEncodeError> {
        self.schema_with(&DefaultPgTypeMapping)
    }
}

impl<M: PgTypeMapping> PreparedWith<M> for PgStatement<'_> {
    fn schema_with(&self, mapping: &M) -> Result<Schema, PostgresEncodeError> {
        schema_from_stmt_with(mapping, self)
    }
}

/// Errors if a row arrived in text format, which the binary wire readers would
/// silently misdecode. The format is a property of the whole row, so binary rows
/// (every prepared statement) pass after looking at one column.
fn ensure_binary(row: &SqlxRow) -> Result<(), PostgresEncodeError> {
    if row.is_empty() || row.try_get_raw(0)?.format() == PgValueFormat::Binary {
        return Ok(());
    }
    for (index, column) in row.columns().iter().enumerate() {
        // NULL reads the same in both formats.
        if !row.try_get_raw(index)?.is_null() {
            return Err(PostgresEncodeError::TextFormat {
                column: column.name().to_string(),
                pg_type: column_type(column)?,
            });
        }
    }
    Ok(())
}

/// Borrow the column at `index`: its type OID and wire bytes (SQL `NULL` →
/// `None`).
fn field_at(row: &SqlxRow, index: usize) -> Option<PgField<'_>> {
    let column = row.columns().get(index)?;
    Some(PgField {
        oid: column.type_info().oid().map_or(0, |oid| oid.0),
        // The only failure of `as_bytes` is a NULL value.
        bytes: row.try_get_raw(index).ok()?.as_bytes().ok(),
    })
}

/// Convert a sqlx row into the owned [`PgRow`]: name, type OID, and the
/// binary-format wire bytes (SQL `NULL` → `None`). Errors if a value arrived in
/// text format. [`Encoder::encode_rows`] doesn't need this: it reads sqlx rows
/// in place.
pub fn pg_row_from_sqlx(row: &SqlxRow) -> Result<PgRow, PostgresEncodeError> {
    ensure_binary(row)?;
    let columns = row.columns().iter().enumerate().filter_map(|(index, column)| {
        let field = field_at(row, index)?;
        Some(PgColumn {
            name: column.name().to_string(),
            oid: field.oid,
            value: field.bytes.map(<[u8]>::to_vec),
        })
    });
    Ok(PgRow::new(columns))
}

/// [`PgCodec`] reading a sqlx row in place, without copying it to a [`PgRow`].
/// Rows must have passed [`ensure_binary`].
struct SqlxCodec {
    inner: PgCodec,
}

impl Codec for SqlxCodec {
    type Row = SqlxRow;
    type Error = PgErr;
    type Source<'r> = PgField<'r>;

    fn locate<'r>(&self, field: &Field, row: &'r SqlxRow) -> Option<PgField<'r>> {
        let index = row.columns().iter().position(|c| c.name() == field.name())?;
        field_at(row, index)
    }

    /// Same rule as [`PgCodec`]: by position if the name matches, else by name.
    fn locate_at<'r>(&self, index: usize, field: &Field, row: &'r SqlxRow) -> Option<PgField<'r>> {
        match row.columns().get(index) {
            Some(column) if column.name() == field.name() => field_at(row, index),
            _ => self.locate(field, row),
        }
    }

    macros::with_variants! { delegate_coercions!([PgField]) }
}

impl Encoder<PgCodec> {
    /// Encode the rows of a running query, as returned by sqlx's `fetch`. Values
    /// are decoded straight from sqlx's buffers.
    pub fn encode_rows<S>(
        self,
        rows: S,
    ) -> BatchStream<
        impl Codec<Row = SqlxRow, Error = PgErr>,
        impl Stream<Item = Result<SqlxRow, PostgresEncodeError>>,
    >
    where
        S: Stream<Item = Result<SqlxRow, sqlx::Error>>,
    {
        // Checked here, not in the codec: a text-format row must end the stream,
        // not be skippable as a bad row.
        let rows = rows.map(|row| {
            let row = row?;
            ensure_binary(&row)?;
            Ok(row)
        });
        self.map_codec(|inner| SqlxCodec { inner }).encode_stream(rows)
    }
}

#[cfg(test)]
#[cfg(feature = "async")]
mod tests {
    use super::*;
    use crate::arrow::array::*;
    use crate::arrow::datatypes::DataType;
    use crate::codec::postgres::core::PgErr;
    use crate::encode::BatchError;
    use futures::StreamExt;
    use sqlx::{Executor, PgPool};

    async fn setup_db() -> Option<PgPool> {
        let db_url = std::env::var("DATABASE_URL").ok()?;
        Some(
            PgPool::connect(&db_url)
                .await
                .expect("Failed to connect to database"),
        )
    }

    /// Prepares `sql`, builds the default-mapping encoder, and drains the
    /// stream: the shared setup for every happy-path type test.
    async fn fetch_batches(
        pool: &PgPool,
        sql: &str,
    ) -> Vec<Result<RecordBatch, BatchError<PostgresEncodeError>>> {
        let stmt = pool.prepare(sql).await.unwrap();
        Encoder::from_stmt(&stmt)
            .unwrap()
            .with_batch_size(10)
            .encode_rows(stmt.query().fetch(pool))
            .collect::<Vec<_>>()
            .await
    }

    #[test]
    #[ignore]
    fn test_warn_missing_database_url() {
        if std::env::var("DATABASE_URL").is_err() {
            eprintln!("DATABASE_URL is not set, skipping tests");
        }
    }

    #[tokio::test]
    #[ignore]
    async fn test_basic_bool_encoding() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(&pool, "SELECT col_bool FROM example").await;

        let batch = &batches[0].as_ref().unwrap();
        assert_eq!(batch.num_columns(), 1);

        let bool_array = batch.column(0).as_boolean();
        assert!(bool_array.value(0));
    }

    #[tokio::test]
    #[ignore]
    #[allow(clippy::approx_constant)] // 3.14159 is the fixture value in init.sql
    async fn test_numeric_types() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(
            &pool,
            "SELECT col_int2, col_int4, col_int8, col_float4, col_float8, col_oid FROM example",
        )
        .await;

        let batch = &batches[0].as_ref().unwrap();
        assert_eq!(batch.num_columns(), 6);

        let int16_array = batch
            .column(0)
            .as_primitive::<crate::arrow::datatypes::Int16Type>();
        assert_eq!(int16_array.value(0), 123);

        let int32_array = batch
            .column(1)
            .as_primitive::<crate::arrow::datatypes::Int32Type>();
        assert_eq!(int32_array.value(0), 123456);

        let int64_array = batch
            .column(2)
            .as_primitive::<crate::arrow::datatypes::Int64Type>();
        assert_eq!(int64_array.value(0), 1234567890123);

        let float32_array = batch
            .column(3)
            .as_primitive::<crate::arrow::datatypes::Float32Type>();
        assert!((float32_array.value(0) - 1.23).abs() < 0.01);

        let float64_array = batch
            .column(4)
            .as_primitive::<crate::arrow::datatypes::Float64Type>();
        assert!((float64_array.value(0) - 3.14159).abs() < 0.00001);

        let oid_array = batch
            .column(5)
            .as_primitive::<crate::arrow::datatypes::UInt32Type>();
        assert_eq!(oid_array.value(0), 12345);
    }

    #[tokio::test]
    #[ignore]
    async fn test_string_types() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(
            &pool,
            "SELECT col_text, col_name, col_varchar, col_char_alt FROM example",
        )
        .await;

        let batch = &batches[0].as_ref().unwrap();
        assert_eq!(batch.num_columns(), 4);

        let text_array = batch.column(0).as_string::<i32>();
        assert_eq!(text_array.value(0), "example text");

        let name_array = batch.column(1).as_string::<i32>();
        assert_eq!(name_array.value(0), "example_name");

        let varchar_array = batch.column(2).as_string::<i32>();
        assert_eq!(varchar_array.value(0), "sample varchar");

        let char_array = batch.column(3).as_string::<i32>();
        assert_eq!(char_array.value(0), "X");
    }

    #[tokio::test]
    #[ignore]
    async fn test_binary_types() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(&pool, "SELECT col_bytea FROM example").await;

        let batch = &batches[0].as_ref().unwrap();
        let binary_array = batch.column(0).as_binary::<i32>();
        let expected = vec![0xDE, 0xAD, 0xBE, 0xEF];
        assert_eq!(binary_array.value(0), expected);
    }

    #[tokio::test]
    #[ignore]
    async fn test_json_types() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(&pool, "SELECT col_json, col_jsonb FROM example").await;

        let batch = &batches[0].as_ref().unwrap();
        assert_eq!(batch.num_columns(), 2);

        let json_array = batch.column(0).as_string::<i32>();
        assert!(json_array.value(0).contains("key"));

        let jsonb_array = batch.column(1).as_string::<i32>();
        assert!(jsonb_array.value(0).contains("jsonb_key"));
    }

    #[tokio::test]
    #[ignore]
    async fn test_uuid_type() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(&pool, "SELECT col_uuid FROM example").await;

        let batch = &batches[0].as_ref().unwrap();
        let uuid_array = batch.column(0).as_string::<i32>();
        assert!(uuid_array.value(0).contains("a0eebc99"));
    }

    #[tokio::test]
    #[ignore]
    async fn test_numeric_type() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(&pool, "SELECT col_numeric FROM example").await;

        let batch = &batches[0].as_ref().unwrap();
        let numeric_array = batch.column(0).as_string::<i32>();
        assert!(numeric_array.value(0).contains("9876"));
    }

    #[tokio::test]
    #[ignore]
    async fn test_money_type() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(&pool, "SELECT col_money FROM example").await;

        let batch = &batches[0].as_ref().unwrap();
        let money_array = batch.column(0).as_string::<i32>();
        assert!(money_array.value(0).contains("123.45"));
    }

    #[tokio::test]
    #[ignore]
    async fn test_date_time_types() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(
            &pool,
            "SELECT col_date, col_time, col_timestamp, col_timestamptz FROM example",
        )
        .await;

        let batch = &batches[0].as_ref().unwrap();
        assert_eq!(batch.num_columns(), 4);

        let date_array = batch
            .column(0)
            .as_primitive::<crate::arrow::datatypes::Date32Type>();
        assert!(date_array.value(0) > 0); // Should be a valid date

        let time_array = batch
            .column(1)
            .as_primitive::<crate::arrow::datatypes::Time64MicrosecondType>();
        assert!(time_array.value(0) > 0); // Should be a valid time

        let timestamp_array = batch
            .column(2)
            .as_primitive::<crate::arrow::datatypes::TimestampMicrosecondType>();
        assert!(timestamp_array.value(0) > 0); // Should be a valid timestamp

        let timestamptz_array = batch
            .column(3)
            .as_primitive::<crate::arrow::datatypes::TimestampMicrosecondType>();
        assert!(timestamptz_array.value(0) > 0); // Should be a valid timestamp with timezone
    }

    #[tokio::test]
    #[ignore]
    async fn test_interval_type() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(&pool, "SELECT col_interval FROM example").await;

        let batch = &batches[0].as_ref().unwrap();
        let interval_array = batch
            .column(0)
            .as_primitive::<crate::arrow::datatypes::IntervalMonthDayNanoType>();
        assert!(interval_array.value(0).days > 0); // Should have some days
    }

    #[tokio::test]
    #[ignore]
    async fn test_network_types() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(
            &pool,
            "SELECT col_cidr, col_inet, col_macaddr, col_macaddr8 FROM example",
        )
        .await;

        let batch = &batches[0].as_ref().unwrap();
        assert_eq!(batch.num_columns(), 4);

        let cidr_array = batch.column(0).as_string::<i32>();
        assert!(cidr_array.value(0).contains("192.168.1.0"));

        let inet_array = batch.column(1).as_string::<i32>();
        assert!(inet_array.value(0).contains("192.168.100.128"));

        let macaddr_array = batch.column(2).as_string::<i32>();
        assert!(macaddr_array.value(0).contains("08:00:2b"));

        let macaddr8_array = batch.column(3).as_string::<i32>();
        assert!(macaddr8_array.value(0).contains("01:23:45"));
    }

    #[tokio::test]
    #[ignore]
    async fn test_geometry_types() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(&pool, "SELECT col_point, col_lseg, col_path, col_box, col_polygon, col_line, col_circle FROM example").await;

        let batch = &batches[0].as_ref().unwrap();
        assert_eq!(batch.num_columns(), 7);

        // All geometry types should be encoded as strings
        for i in 0..7 {
            let geom_array = batch.column(i).as_string::<i32>();
            assert!(!geom_array.value(0).is_empty());
        }
    }

    #[tokio::test]
    #[ignore]
    async fn test_range_types() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(&pool, "SELECT col_int4range, col_numrange, col_tsrange, col_tstzrange, col_daterange, col_int8range FROM example").await;

        let batch = &batches[0].as_ref().unwrap();
        assert_eq!(batch.num_columns(), 6);

        // All range types should be encoded as strings
        for i in 0..6 {
            let range_array = batch.column(i).as_string::<i32>();
            assert!(!range_array.value(0).is_empty());
        }
    }

    #[tokio::test]
    #[ignore]
    async fn test_bit_types() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(&pool, "SELECT col_bit, col_varbit FROM example").await;

        let batch = &batches[0].as_ref().unwrap();
        assert_eq!(batch.num_columns(), 2);

        let bit_array = batch.column(0).as_string::<i32>();
        assert_eq!(bit_array.value(0), "1");

        let varbit_array = batch.column(1).as_string::<i32>();
        assert_eq!(varbit_array.value(0), "10101");
    }

    #[tokio::test]
    #[ignore]
    async fn test_array_types() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(
            &pool,
            "SELECT col_bool_array, col_int4_array, col_text_array FROM example",
        )
        .await;

        let batch = &batches[0].as_ref().unwrap();
        assert_eq!(batch.num_columns(), 3);

        // Check array types are properly handled
        // col_bool_array should be List<Boolean>
        assert!(matches!(
            batch.column(0).data_type(),
            crate::arrow::datatypes::DataType::List(_)
        ));

        // col_int4_array should be List<Int32>
        assert!(matches!(
            batch.column(1).data_type(),
            crate::arrow::datatypes::DataType::List(_)
        ));

        // col_text_array should be List<Utf8>
        assert!(matches!(
            batch.column(2).data_type(),
            crate::arrow::datatypes::DataType::List(_)
        ));
    }

    #[tokio::test]
    #[ignore]
    async fn test_xml_type() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(&pool, "SELECT col_xml FROM example").await;

        let batch = &batches[0].as_ref().unwrap();
        let xml_array = batch.column(0).as_string::<i32>();
        assert!(xml_array.value(0).contains("<note>"));
    }

    #[tokio::test]
    #[ignore]
    async fn test_jsonpath_type() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(&pool, "SELECT col_jsonpath FROM example").await;

        let batch = &batches[0].as_ref().unwrap();
        let jsonpath_array = batch.column(0).as_string::<i32>();
        assert!(jsonpath_array.value(0).contains("$.\"store\""));
    }

    #[tokio::test]
    #[ignore]
    async fn test_custom_enum_via_custom_mapping() {
        let Some(pool) = setup_db().await else {
            return;
        };
        for ddl in [
            "DROP TABLE IF EXISTS custom_enum_test",
            "DROP TYPE IF EXISTS mood CASCADE",
            "CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy')",
            "CREATE TABLE custom_enum_test (m mood)",
            "INSERT INTO custom_enum_test VALUES ('happy'), ('sad')",
        ] {
            pool.execute(ddl).await.unwrap();
        }

        let stmt = pool
            .prepare("SELECT m FROM custom_enum_test")
            .await
            .unwrap();

        // The default mapping has no plan for a custom enum: constructing the
        // encoder errors instead of emitting placeholder values.
        let err = match Encoder::from_stmt(&stmt) {
            Ok(_) => panic!("expected an unsupported-type error"),
            Err(e) => e,
        };
        assert!(
            matches!(err, PostgresEncodeError::PgErr(PgErr::Unsupported(ref m)) if m.contains("mood")),
            "unexpected error: {err}"
        );

        // A custom mapping resolves it by name; the enum wire format is the
        // label text, which the codec's Utf8 catch-all decodes.
        struct MoodMapping;
        impl PgTypeMapping for MoodMapping {
            fn resolve(&self, tp: &Type) -> Option<DataType> {
                if tp.name() == "mood" {
                    return Some(DataType::Utf8);
                }
                DefaultPgTypeMapping.resolve(tp)
            }
        }

        let batches = Encoder::from_stmt_with(&MoodMapping, &stmt)
            .unwrap()
            .encode_rows(stmt.query().fetch(&pool))
            .collect::<Vec<_>>()
            .await;

        let batch = batches[0].as_ref().unwrap();
        let col = batch.column(0).as_string::<i32>();
        assert_eq!(col.value(0), "happy");
        assert_eq!(col.value(1), "sad");
    }

    #[tokio::test]
    #[ignore]
    async fn test_unmappable_type_errors_at_create() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let stmt = pool
            .prepare("SELECT to_tsvector('english', 'hello world') AS v")
            .await
            .unwrap();
        let err = match Encoder::from_stmt(&stmt) {
            Ok(_) => panic!("expected an unsupported-type error"),
            Err(e) => e,
        };
        assert!(
            matches!(err, PostgresEncodeError::PgErr(PgErr::Unsupported(ref m)) if m.contains("tsvector")),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    #[ignore]
    async fn test_all_types() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(&pool, "SELECT * FROM example").await;
        for batch in batches {
            let batch = batch.unwrap();
            for i in 0..batch.num_columns() {
                let col = batch.column(i);
                println!("{:?}", col.data_type());
            }
        }
    }

    #[tokio::test]
    #[ignore]
    async fn test_repeated_column_names() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let batches = fetch_batches(&pool, "SELECT a.id, b.id FROM (VALUES (1)) a(id), (VALUES (2)) b(id)").await;
        let batch = batches[0].as_ref().unwrap();
        let id = |i| batch.column(i).as_primitive::<crate::arrow::datatypes::Int32Type>().value(0);
        assert_eq!([id(0), id(1)], [1, 2]);
    }

    #[tokio::test]
    #[ignore]
    async fn test_bound_query_and_original_sqlx_error() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let stmt = pool.prepare("SELECT 10 / $1::int4 AS q").await.unwrap();

        let mut batches = Encoder::from_stmt(&stmt)
            .unwrap()
            .encode_rows(stmt.query().bind(5).fetch(&pool));
        let batch = batches.next().await.unwrap().unwrap();
        assert_eq!(batch.column(0).as_primitive::<crate::arrow::datatypes::Int32Type>().value(0), 2);

        let mut batches = Encoder::from_stmt(&stmt)
            .unwrap()
            .encode_rows(stmt.query().bind(0).fetch(&pool));
        let err = batches.next().await.unwrap().unwrap_err();
        assert!(
            matches!(&err, BatchError::Source(PostgresEncodeError::Sqlx(sqlx::Error::Database(e)))
                if e.code().as_deref() == Some("22012")),
            "unexpected error: {err}"
        );
    }

    /// Reading rows in place gives the same batches as going through [`PgRow`].
    #[tokio::test]
    #[ignore]
    async fn test_in_place_rows_match_owned_rows() {
        let Some(pool) = setup_db().await else {
            return;
        };
        for sql in [
            "SELECT * FROM example",
            "SELECT 1 AS id, NULL::text AS t, 'x' AS id FROM generate_series(1, 25)",
        ] {
            let in_place: Vec<_> =
                fetch_batches(&pool, sql).await.into_iter().map(Result::unwrap).collect();

            let stmt = pool.prepare(sql).await.unwrap();
            let rows = stmt.query().fetch_all(&pool).await.unwrap();
            let rows: Vec<_> = rows.iter().map(|row| pg_row_from_sqlx(row).unwrap()).collect();
            let owned: Vec<_> = Encoder::from_stmt(&stmt)
                .unwrap()
                .with_batch_size(10)
                .encode(&rows)
                .map(Result::unwrap)
                .collect();

            assert!(!owned.is_empty());
            assert_eq!(in_place, owned, "{sql}");
        }
    }

    #[tokio::test]
    #[ignore]
    async fn test_schema_in_another_order_reads_by_name() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let schema = Schema::new(vec![
            Field::new("b", DataType::Utf8, false),
            Field::new("missing", DataType::Utf8, true),
            Field::new("a", DataType::Int32, false),
        ]);
        let batch = Encoder::new(PgCodec, &schema)
            .unwrap()
            .encode_rows(sqlx::query("SELECT 7 AS a, 'x' AS b").fetch(&pool))
            .next()
            .await
            .unwrap()
            .unwrap();
        assert_eq!(batch.column(0).as_string::<i32>().value(0), "x");
        assert!(batch.column(1).is_null(0));
        assert_eq!(batch.column(2).as_primitive::<crate::arrow::datatypes::Int32Type>().value(0), 7);
    }

    /// Unprepared queries return text. That must end the stream even when bad
    /// rows are being skipped, or the whole result would silently vanish.
    #[tokio::test]
    #[ignore]
    async fn test_text_format_rows_are_not_skippable() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let schema = Schema::new(vec![Field::new("n", DataType::Int32, true)]);
        let results: Vec<_> = Encoder::new(PgCodec, &schema)
            .unwrap()
            .with_on_row_error(crate::encode::OnRowError::Skip)
            .encode_rows(sqlx::raw_sql("SELECT n FROM (VALUES (1), (2)) v(n)").fetch(&pool))
            .collect()
            .await;
        assert!(
            matches!(
                &results[..],
                [Err(BatchError::Source(PostgresEncodeError::TextFormat { column, .. }))] if column == "n"
            ),
            "unexpected results: {results:?}"
        );
    }

    #[tokio::test]
    #[ignore]
    async fn test_renamed_columns() {
        let Some(pool) = setup_db().await else {
            return;
        };
        let schema = Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("user_id", DataType::Int32, false),
        ]);
        let batch = Encoder::new(PgCodec, &schema)
            .unwrap()
            .rename("user_id", "id2")
            .unwrap()
            .encode_rows(sqlx::query("SELECT 1 AS id2, 2 AS id").fetch(&pool))
            .next()
            .await
            .unwrap()
            .unwrap();
        let id = |i| batch.column(i).as_primitive::<crate::arrow::datatypes::Int32Type>().value(0);
        assert_eq!([id(0), id(1)], [2, 1]);
    }
}
