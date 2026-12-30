//! sqlx glue: derive an arrow schema from a [`SqliteStatement`] and encode its
//! rows in place.
//!
//! ```
//! use arrow_encoder::Encoder;
//! use futures::TryStreamExt;
//! use sqlx::{Connection, Executor, SqliteConnection, Statement};
//!
//! # #[tokio::main]
//! # async fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut db = SqliteConnection::connect("sqlite::memory:").await?;
//! db.execute("CREATE TABLE users (name TEXT, age INTEGER)").await?;
//! db.execute("INSERT INTO users VALUES ('Alice', 30), ('Bob', 17)").await?;
//!
//! let stmt = db.prepare("SELECT * FROM users WHERE age > ?1").await?;
//!
//! let mut batches = Encoder::from_stmt(&stmt)?.encode_rows(stmt.query().bind(18).fetch(&mut db));
//! while let Some(batch) = batches.try_next().await? {
//!     assert_eq!(batch.num_rows(), 1);
//! }
//! # Ok(())
//! # }
//! ```

use futures::{Stream, StreamExt};
use sqlx::sqlite::{SqliteRow as SqlxRow, SqliteStatement};
use sqlx::{Column as _, Decode, Row, Statement, TypeInfo, ValueRef};

use crate::arrow::datatypes::{Field, Schema};
use crate::codec::delegate_coercions;
use crate::encode::{BatchStream, Codec, Coerced, Ctx, Encoder, Prepared, PreparedWith};
use crate::types::{self, macros};

use super::core::{DefaultSqliteTypeMapping, SqliteCodec, SqliteErr, SqliteTypeMapping, SqliteValueRef};
use super::{SqliteEncodeError, schema_from_columns};

impl Prepared for SqliteStatement<'_> {
    type Codec = SqliteCodec;
    type Error = SqliteEncodeError;

    fn schema(&self) -> Result<Schema, SqliteEncodeError> {
        self.schema_with(&DefaultSqliteTypeMapping)
    }
}

/// sqlx reports a simplified declared type: `VARCHAR(20)` is `TEXT`. One it
/// doesn't know, such as `DECIMAL`, counts as not declared.
impl<M: SqliteTypeMapping> PreparedWith<M> for SqliteStatement<'_> {
    fn schema_with(&self, mapping: &M) -> Result<Schema, SqliteEncodeError> {
        let columns = self.columns().iter().map(|column| {
            let declared = column.type_info();
            (column.name(), (!declared.is_null()).then(|| declared.name()))
        });
        schema_from_columns(mapping, columns)
    }
}

/// [`SqliteCodec`] reading a sqlx row in place.
struct SqlxCodec {
    inner: SqliteCodec,
}

fn value_at(row: &SqlxRow, index: usize) -> Option<SqliteValueRef<'_>> {
    /// sqlx's own conversion, without its check against the Rust type.
    fn decode<'r, T: Decode<'r, sqlx::Sqlite>>(value: sqlx::sqlite::SqliteValueRef<'r>) -> Option<T> {
        T::decode(value).ok()
    }

    let value = row.try_get_raw(index).ok()?;
    if value.is_null() {
        return Some(SqliteValueRef::Null);
    }
    // For a value that isn't NULL this is its storage class, not the column's
    // declared type. The matching conversions below can't fail.
    let class = value.type_info().into_owned();
    match class.name() {
        "INTEGER" => decode(value).map(SqliteValueRef::Integer),
        "REAL" => decode(value).map(SqliteValueRef::Real),
        "TEXT" => decode(value).map(SqliteValueRef::Text),
        _ => decode(value).map(SqliteValueRef::Blob),
    }
}

impl Codec for SqlxCodec {
    type Row = SqlxRow;
    type Error = SqliteErr;
    type Source<'r> = SqliteValueRef<'r>;

    fn locate<'r>(&self, field: &Field, row: &'r SqlxRow) -> Option<SqliteValueRef<'r>> {
        let index = row.columns().iter().position(|c| c.name() == field.name())?;
        value_at(row, index)
    }

    /// Same rule as [`SqliteCodec`]: by position if the name matches, else by
    /// name.
    fn locate_at<'r>(
        &self,
        index: usize,
        field: &Field,
        row: &'r SqlxRow,
    ) -> Option<SqliteValueRef<'r>> {
        match row.columns().get(index) {
            Some(column) if column.name() == field.name() => value_at(row, index),
            _ => self.locate(field, row),
        }
    }

    macros::with_variants! { delegate_coercions!([SqliteValueRef]) }
}

impl Encoder<SqliteCodec> {
    /// Encode the rows of a running query, as returned by sqlx's `fetch`. Values
    /// are read straight from sqlx's rows.
    pub fn encode_rows<S>(
        self,
        rows: S,
    ) -> BatchStream<
        impl Codec<Row = SqlxRow, Error = SqliteErr>,
        impl Stream<Item = Result<SqlxRow, SqliteEncodeError>>,
    >
    where
        S: Stream<Item = Result<SqlxRow, sqlx::Error>>,
    {
        let rows = rows.map(|row| row.map_err(SqliteEncodeError::from));
        self.map_codec(|inner| SqlxCodec { inner }).encode_stream(rows)
    }
}
