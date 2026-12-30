//! sqlx glue: derive an arrow schema from a [`MySqlStatement`] and encode its
//! rows in place.
//!
//! ```no_run
//! use arrow_encoder::Encoder;
//! use futures::TryStreamExt;
//! use sqlx::{Executor, MySqlPool, Statement};
//!
//! # #[tokio::main]
//! # async fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let pool = MySqlPool::connect("mysql://...").await?;
//! let stmt = pool.prepare("SELECT * FROM users WHERE age > ?").await?;
//!
//! let mut batches = Encoder::from_stmt(&stmt)?.encode_rows(stmt.query().bind(18).fetch(&pool));
//! while let Some(batch) = batches.try_next().await? {
//!     println!("{} rows", batch.num_rows());
//! }
//! # Ok(())
//! # }
//! ```

use futures::{Stream, StreamExt};
use sqlx::mysql::{MySqlRow as SqlxRow, MySqlStatement, MySqlValueRef as SqlxValueRef};
use sqlx::{Column as _, Decode, MySql, Row, Statement, TypeInfo, ValueRef};

use crate::arrow::datatypes::{Field, Schema};
use crate::codec::delegate_coercions;
use crate::encode::{BatchStream, Codec, Coerced, Ctx, Encoder, Prepared, PreparedWith};
use crate::types::{self, macros};

use super::core::{
    DefaultMysqlTypeMapping, MysqlCodec, MysqlDate, MysqlDateTime, MysqlErr, MysqlTime, MysqlType,
    MysqlTypeMapping, MysqlValueRef,
};
use super::{MysqlEncodeError, schema_from_columns};

impl Prepared for MySqlStatement<'_> {
    type Codec = MysqlCodec;
    type Error = MysqlEncodeError;

    fn schema(&self) -> Result<Schema, MysqlEncodeError> {
        self.schema_with(&DefaultMysqlTypeMapping)
    }
}

impl<M: MysqlTypeMapping> PreparedWith<M> for MySqlStatement<'_> {
    fn schema_with(&self, mapping: &M) -> Result<Schema, MysqlEncodeError> {
        let columns = self.columns().iter();
        schema_from_columns(mapping, columns.map(|c| (c.name(), column_type(c.type_info().name()))))
    }
}

/// sqlx keeps the details of a type to itself, all but this name.
fn column_type(name: &str) -> MysqlType {
    let (base, unsigned) = match name.strip_suffix(" UNSIGNED") {
        Some(base) => (base, true),
        None => (name, false),
    };
    match base {
        "NULL" => MysqlType::Null,
        "BOOLEAN" => MysqlType::Boolean,
        "TINYINT" => MysqlType::TinyInt { unsigned },
        "SMALLINT" => MysqlType::SmallInt { unsigned },
        "MEDIUMINT" => MysqlType::MediumInt { unsigned },
        "INT" => MysqlType::Int { unsigned },
        "BIGINT" => MysqlType::BigInt { unsigned },
        "FLOAT" => MysqlType::Float,
        "DOUBLE" => MysqlType::Double,
        "DECIMAL" => MysqlType::Decimal { size: None },
        "BIT" => MysqlType::Bit,
        "YEAR" => MysqlType::Year,
        "DATE" => MysqlType::Date,
        "DATETIME" => MysqlType::DateTime,
        "TIMESTAMP" => MysqlType::Timestamp,
        "TIME" => MysqlType::Time,
        "CHAR" | "VARCHAR" | "TINYTEXT" | "TEXT" | "MEDIUMTEXT" | "LONGTEXT" => MysqlType::Text,
        "BINARY" | "VARBINARY" | "TINYBLOB" | "BLOB" | "MEDIUMBLOB" | "LONGBLOB" => {
            MysqlType::Binary
        }
        "ENUM" => MysqlType::Enum,
        "SET" => MysqlType::Set,
        "JSON" => MysqlType::Json,
        "GEOMETRY" => MysqlType::Geometry,
        _ => MysqlType::Other,
    }
}

fn value_at(row: &SqlxRow, index: usize) -> Option<MysqlValueRef<'_>> {
    /// sqlx's own conversion, without its check against the Rust type.
    fn decode<'r, T: Decode<'r, MySql>>(value: SqlxValueRef<'r>) -> Option<T> {
        T::decode(value).ok()
    }

    let value = row.try_get_raw(index).ok()?;
    // Not `is_null`, which is also true for zero dates.
    let Some(bytes) = decode::<&[u8]>(value.clone()) else {
        return Some(MysqlValueRef::Null);
    };
    let tp = value.type_info().into_owned();
    let decoded = match tp.name() {
        "BOOLEAN" | "TINYINT" | "SMALLINT" | "MEDIUMINT" | "INT" | "BIGINT" => {
            decode(value).map(MysqlValueRef::Int)
        }
        "TINYINT UNSIGNED" | "SMALLINT UNSIGNED" | "MEDIUMINT UNSIGNED" | "INT UNSIGNED"
        | "BIGINT UNSIGNED" | "YEAR" | "BIT" => decode(value).map(MysqlValueRef::UInt),
        "FLOAT" => decode(value).map(MysqlValueRef::Float),
        "DOUBLE" => decode(value).map(MysqlValueRef::Double),
        "DATE" => binary_datetime(bytes).map(|at| MysqlValueRef::Date(at.date)),
        "DATETIME" | "TIMESTAMP" => binary_datetime(bytes).map(MysqlValueRef::DateTime),
        "TIME" => binary_time(bytes).map(MysqlValueRef::Time),
        _ => None,
    };
    // Strings, and dates and times in text form.
    Some(decoded.unwrap_or(MysqlValueRef::Bytes(bytes)))
}

// sqlx doesn't tell the protocols apart, but the bytes do: a binary date or time
// starts with its length, at most 12, and a text one with a digit or a sign.

fn binary_datetime(bytes: &[u8]) -> Option<MysqlDateTime> {
    let (&len, fields) = bytes.split_first()?;
    if len as usize != fields.len() || !matches!(len, 0 | 4 | 7 | 11) {
        return None;
    }
    // Trailing fields that are zero aren't sent.
    let mut all = [0; 11];
    all[..fields.len()].copy_from_slice(fields);
    let [y1, y2, month, day, hour, minute, second, u1, u2, u3, u4] = all;
    let date = MysqlDate { year: u16::from_le_bytes([y1, y2]), month, day };
    Some(MysqlDateTime { date, hour, minute, second, micros: u32::from_le_bytes([u1, u2, u3, u4]) })
}

fn binary_time(bytes: &[u8]) -> Option<MysqlTime> {
    let (&len, fields) = bytes.split_first()?;
    if len as usize != fields.len() || !matches!(len, 0 | 8 | 12) {
        return None;
    }
    let mut all = [0; 12];
    all[..fields.len()].copy_from_slice(fields);
    let [negative, d1, d2, d3, d4, hours, minutes, seconds, u1, u2, u3, u4] = all;
    let days = u32::from_le_bytes([d1, d2, d3, d4]);
    Some(MysqlTime {
        negative: negative != 0,
        hours: days.checked_mul(24)?.checked_add(hours.into())?,
        minutes,
        seconds,
        micros: u32::from_le_bytes([u1, u2, u3, u4]),
    })
}

/// [`MysqlCodec`] reading a sqlx row in place.
struct SqlxCodec {
    inner: MysqlCodec,
}

impl Codec for SqlxCodec {
    type Row = SqlxRow;
    type Error = MysqlErr;
    type Source<'r> = MysqlValueRef<'r>;

    fn locate<'r>(&self, field: &Field, row: &'r SqlxRow) -> Option<MysqlValueRef<'r>> {
        let index = row.columns().iter().position(|c| c.name() == field.name())?;
        value_at(row, index)
    }

    /// Same rule as [`MysqlCodec`]: by position if the name matches, else by
    /// name.
    fn locate_at<'r>(
        &self,
        index: usize,
        field: &Field,
        row: &'r SqlxRow,
    ) -> Option<MysqlValueRef<'r>> {
        match row.columns().get(index) {
            Some(column) if column.name() == field.name() => value_at(row, index),
            _ => self.locate(field, row),
        }
    }

    macros::with_variants! { delegate_coercions!([MysqlValueRef]) }
}

impl Encoder<MysqlCodec> {
    /// Encode the rows of a running query, as returned by sqlx's `fetch`. Values
    /// are read straight from sqlx's rows.
    pub fn encode_rows<S>(
        self,
        rows: S,
    ) -> BatchStream<
        impl Codec<Row = SqlxRow, Error = MysqlErr>,
        impl Stream<Item = Result<SqlxRow, MysqlEncodeError>>,
    >
    where
        S: Stream<Item = Result<SqlxRow, sqlx::Error>>,
    {
        let rows = rows.map(|row| row.map_err(MysqlEncodeError::from));
        self.map_codec(|inner| SqlxCodec { inner }).encode_stream(rows)
    }
}
