//! rusqlite glue: derive an arrow schema from a [`Statement`] and encode its
//! [`Rows`] in place.
//!
//! ```
//! use arrow_encoder::Encoder;
//! use rusqlite::Connection;
//!
//! let db = Connection::open_in_memory()?;
//! db.execute_batch(
//!     "CREATE TABLE users (name TEXT, age INTEGER);
//!      INSERT INTO users VALUES ('Alice', 30), ('Bob', 17);",
//! )?;
//!
//! let mut stmt = db.prepare("SELECT * FROM users WHERE age > ?1")?;
//! let encoder = Encoder::from_stmt(&stmt)?;
//!
//! for batch in encoder.encode_rusqlite(stmt.query([18])?) {
//!     assert_eq!(batch?.num_rows(), 1);
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::cell::OnceCell;
use std::marker::PhantomData;

use rusqlite::types::ValueRef;
use rusqlite::{Row, Rows, Statement};

use crate::arrow::array::RecordBatch;
use crate::arrow::datatypes::{Field, Schema};
use crate::arrow::error::ArrowError;
use crate::arrow::record_batch::{RecordBatchIterator, RecordBatchReader};
use crate::codec::delegate_coercions;
use crate::encode::{BatchError, Codec, Coerced, Ctx, Encoder, Prepared, PreparedWith};
use crate::types::{self, macros};

use super::core::{DefaultSqliteTypeMapping, SqliteCodec, SqliteErr, SqliteTypeMapping, SqliteValueRef};
use super::{SqliteEncodeError, schema_from_columns};

impl Prepared for Statement<'_> {
    type Codec = SqliteCodec;
    type Error = SqliteEncodeError;

    fn schema(&self) -> Result<Schema, SqliteEncodeError> {
        self.schema_with(&DefaultSqliteTypeMapping)
    }
}

impl<M: SqliteTypeMapping> PreparedWith<M> for Statement<'_> {
    fn schema_with(&self, mapping: &M) -> Result<Schema, SqliteEncodeError> {
        // A `Vec` or an iterator, depending on the rusqlite version.
        #[allow(clippy::useless_conversion)]
        let columns: Vec<_> = self.columns().into_iter().collect();
        schema_from_columns(mapping, columns.iter().map(|c| (c.name(), c.decl_type())))
    }
}

/// What [`RusqliteCodec`] reads: only ever a [`Row`]. The codec has to be generic
/// because the compiler can't match `Row<'stmt>: 'r` to the bound on
/// [`Codec::Source`], but can for a type parameter.
trait ReadRow {
    fn column_names(&self) -> Vec<String>;
    fn value_at(&self, index: usize) -> Option<SqliteValueRef<'_>>;
}

impl ReadRow for Row<'_> {
    fn column_names(&self) -> Vec<String> {
        let stmt: &Statement<'_> = self.as_ref();
        stmt.column_names().into_iter().map(String::from).collect()
    }

    fn value_at(&self, index: usize) -> Option<SqliteValueRef<'_>> {
        // The only failure is an index out of range.
        Some(match self.get_ref(index).ok()? {
            ValueRef::Null => SqliteValueRef::Null,
            ValueRef::Integer(v) => SqliteValueRef::Integer(v),
            ValueRef::Real(v) => SqliteValueRef::Real(v),
            ValueRef::Text(v) => SqliteValueRef::Text(v),
            ValueRef::Blob(v) => SqliteValueRef::Blob(v),
        })
    }
}

/// [`SqliteCodec`] reading a rusqlite row in place.
struct RusqliteCodec<R> {
    inner: SqliteCodec,
    /// The result's column names, taken from the first row. SQLite may prepare
    /// the statement again when it starts running, so not from before then.
    names: OnceCell<Vec<String>>,
    row: PhantomData<fn(&R)>,
}

impl<R: ReadRow> RusqliteCodec<R> {
    fn names(&self, row: &R) -> &[String] {
        self.names.get_or_init(|| row.column_names())
    }
}

impl<R: ReadRow> Codec for RusqliteCodec<R> {
    type Row = R;
    type Error = SqliteErr;
    type Source<'r>
        = SqliteValueRef<'r>
    where
        R: 'r;

    fn locate<'r>(&self, field: &Field, row: &'r R) -> Option<SqliteValueRef<'r>> {
        let index = self.names(row).iter().position(|name| name == field.name())?;
        row.value_at(index)
    }

    /// Same rule as [`SqliteCodec`]: by position if the name matches, else by
    /// name.
    fn locate_at<'r>(
        &self,
        index: usize,
        field: &Field,
        row: &'r R,
    ) -> Option<SqliteValueRef<'r>> {
        match self.names(row).get(index) {
            Some(name) if name == field.name() => row.value_at(index),
            _ => self.locate(field, row),
        }
    }

    macros::with_variants! { delegate_coercions!([SqliteValueRef]) }
}

impl Encoder<SqliteCodec> {
    /// Encode the rows of a rusqlite query, as returned by `stmt.query(..)`.
    /// Values are read straight from SQLite's memory.
    pub fn encode_rusqlite(self, rows: Rows<'_>) -> RusqliteBatches<'_> {
        let encoder = self.map_codec(|inner| RusqliteCodec {
            inner,
            names: OnceCell::new(),
            row: PhantomData,
        });
        RusqliteBatches { encoder, rows, done: false }
    }
}

/// Iterator of batches, from [`Encoder::encode_rusqlite`]. A row error doesn't
/// end it: keep iterating to continue with the next row.
pub struct RusqliteBatches<'stmt> {
    encoder: Encoder<RusqliteCodec<Row<'stmt>>>,
    rows: Rows<'stmt>,
    done: bool,
}

impl<'stmt> RusqliteBatches<'stmt> {
    /// Rows dropped so far under [`OnRowError::Skip`](crate::OnRowError::Skip).
    pub fn skipped(&self) -> u64 {
        self.encoder.skipped()
    }

    /// Adapt to arrow's [`RecordBatchReader`], which most arrow writers accept.
    pub fn into_reader(self) -> impl RecordBatchReader + 'stmt {
        let schema = self.encoder.schema().clone();
        let batches =
            self.map(|batch| batch.map_err(|e| ArrowError::ExternalError(Box::new(e))));
        RecordBatchIterator::new(batches, schema)
    }
}

// NOTE: The same state machine as `BatchIter`, which can't be used here: a
// rusqlite row borrows from `Rows` and is gone once the next one is read.
impl Iterator for RusqliteBatches<'_> {
    type Item = Result<RecordBatch, BatchError<SqliteEncodeError>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        loop {
            let result = match self.rows.next() {
                Ok(Some(row)) => self.encoder.push(row),
                Ok(None) => {
                    self.done = true;
                    let last = self.encoder.flush().transpose()?;
                    return Some(last.map_err(|e| e.map_source(Into::into)));
                }
                Err(e) => {
                    self.done = true;
                    return Some(Err(BatchError::Source(e.into())));
                }
            };
            match result {
                Ok(None) => {}
                Ok(Some(batch)) => return Some(Ok(batch)),
                Err(e) => {
                    self.done = !e.is_row();
                    return Some(Err(e.map_source(Into::into)));
                }
            }
        }
    }
}
