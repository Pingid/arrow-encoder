//! Glue for the `mysql` crate: derive an arrow schema from a prepared statement
//! and encode its rows in place.
//!
//! ```no_run
//! use arrow_encoder::Encoder;
//! use mysql::prelude::Queryable;
//! use mysql::{Conn, Opts};
//!
//! let mut db = Conn::new(Opts::from_url("mysql://...")?)?;
//! let stmt = db.prep("SELECT * FROM users WHERE age > ?")?;
//!
//! let encoder = Encoder::from_stmt(&stmt)?;
//! for batch in encoder.encode_mysql(db.exec_iter(&stmt, (18,))?) {
//!     println!("{} rows", batch?.num_rows());
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use crate::arrow::array::RecordBatch;
use crate::arrow::error::ArrowError;
use crate::arrow::record_batch::{RecordBatchIterator, RecordBatchReader};
use crate::encode::{BatchError, Encoder};

super::common::mysql_common_adapter!(mysql);

impl Encoder<MysqlCodec> {
    /// Encode the rows of a query run with the `mysql` crate, as returned by
    /// `exec_iter` or `query_iter`. Only the first result set is read.
    pub fn encode_mysql<I>(self, rows: I) -> MysqlBatches<I::IntoIter>
    where
        I: IntoIterator<Item = mysql::Result<Row>>,
    {
        let encoder = self.map_codec(|inner| RowCodec { inner });
        MysqlBatches { encoder, rows: rows.into_iter(), done: false }
    }
}

/// Iterator of batches, from [`Encoder::encode_mysql`]. A row error doesn't end
/// it: keep iterating to continue with the next row.
pub struct MysqlBatches<I> {
    encoder: Encoder<RowCodec>,
    rows: I,
    done: bool,
}

impl<I: Iterator<Item = mysql::Result<Row>>> MysqlBatches<I> {
    /// Rows dropped so far under [`OnRowError::Skip`](crate::OnRowError::Skip).
    pub fn skipped(&self) -> u64 {
        self.encoder.skipped()
    }

    /// Adapt to arrow's [`RecordBatchReader`], which most arrow writers accept.
    pub fn into_reader(self) -> impl RecordBatchReader {
        let schema = self.encoder.schema().clone();
        let batches =
            self.map(|batch| batch.map_err(|e| ArrowError::ExternalError(Box::new(e))));
        RecordBatchIterator::new(batches, schema)
    }
}

// NOTE: The same state machine as `BatchIter`, over rows that can fail.
impl<I: Iterator<Item = mysql::Result<Row>>> Iterator for MysqlBatches<I> {
    type Item = Result<RecordBatch, BatchError<MysqlEncodeError>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        for row in self.rows.by_ref() {
            let result = match row {
                Ok(row) => self.encoder.push(&row),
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
        self.done = true;
        let last = self.encoder.flush().transpose()?;
        Some(last.map_err(|e| e.map_source(Into::into)))
    }
}
