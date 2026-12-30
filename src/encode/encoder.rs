//! [`Encoder`], the crate's entry point: row batching on top of the raw
//! [`Batcher`] core, with the [`BatchError`] taxonomy and [`OnRowError`] policy.

use std::sync::Arc;

use crate::arrow::array::RecordBatch;
use crate::arrow::datatypes::{Schema, SchemaRef};
use crate::arrow::error::ArrowError;
use crate::encode::Codec;
use crate::encode::batcher::{Batcher, StageFault};

/// What the iterator/stream adapters do with skippable per-row errors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OnRowError {
    /// Yield the `BatchError::Row` to the caller (default). The adapter is NOT
    /// fused by row errors — the batcher is intact and the caller may keep
    /// pulling.
    #[default]
    Fail,
    /// Silently skip bad rows, counting them (see [`Encoder::skipped`]).
    Skip,
}

/// A batching error wrapped with column/row context. `is_row()` distinguishes
/// skippable per-row failures (batcher state unchanged) from fatal ones.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum BatchError<E> {
    /// Phase-1 (stage) failure: a coerce error or a missing required field. The
    /// batcher state is UNCHANGED; the caller may skip the row and keep pushing.
    #[error("column '{column}' at row {row}: {source}")]
    Row {
        column: Arc<str>,
        /// Zero-based position among all rows pushed, bad ones included.
        row: u64,
        #[source]
        source: E,
    },
    /// Commit failure: a staged cell was incompatible with its builder. The
    /// batcher is poisoned; all further calls fail with `Poisoned`.
    #[error("fatal encode error in column '{column}' at row {row}: {source}")]
    Fatal {
        column: Arc<str>,
        row: u64,
        #[source]
        source: ArrowError,
    },
    /// A column failed to finish (array invariant check).
    #[error("failed to finish column '{column}': {source}")]
    Finish {
        column: Arc<str>,
        #[source]
        source: ArrowError,
    },
    /// `RecordBatch` assembly failed.
    #[error(transparent)]
    Arrow(#[from] ArrowError),
    /// The input row stream itself yielded an error (`encode_stream` only).
    #[error("row source error: {0}")]
    Source(#[source] E),
    #[error("batcher poisoned by a previous fatal error")]
    Poisoned,
}

impl<E> BatchError<E> {
    /// True iff the batcher is still usable after this error (the row can be
    /// skipped and encoding can continue).
    pub fn is_row(&self) -> bool {
        matches!(self, Self::Row { .. })
    }

    /// Converts the codec error, keeping the column/row context.
    #[cfg(any(feature = "async", feature = "mysql-sync", feature = "sqlite-rusqlite"))]
    pub(crate) fn map_source<F>(self, f: impl FnOnce(E) -> F) -> BatchError<F> {
        match self {
            Self::Row { column, row, source } => BatchError::Row {
                column,
                row,
                source: f(source),
            },
            Self::Fatal { column, row, source } => BatchError::Fatal { column, row, source },
            Self::Finish { column, source } => BatchError::Finish { column, source },
            Self::Arrow(source) => BatchError::Arrow(source),
            Self::Source(source) => BatchError::Source(f(source)),
            Self::Poisoned => BatchError::Poisoned,
        }
    }
}

const DEFAULT_BATCH_SIZE: usize = 8192;

/// Encodes rows into [`RecordBatch`]es of a fixed schema.
///
/// Feed it an iterator with [`encode`](Self::encode), an async stream with
/// `encode_stream`, or single rows with [`push`](Self::push) and
/// [`flush`](Self::flush).
///
/// A row is encoded in full before any of it is stored, so a bad row never
/// leaves a batch half-written: it can be skipped and encoding continues.
pub struct Encoder<C: Codec> {
    inner: Batcher<C>,
    schema: SchemaRef,
    batch_size: usize,
    /// Rows in the pending batch.
    rows: usize,
    /// Rows pushed since construction, bad ones included; reported in errors.
    rows_pushed: u64,
    poisoned: bool,
    on_row_error: OnRowError,
    skipped: u64,
}

impl<C: Codec> Encoder<C>
where
    C::Error: From<ArrowError>,
{
    /// An encoder for `schema`, with batches of 8192 rows and row errors
    /// returned to the caller. Errors if a column's type is unsupported.
    pub fn new(codec: C, schema: &Schema) -> Result<Self, ArrowError> {
        let fields = schema.fields().iter().cloned();
        Ok(Self {
            inner: Batcher::try_new(codec, fields, DEFAULT_BATCH_SIZE)?,
            schema: Arc::new(schema.clone()),
            batch_size: DEFAULT_BATCH_SIZE,
            rows: 0,
            rows_pushed: 0,
            poisoned: false,
            on_row_error: OnRowError::default(),
            skipped: 0,
        })
    }

    /// Convert the codec, keeping settings and pending rows. Lets one encoder
    /// read several row types that hold the same values.
    #[cfg(any(
        feature = "mysql-async",
        feature = "mysql-sqlx",
        feature = "mysql-sync",
        feature = "postgres-sqlx",
        feature = "sqlite-rusqlite",
        feature = "sqlite-sqlx"
    ))]
    pub(crate) fn map_codec<D: Codec>(self, f: impl FnOnce(C) -> D) -> Encoder<D> {
        Encoder {
            inner: self.inner.map_codec(f),
            schema: self.schema,
            batch_size: self.batch_size,
            rows: self.rows,
            rows_pushed: self.rows_pushed,
            poisoned: self.poisoned,
            on_row_error: self.on_row_error,
            skipped: self.skipped,
        }
    }

    /// The most rows a batch may hold; 0 is treated as 1.
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    /// Read `column` from a differently named field of the row. Errors if the
    /// schema has no such column.
    pub fn rename(mut self, column: &str, source: impl Into<String>) -> Result<Self, ArrowError> {
        let source = source.into();
        let renamed = self.inner.rename(|name| (name == column).then(|| source.clone()));
        if renamed == 0 {
            return Err(ArrowError::InvalidArgumentError(format!(
                "cannot rename column '{column}': not in the schema"
            )));
        }
        Ok(self)
    }

    /// Read every column from the field that `source` names, given the column's
    /// name. It runs once per column, now, never per row.
    pub fn rename_all(mut self, mut source: impl FnMut(&str) -> String) -> Self {
        self.inner.rename(|name| Some(source(name)));
        self
    }

    /// What to do with a row that can't be encoded.
    pub fn with_on_row_error(mut self, policy: OnRowError) -> Self {
        self.on_row_error = policy;
        self
    }

    #[inline]
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    #[inline]
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// True if no rows are waiting to be flushed.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// Rows dropped so far under [`OnRowError::Skip`].
    #[inline]
    pub fn skipped(&self) -> u64 {
        self.skipped
    }

    /// True once a fatal error has occurred; every subsequent call fails.
    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Encode one row, returning the batch if this row filled it.
    pub fn push(&mut self, row: &C::Row) -> Result<Option<RecordBatch>, BatchError<C::Error>> {
        if self.poisoned {
            return Err(BatchError::Poisoned);
        }

        match self.stage(row) {
            Ok(()) => {}
            // Skip only swallows row errors; fatal errors still poison + return.
            Err(e) if e.is_row() && self.on_row_error == OnRowError::Skip => {
                self.skipped += 1;
            }
            Err(e) => return Err(e),
        }

        if self.rows >= self.batch_size {
            return self.flush();
        }
        Ok(None)
    }

    /// Take the pending rows as a batch, or `None` if there are none.
    pub fn flush(&mut self) -> Result<Option<RecordBatch>, BatchError<C::Error>> {
        if self.poisoned {
            return Err(BatchError::Poisoned);
        }
        if self.is_empty() {
            return Ok(None);
        }
        let arrays = self.inner.finish_columns();
        match RecordBatch::try_new(self.schema.clone(), arrays) {
            Ok(batch) => {
                self.rows = 0;
                Ok(Some(batch))
            }
            Err(source) => {
                self.poisoned = true;
                Err(BatchError::Finish {
                    column: Arc::from("<batch>"),
                    source,
                })
            }
        }
    }

    /// Phase 1 (stage, skippable on fault) then phase 2 (commit, fatal on fault).
    fn stage(&mut self, row: &C::Row) -> Result<(), BatchError<C::Error>> {
        let position = self.rows_pushed;
        self.rows_pushed += 1;
        match self.inner.stage_row(row) {
            Ok(()) => {}
            Err(StageFault::Row { column, source }) => {
                return Err(BatchError::Row {
                    column,
                    row: position,
                    source,
                });
            }
        }
        if let Err((column, source)) = self.inner.commit_row() {
            self.poisoned = true;
            return Err(BatchError::Fatal {
                column,
                row: position,
                source,
            });
        }
        self.rows += 1;
        Ok(())
    }
}
