use std::marker::PhantomData;
use std::sync::Arc;

use arrow::array::{ArrayRef, RecordBatch};
use arrow::datatypes::{Field, Schema};
use arrow::error::ArrowError;

mod builder;
pub use builder::*;

/// Per-column encoder for a given row type.
pub trait FieldEncoder<Row> {
    type Error;

    /// Append one row's value into this column.
    fn append(&mut self, row: &Row) -> Result<(), Self::Error>;

    /// Finish this column and produce the final Arrow array.
    fn finish(&mut self) -> ArrayRef;
}

/// Factory for creating a column encoder from an Arrow `Field`.
/// Shares the same `Error` as `FieldEncoder<Row>`.
pub trait FieldEncoderFactory<Row>: Sized + FieldEncoder<Row> {
    fn for_field(field: &Arc<Field>, capacity: usize) -> Result<Self, Self::Error>;
}

/// Batches rows into `RecordBatch`es using a set of per-column encoders.
pub struct RowBatcher<E, Row> {
    schema: Arc<Schema>,
    cols: Vec<E>,
    batch_size: usize,
    rows: usize,
    _marker: PhantomData<Row>,
}

impl<E, Row> RowBatcher<E, Row>
where E: FieldEncoder<Row>
{
    /// Construct from an existing set of column encoders.
    pub fn new(schema: Arc<Schema>, cols: Vec<E>, batch_size: usize) -> Self {
        Self {
            schema,
            cols,
            batch_size,
            rows: 0,
            _marker: PhantomData,
        }
    }

    /// Append a single row to all columns.
    pub fn push_row(&mut self, row: &Row) -> Result<(), E::Error> {
        for col in self.cols.iter_mut() {
            col.append(row)?;
        }
        self.rows += 1;
        Ok(())
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.rows >= self.batch_size
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// Finish the current batch and build a `RecordBatch`.
    pub fn finish_batch(&mut self) -> Result<RecordBatch, ArrowError> {
        let arrays: Vec<ArrayRef> = self.cols.iter_mut().map(|c| c.finish()).collect();
        self.rows = 0;
        RecordBatch::try_new(self.schema.clone(), arrays)
    }

    pub fn schema(&self) -> &Arc<Schema> {
        &self.schema
    }
}

impl<E, Row> RowBatcher<E, Row>
where E: FieldEncoderFactory<Row>
{
    /// Build encoders for each field in the schema using `FieldEncoderFactory`.
    pub fn from_schema(
        schema: Arc<Schema>, batch_size: usize, capacity: usize,
    ) -> Result<Self, E::Error> {
        let cols = schema
            .fields()
            .iter()
            .map(|f| E::for_field(f, capacity))
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self::new(schema, cols, batch_size))
    }
}

/// Generic iterator that turns an iterator of rows into an iterator of `RecordBatch`es.
pub struct FieldBatchEncoder<E, I, Row> {
    pub(crate) values: I,
    pub(crate) batcher: RowBatcher<E, Row>,
}

impl<E, I, Row> FieldBatchEncoder<E, I, Row>
where
    E: FieldEncoderFactory<Row>,
    I: Iterator<Item = Row>,
{
    pub fn from_schema(
        schema: Arc<Schema>, values: I, batch_size: usize, capacity: usize,
    ) -> Result<Self, E::Error> {
        let batcher = RowBatcher::<E, Row>::from_schema(schema, batch_size, capacity)?;
        Ok(Self { values, batcher })
    }

    /// Construct from pre-built column encoders.
    #[allow(dead_code)]
    pub fn new_with_cols(schema: Arc<Schema>, cols: Vec<E>, values: I, batch_size: usize) -> Self
    where E: FieldEncoder<Row> {
        let batcher = RowBatcher::new(schema, cols, batch_size);
        Self { values, batcher }
    }

    /// Fills up to `batch_size` rows or until the input iterator is exhausted.
    pub fn write_next(&mut self) -> Result<Option<RecordBatch>, E::Error>
    where E::Error: From<ArrowError> {
        while !self.batcher.is_full() {
            match self.values.next() {
                Some(row) => self.batcher.push_row(&row)?,
                None => break,
            }
        }

        if self.batcher.is_empty() {
            Ok(None)
        } else {
            let batch = self.batcher.finish_batch().map_err(E::Error::from)?;
            Ok(Some(batch))
        }
    }

    pub fn into_inner(self) -> (RowBatcher<E, Row>, I) {
        (self.batcher, self.values)
    }

    #[allow(dead_code)]
    pub fn batcher(&self) -> &RowBatcher<E, Row> {
        &self.batcher
    }
}

impl<E, I, Row> Iterator for FieldBatchEncoder<E, I, Row>
where
    E: FieldEncoderFactory<Row>,
    I: Iterator<Item = Row>,
    E::Error: From<ArrowError>,
{
    type Item = Result<RecordBatch, E::Error>;

    fn next(&mut self) -> Option<Self::Item> {
        self.write_next().transpose()
    }
}

/// Options for schema inference (you can extend this over time).
#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
pub struct InferOptions {
    /// Maximum number of rows to look at during inference (optional).
    pub max_rows: Option<usize>,
}

/// Trait for dynamic / inferred schema support on a row source.
#[allow(dead_code)]
pub trait SchemaBuilder<Row> {
    type Error;

    /// Observe one row, update inference state.
    fn observe_row(&mut self, row: &Row) -> Result<(), Self::Error>;

    /// Finish and produce an Arrow schema.
    fn finish(self) -> Result<Arc<Schema>, Self::Error>;
}

/// Marker trait for encoders that support schema inference for `Row`.
#[allow(dead_code)]
pub trait SupportsSchemaInference<Row> {
    type Error;
    type Builder: SchemaBuilder<Row, Error = Self::Error>;

    fn new_schema_builder(opts: &InferOptions) -> Self::Builder;
}

/// Convenience helper to infer a schema from an iterator of rows.
///
/// This is intentionally simple; if you want `max_rows` to actually
/// short-circuit, you can add a more advanced version that works on an Iterator.
#[allow(dead_code)]
pub fn infer_schema<Row, B, I>(mut builder: B, rows: I) -> Result<Arc<Schema>, B::Error>
where
    B: SchemaBuilder<Row>,
    I: IntoIterator<Item = Row>,
{
    for row in rows {
        builder.observe_row(&row)?;
    }
    builder.finish()
}
