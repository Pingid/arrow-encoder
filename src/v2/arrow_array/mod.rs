use std::sync::Arc;

use arrow::array::{self, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::error::ArrowError;

use super::CastPolicy;
use super::buffer::{BufferKind, ColumnBuffer};
use crate::v2::BatchEncoder;

pub trait ToArrowArray {
    fn buffer_to_array<P: CastPolicy>(
        policy: &P, field: &Field, buf: ColumnBuffer,
    ) -> Result<array::ArrayRef, ArrowError>;
}

pub struct Arrow56Backend;
impl ToArrowArray for Arrow56Backend {
    fn buffer_to_array<P: CastPolicy>(
        policy: &P, field: &Field, buf: ColumnBuffer,
    ) -> Result<array::ArrayRef, ArrowError> {
        use {BufferKind as BK, DataType as DT};

        match (field.data_type(), buf.kind) {
            (DT::Null, BK::Null) => Ok(Arc::new(array::NullArray::new(buf.validity.len()))),
            // (DT::Boolean, BK::Bool(values)) => {
            //     Ok(Arc::new(BooleanArray::new(values, buf.validity)))
            // }
            _ => Err(ArrowError::InvalidArgumentError(
                "Unsupported data type".to_string(),
            )),
        }
    }
}

#[derive(Debug)]
pub struct ArrowRecordBatcher<P: CastPolicy> {
    schema: Arc<Schema>,
    batch_size: usize,
    policy: P,
}

impl<P: CastPolicy> ArrowRecordBatcher<P> {
    pub fn new(schema: Arc<Schema>, policy: P, batch_size: usize) -> Self {
        Self {
            schema,
            batch_size,
            policy,
        }
    }
}

impl<P: CastPolicy> BatchEncoder for ArrowRecordBatcher<P> {
    type Error = ArrowError;
    type Batch = RecordBatch;

    fn batch_size(&self) -> usize {
        self.batch_size
    }

    fn encode(&self, cols: Vec<ColumnBuffer>) -> Result<Self::Batch, Self::Error> {
        let mut arrays = Vec::new();
        for col in cols.into_iter().enumerate() {
            arrays.push(Arrow56Backend::buffer_to_array(
                &self.policy,
                &self.schema.field(col.0),
                col.1,
            )?);
        }
        RecordBatch::try_new(self.schema.clone(), arrays)
    }
}
