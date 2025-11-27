use std::sync::Arc;

use arrow::array::{
    self, ArrayRef, BooleanArray, Float16Array, Float32Array, Float64Array, Int8Array, Int16Array,
    Int32Array, Int64Array, NullArray, RecordBatch, StringArray, UInt8Array, UInt16Array,
    UInt32Array, UInt64Array,
};
use arrow::buffer::{BooleanBuffer, NullBuffer, OffsetBuffer};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::error::ArrowError;

use super::buffer::{BufferKind, ColumnBuffer};
use crate::v2::BatchEncoder;

pub trait ToArrowArray {
    fn buffer_to_array(field: &Field, buf: ColumnBuffer) -> Result<array::ArrayRef, ArrowError>;
}

pub struct ArrowBackend;

impl ToArrowArray for ArrowBackend {
    fn buffer_to_array(field: &Field, buf: ColumnBuffer) -> Result<ArrayRef, ArrowError> {
        use DataType as DT;

        let ColumnBuffer { kind, validity } = buf;
        let len = validity.len();

        fn make_nulls(validity: Vec<bool>) -> Option<NullBuffer> {
            if validity.iter().all(|&v| v) {
                None
            } else {
                Some(NullBuffer::from(validity))
            }
        }

        let arr: ArrayRef = match (field.data_type(), kind, validity) {
            // Null
            (DT::Null, BufferKind::Null, validity) => {
                debug_assert_eq!(len, validity.len());
                Arc::new(NullArray::new(len))
            }

            // Boolean
            (DT::Boolean, BufferKind::Boolean(values), validity) => {
                debug_assert_eq!(values.len(), len);
                let values: BooleanBuffer = values.into();
                let nulls = make_nulls(validity);
                Arc::new(BooleanArray::new(values, nulls))
            }

            // Signed ints
            (DT::Int8, BufferKind::Int8(values), validity) => {
                debug_assert_eq!(values.len(), len);
                let nulls = make_nulls(validity);
                Arc::new(Int8Array::new(values.into(), nulls))
            }
            (DT::Int16, BufferKind::I16(values), validity) => {
                debug_assert_eq!(values.len(), len);
                let nulls = make_nulls(validity);
                Arc::new(Int16Array::new(values.into(), nulls))
            }
            (DT::Int32, BufferKind::I32(values), validity) => {
                debug_assert_eq!(values.len(), len);
                let nulls = make_nulls(validity);
                Arc::new(Int32Array::new(values.into(), nulls))
            }
            (DT::Int64, BufferKind::I64(values), validity) => {
                debug_assert_eq!(values.len(), len);
                let nulls = make_nulls(validity);
                Arc::new(Int64Array::new(values.into(), nulls))
            }

            // Unsigned ints
            (DT::UInt8, BufferKind::UI8(values), validity) => {
                debug_assert_eq!(values.len(), len);
                let nulls = make_nulls(validity);
                Arc::new(UInt8Array::new(values.into(), nulls))
            }
            (DT::UInt16, BufferKind::UI16(values), validity) => {
                debug_assert_eq!(values.len(), len);
                let nulls = make_nulls(validity);
                Arc::new(UInt16Array::new(values.into(), nulls))
            }
            (DT::UInt32, BufferKind::UI32(values), validity) => {
                debug_assert_eq!(values.len(), len);
                let nulls = make_nulls(validity);
                Arc::new(UInt32Array::new(values.into(), nulls))
            }
            (DT::UInt64, BufferKind::UI64(values), validity) => {
                debug_assert_eq!(values.len(), len);
                let nulls = make_nulls(validity);
                Arc::new(UInt64Array::new(values.into(), nulls))
            }

            // Floats
            (DT::Float16, BufferKind::F16(values), validity) => {
                debug_assert_eq!(values.len(), len);
                let nulls = make_nulls(validity);
                Arc::new(Float16Array::new(values.into(), nulls))
            }
            (DT::Float32, BufferKind::F32(values), validity) => {
                debug_assert_eq!(values.len(), len);
                let nulls = make_nulls(validity);
                Arc::new(Float32Array::new(values.into(), nulls))
            }
            (DT::Float64, BufferKind::F64(values), validity) => {
                debug_assert_eq!(values.len(), len);
                let nulls = make_nulls(validity);
                Arc::new(Float64Array::new(values.into(), nulls))
            }

            // Utf8 strings
            (DT::Utf8, BufferKind::Str { offsets, values }, validity) => {
                debug_assert_eq!(validity.len(), len);
                let nulls = make_nulls(validity);
                let offsets = OffsetBuffer::new(offsets.into());
                Arc::new(StringArray::new(offsets, values.into(), nulls))
            }

            // Fallback
            (dt, kind, _) => {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "Unsupported data type / buffer combination: {:?} with internal buffer kind",
                    dt,
                )));
            }
        };

        Ok(arr)
    }
}

#[derive(Debug)]
pub struct ArrowRecordBatcher {
    schema: Arc<Schema>,
    batch_size: usize,
}

impl ArrowRecordBatcher {
    pub fn new(schema: Arc<Schema>, batch_size: usize) -> Self {
        Self { schema, batch_size }
    }
}

impl BatchEncoder for ArrowRecordBatcher {
    type Error = ArrowError;
    type Batch = RecordBatch;

    fn batch_size(&self) -> usize {
        self.batch_size
    }

    fn encode(&self, cols: Vec<ColumnBuffer>) -> Result<Self::Batch, Self::Error> {
        let mut arrays = Vec::new();
        for col in cols.into_iter().enumerate() {
            arrays.push(ArrowBackend::buffer_to_array(
                &self.schema.field(col.0),
                col.1,
            )?);
        }
        RecordBatch::try_new(self.schema.clone(), arrays)
    }
}
