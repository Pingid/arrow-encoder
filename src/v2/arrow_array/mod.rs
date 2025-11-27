use std::sync::Arc;

use arrow::array;
use arrow::datatypes::{DataType, Field};
use arrow::error::ArrowError;

use super::buffer::{BufferKind, ColumnBuffer};

pub trait ToArrowArray {
    fn buffer_to_array(field: &Field, buf: ColumnBuffer) -> Result<array::ArrayRef, ArrowError>;
}

pub struct Arrow56Backend;
impl ToArrowArray for Arrow56Backend {
    fn buffer_to_array(field: &Field, buf: ColumnBuffer) -> Result<array::ArrayRef, ArrowError> {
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
