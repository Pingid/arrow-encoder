use std::sync::Arc;

use arrow::array::{
    self, Array, ArrayRef, BinaryArray, BooleanArray, Date32Array, Date64Array,
    DurationMicrosecondArray, DurationMillisecondArray, DurationNanosecondArray,
    DurationSecondArray, Float16Array, Float32Array, Float64Array, Int8Array, Int16Array,
    Int32Array, Int64Array, NullArray, RecordBatch, StringArray, Time32MillisecondArray,
    Time32SecondArray, Time64MicrosecondArray, Time64NanosecondArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow::buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::{ArrowNativeType, DataType, Field, Schema, TimeUnit};
use arrow::error::ArrowError;

use super::{BatchEncoder, BufferKind, ColumnBuffer, TimestampNano};

pub trait ToArrowArray {
    fn buffer_to_array(field: &Field, buf: ColumnBuffer) -> Result<array::ArrayRef, ArrowError>;
}

pub struct ArrowBackend;

impl ToArrowArray for ArrowBackend {
    fn buffer_to_array(field: &Field, buf: ColumnBuffer) -> Result<ArrayRef, ArrowError> {
        use {BufferKind as BK, DataType as DT};

        let ColumnBuffer { kind, validity } = buf;

        fn make_nulls(validity: Vec<bool>) -> Option<NullBuffer> {
            if validity.iter().all(|&v| v) {
                None
            } else {
                Some(NullBuffer::from(validity))
            }
        }

        // fn make_2<R: Array, A, B: From<Vec<A>>>(
        //     f: impl FnOnce(B, Option<NullBuffer>) -> R, values: Vec<A>, validity: Vec<bool>,
        // ) -> Arc<R> {
        //     Arc::new(f(values.into(), make_nulls(validity)))
        // }

        fn scalar<R: Array, I: IntoIterator<Item = A>, A: Into<B>, B: ArrowNativeType>(
            f: impl FnOnce(ScalarBuffer<B>, Option<NullBuffer>) -> R, values: I,
            validity: Vec<bool>,
        ) -> Arc<R> {
            let v: ScalarBuffer<B> = values.into_iter().map(|v| v.into()).collect();
            Arc::new(f(v, make_nulls(validity)))
        }

        let arr: ArrayRef = match (field.data_type(), kind) {
            // Null
            (DT::Null, BK::Null) => Arc::new(NullArray::new(validity.len())),

            // Boolean
            (DT::Boolean, BK::Boolean(v)) => {
                Arc::new(BooleanArray::new(v.into(), make_nulls(validity)))
            }

            // Signed ints
            (DT::Int8, BK::Int8(v)) => scalar(Int8Array::new, v, validity),
            (DT::Int16, BK::Int16(v)) => scalar(Int16Array::new, v, validity),
            (DT::Int32, BK::Int32(v)) => scalar(Int32Array::new, v, validity),
            (DT::Int64, BK::Int64(v)) => scalar(Int64Array::new, v, validity),

            // Unsigned ints
            (DT::UInt8, BK::UInt8(v)) => scalar(UInt8Array::new, v, validity),
            (DT::UInt16, BK::UInt16(v)) => scalar(UInt16Array::new, v, validity),
            (DT::UInt32, BK::UInt32(v)) => scalar(UInt32Array::new, v, validity),
            (DT::UInt64, BK::UInt64(v)) => scalar(UInt64Array::new, v, validity),

            // Floats
            (DT::Float16, BK::Float32(v)) => scalar(Float16Array::new, to_f16(v), validity),
            (DT::Float32, BK::Float32(v)) => scalar(Float32Array::new, v, validity),
            (DT::Float64, BK::Float64(v)) => scalar(Float64Array::new, v, validity),

            // Timestamps
            (DT::Timestamp(unit, _tz), BK::Timestamp(v)) => {
                let v = from_nanos(unit, v);
                match unit {
                    TimeUnit::Second => scalar(TimestampSecondArray::new, v, validity),
                    TimeUnit::Millisecond => scalar(TimestampMillisecondArray::new, v, validity),
                    TimeUnit::Microsecond => scalar(TimestampMicrosecondArray::new, v, validity),
                    TimeUnit::Nanosecond => scalar(TimestampNanosecondArray::new, v, validity),
                }
            }

            // Date types
            (DT::Date32, BK::Timestamp(v)) => {
                let v = v.into_iter().map(|v| v.to_date32());
                scalar(Date32Array::new, v, validity)
            }
            (DT::Date64, BK::Timestamp(v)) => {
                let v = v.into_iter().map(|v| v.to_date64());
                scalar(Date64Array::new, v, validity)
            }

            // Time types
            (DT::Time32(TimeUnit::Second), BK::Timestamp(v)) => {
                let v = v.into_iter().map(|v| v.to_time32_s());
                scalar(Time32SecondArray::new, v, validity)
            }
            (DT::Time32(TimeUnit::Millisecond), BK::Timestamp(v)) => {
                let v = v.into_iter().map(|v| v.to_time32_ms());
                scalar(Time32MillisecondArray::new, v, validity)
            }
            (DT::Time64(TimeUnit::Microsecond), BK::Timestamp(v)) => {
                let v = v.into_iter().map(|v| v.to_time64_ms());
                scalar(Time64MicrosecondArray::new, v, validity)
            }
            (DT::Time64(TimeUnit::Nanosecond), BK::Timestamp(v)) => {
                let v = v.into_iter().map(|v| v.to_time64_ns());
                scalar(Time64NanosecondArray::new, v, validity)
            }

            // Duration
            (DT::Duration(TimeUnit::Second), BK::Duration(v)) => {
                let v = v.into_iter().map(|v| v.as_secs());
                scalar(DurationSecondArray::new, v, validity)
            }
            (DT::Duration(TimeUnit::Millisecond), BK::Duration(v)) => {
                let v = v.into_iter().map(|v| v.as_millis());
                scalar(DurationMillisecondArray::new, v, validity)
            }
            (DT::Duration(TimeUnit::Microsecond), BK::Duration(v)) => {
                let v = v.into_iter().map(|v| v.as_micros());
                scalar(DurationMicrosecondArray::new, v, validity)
            }
            (DT::Duration(TimeUnit::Nanosecond), BK::Duration(v)) => {
                let v = v.into_iter().map(|v| v.as_nanos());
                scalar(DurationNanosecondArray::new, v, validity)
            }

            // Interval
            // DT::Interval(IntervalUnit::YearMonth)
            // DT::Interval(IntervalUnit::DayTime)
            // DT::Interval(IntervalUnit::MonthDayNano)
            (DT::Binary, BK::Slice { offsets, values }) => {
                let nulls = make_nulls(validity);
                let offsets = OffsetBuffer::new(offsets.into());
                Arc::new(BinaryArray::new(offsets, values.into(), nulls))
            }
            // DT::FixedSizeBinary
            // DT::LargeBinary
            // DT::BinaryView

            // Utf8 strings
            (DT::Utf8, BK::Slice { offsets, values }) => {
                let nulls = make_nulls(validity);
                let offsets = OffsetBuffer::new(offsets.into());
                Arc::new(StringArray::new(offsets, values.into(), nulls))
            }
            // DT::LargeUtf8
            // DT::Utf8View

            // List
            // (DT::List(field), BK::List(v)) => {
            //     // let v = v.into_iter().map(|v| v.into());
            //     // scalar(ListArray::new, v, validity)
            // }

            // Fallback
            (dt, kind) => {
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

/// ---------------- Utility functions ----------------
fn map<A, B>(f: impl Fn(A) -> B, v: impl IntoIterator<Item = A>) -> Vec<B> {
    v.into_iter().map(f).collect()
}

fn to_f16(v: impl IntoIterator<Item = f32>) -> Vec<half::f16> {
    v.into_iter().map(|v| half::f16::from_f32(v)).collect()
}

fn from_nanos(unit: &TimeUnit, v: impl IntoIterator<Item = TimestampNano>) -> Vec<i64> {
    match unit {
        TimeUnit::Second => v.into_iter().map(|v| v.as_secs()).collect(),
        TimeUnit::Millisecond => v.into_iter().map(|v| v.as_millis()).collect(),
        TimeUnit::Microsecond => v.into_iter().map(|v| v.as_micros()).collect(),
        TimeUnit::Nanosecond => v.into_iter().map(|v| v.as_nanos()).collect(),
    }
}
