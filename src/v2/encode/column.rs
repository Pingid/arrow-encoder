use arrow::datatypes::Field;

use crate::v2::{CastPolicy, CoerceError, ColumnBuffer, ColumnBuilder, RawValue};

#[derive(Debug)]
pub struct ColumnEncoder<P: CastPolicy> {
    builder: ColumnBuilder,
    policy: P,
}

impl<P: CastPolicy> ColumnEncoder<P> {
    pub fn from_field(field: &Field, policy: P) -> Self {
        Self {
            builder: ColumnBuilder::from_datatype(field.data_type()).unwrap(),
            policy,
        }
    }

    pub fn append_raw(&mut self, raw: RawValue<'_>) -> Result<(), CoerceError> {
        use ColumnBuilder::*;
        match &mut self.builder {
            Null(b) => {
                b.append_null();
            }
            Bool(b) => {
                b.append(self.policy.coerce_bool(raw)?);
            }
            Int8(b) => {
                b.append(self.policy.coerce_i8(raw)?);
            }
            Int16(b) => {
                b.append(self.policy.coerce_i16(raw)?);
            }
            Int32(b) => {
                b.append(self.policy.coerce_i32(raw)?);
            }
            Int64(b) => {
                b.append(self.policy.coerce_i64(raw)?);
            }
            UInt8(b) => {
                b.append(self.policy.coerce_u8(raw)?);
            }
            UInt16(b) => {
                b.append(self.policy.coerce_u16(raw)?);
            }
            UInt32(b) => {
                b.append(self.policy.coerce_u32(raw)?);
            }
            UInt64(b) => {
                b.append(self.policy.coerce_u64(raw)?);
            }
            Float16(b) => {
                b.append(self.policy.coerce_f32(raw)?.map(|v| half::f16::from_f32(v)));
            }
            Float32(b) => {
                b.append(self.policy.coerce_f32(raw)?);
            }
            Float64(b) => {
                b.append(self.policy.coerce_f64(raw)?);
            }
            Utf8(b) => {
                b.append(self.policy.coerce_str(raw)?.map(|s| s.to_string()));
            }
            _ => unimplemented!(),
        }
        Ok(())
    }

    pub fn finish(self) -> ColumnBuffer {
        self.builder.finish()
    }
}
