use arrow::datatypes::{Field, Schema};

use crate::v2::{AnyBuilder, CastPolicy, CoerceError, ColumnBuffer, RawValue, RowAccess};

#[derive(Debug, thiserror::Error)]
pub enum EncodeError<SourceErr> {
    #[error("source error: {0}")]
    Source(#[from] SourceErr),
    #[error("coerce error: {0}")]
    Coerce(CoerceError),
}

#[derive(Debug)]
pub struct ColumnEncoder<P: CastPolicy> {
    builder: AnyBuilder,
    policy: P,
}

impl<P: CastPolicy> ColumnEncoder<P> {
    pub fn from_field(field: &Field, policy: P) -> Self {
        Self {
            builder: AnyBuilder::from_datatype(field.data_type()).unwrap(),
            policy,
        }
    }

    pub fn append_raw(&mut self, raw: RawValue<'_>) -> Result<(), CoerceError> {
        match &mut self.builder {
            AnyBuilder::Null(b) => {
                b.append_null();
            }
            AnyBuilder::Bool(b) => {
                let v = self.policy.coerce_bool(raw)?;
                b.append(v);
            }
            _ => unimplemented!(),
        }
        Ok(())
    }

    pub fn finish(self) -> ColumnBuffer {
        self.builder.finish()
    }
}

#[derive(Debug)]
pub struct GenericRowEncoder<P>
where P: CastPolicy
{
    columns: Vec<ColumnEncoder<P>>,
}

impl<P> GenericRowEncoder<P>
where P: CastPolicy + Copy
{
    pub fn from_schema(schema: &Schema, policy: P) -> Self {
        Self {
            columns: schema
                .fields()
                .iter()
                .map(|f| ColumnEncoder::from_field(f, policy))
                .collect(),
        }
    }

    pub fn append_row<E, R: RowAccess<Error = E>>(
        &mut self, row: &R,
    ) -> Result<(), EncodeError<E>> {
        for (i, col) in self.columns.iter_mut().enumerate() {
            let raw = row.get_raw(i).map_err(EncodeError::Source)?;
            col.append_raw(raw).map_err(EncodeError::Coerce)?;
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Vec<ColumnBuffer> {
        let old = std::mem::take(&mut self.columns);
        let buffers: Vec<ColumnBuffer> = old.into_iter().map(|c| c.finish()).collect();
        buffers
    }
}
