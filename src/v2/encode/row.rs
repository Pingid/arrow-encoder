use arrow::datatypes::Schema;

use crate::v2::{CastPolicy, ColumnBuffer, ColumnEncoder, EncodeError, RowAccess};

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
