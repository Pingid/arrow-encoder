use super::{CoerceError, CoercePolicy, Column, ColumnOutput, SourceValue};

pub trait RowAccess {
    type Error;
    fn get_raw(&self, idx: usize) -> Result<SourceValue<'_>, Self::Error>;
}

pub trait RowEncoder {
    type Error;
    type Row;

    fn append(&mut self, row: &Self::Row) -> Result<(), Self::Error>;
    fn finish(&mut self) -> Vec<ColumnOutput>;
}

#[derive(Debug, thiserror::Error)]
pub enum RowError<SourceErr> {
    #[error("source error: {0}")]
    Source(#[from] SourceErr),
    #[error("coerce error: {0}")]
    Coerce(CoerceError),
}

#[derive(Debug)]
pub struct GenericRowEncoder {
    pub columns: Vec<Column>,
}

impl GenericRowEncoder {
    pub fn new(columns: Vec<Column>) -> Self {
        Self { columns }
    }

    pub fn append_row<E, R: RowAccess<Error = E>, P: CoercePolicy>(
        &mut self, policy: &P, row: &R,
    ) -> Result<(), RowError<E>> {
        for (i, col) in self.columns.iter_mut().enumerate() {
            let raw = row.get_raw(i).map_err(RowError::Source)?;
            col.builder
                .append_raw(policy, raw)
                .map_err(RowError::Coerce)?;
        }
        Ok(())
    }

    pub fn finish(&mut self) -> impl Iterator<Item = ColumnOutput> {
        self.columns.iter_mut().map(|c| c.builder.finish())
    }
}
