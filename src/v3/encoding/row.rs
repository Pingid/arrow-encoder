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
    #[error("source error in column `{column}`: {source}")]
    Source {
        column: String,
        #[source]
        source: SourceErr,
    },
    #[error("coerce error in column `{column}`: {source}")]
    Coerce {
        column: String,
        #[source]
        source: CoerceError,
    },
}

impl<SourceErr> RowError<SourceErr> {
    pub fn source(column: impl Into<String>, source: SourceErr) -> Self {
        Self::Source {
            column: column.into(),
            source,
        }
    }

    pub fn coerce(column: impl Into<String>, source: CoerceError) -> Self {
        Self::Coerce {
            column: column.into(),
            source,
        }
    }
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
            let name = &col.name;

            let raw = row
                .get_raw(i)
                .map_err(|e| RowError::source(name.clone(), e))?;

            col.builder
                .append_raw(policy, raw)
                .map_err(|e| RowError::coerce(name.clone(), e))?;
        }
        Ok(())
    }

    pub fn finish(&mut self) -> impl Iterator<Item = ColumnOutput> {
        self.columns.iter_mut().map(|c| c.builder.finish())
    }
}
