use super::ColumnBuffer;

mod batch;
mod coerce;
mod column;
mod row;
mod value;
pub use batch::*;
pub use coerce::*;
pub use column::*;
pub use row::*;
pub use value::*;

#[derive(Debug, thiserror::Error)]
pub enum EncodeError<SourceErr> {
    #[error("source error: {0}")]
    Source(#[from] SourceErr),
    #[error("coerce error: {0}")]
    Coerce(CoerceError),
}

pub trait RowAccess {
    type Error;
    fn get_raw(&self, idx: usize) -> Result<RawValue<'_>, Self::Error>;
}

pub trait RowEncoder {
    type Error;
    type Row;

    fn append(&mut self, row: &Self::Row) -> Result<(), Self::Error>;
    fn finish(&mut self) -> Vec<ColumnBuffer>;
}

pub trait BatchEncoder {
    type Error;
    type Batch;

    fn batch_size(&self) -> usize;
    fn encode(&self, cols: Vec<ColumnBuffer>) -> Result<Self::Batch, Self::Error>;
}
