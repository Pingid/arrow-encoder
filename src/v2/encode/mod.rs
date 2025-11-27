use super::ColumnBuffer;

mod batch;
mod coerce;
mod encoder;
mod value;
pub use batch::*;
pub use coerce::*;
pub use encoder::*;
pub use value::*;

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

// #[derive(Debug, thiserror::Error)]
// pub enum EncodeError<SourceErr> {
//     #[error("source error: {0}")]
//     Source(#[from] SourceErr),
//     #[error("type mismatch: expected {0}, found {1}")]
//     TypeMismatch(String, String),
// }

// impl<SourceErr> EncodeError<SourceErr> {
//     pub fn mismatch(expected: impl Into<String>, found: &RawValue<'_>) -> Self {
//         Self::TypeMismatch(expected.into(), format!("{:?}", found))
//     }
// }

// pub trait RowAccess {
//     type Error;

//     fn get_raw(&self, idx: usize) -> Result<RawValue<'_>, Self::Error>;
// }

// pub trait RowEncoder {
//     type Error;
//     type Row;

//     fn append(&mut self, row: &Self::Row) -> Result<(), Self::Error>;
//     fn finnish(&mut self) -> Vec<ColumnBuffer>;
// }

// pub trait BatchEncoder {
//     type Error;
//     type Batch;

//     fn batch_size(&self) -> usize;
//     fn encode(&self, cols: Vec<ColumnBuffer>) -> Result<Self::Batch, Self::Error>;
// }

// #[derive(Debug, thiserror::Error)]
// pub enum BatchEncodeError<R: RowEncoder, B: BatchEncoder> {
//     #[error("row encoder error: {0}")]
//     RowEncoder(R::Error),
//     #[error("batch encoder error: {0}")]
//     BatchEncoder(B::Error),
// }

// pub struct BatchEncode<R, B> {
//     row_encoder: R,
//     batch_encoder: B,
//     rows: usize,
// }

// impl<R, B> BatchEncode<R, B>
// where
//     R: RowEncoder,
//     B: BatchEncoder,
// {
//     /// Construct from an existing set of column encoders.
//     pub fn new(row_encoder: R, batch_encoder: B) -> Self {
//         Self {
//             row_encoder,
//             batch_encoder,
//             rows: 0,
//         }
//     }

//     pub fn append_row(&mut self, row: &R::Row) -> Result<Option<B::Batch>, BatchEncodeError<R, B>> {
//         self.row_encoder
//             .append(row)
//             .map_err(BatchEncodeError::RowEncoder)?;
//         self.rows += 1;
//         if self.rows >= self.batch_encoder.batch_size() {
//             let batch = self
//                 .batch_encoder
//                 .encode(self.row_encoder.finnish())
//                 .map_err(BatchEncodeError::BatchEncoder)?;
//             self.rows = 0;
//             Ok(Some(batch))
//         } else {
//             Ok(None)
//         }
//     }

//     pub fn finish(mut self) -> Result<Option<B::Batch>, BatchEncodeError<R, B>> {
//         if self.rows == 0 {
//             return Ok(None);
//         }
//         self.batch_encoder
//             .encode(self.row_encoder.finnish())
//             .map_err(BatchEncodeError::BatchEncoder)
//             .map(Some)
//     }
// }
