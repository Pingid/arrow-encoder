use crate::v2::{BatchEncoder, RowEncoder};

#[derive(Debug, thiserror::Error)]
pub enum BatchEncodeError<R: RowEncoder, B: BatchEncoder> {
    #[error("row encoder error: {0}")]
    RowEncoder(R::Error),
    #[error("batch encoder error: {0}")]
    BatchEncoder(B::Error),
}

pub struct BatchEncode<R, B> {
    row_encoder: R,
    batch_encoder: B,
    rows: usize,
}

impl<R, B> BatchEncode<R, B>
where
    R: RowEncoder,
    B: BatchEncoder,
{
    pub fn new(row_encoder: R, batch_encoder: B) -> Self {
        Self {
            row_encoder,
            batch_encoder,
            rows: 0,
        }
    }

    pub fn append_row(&mut self, row: &R::Row) -> Result<Option<B::Batch>, BatchEncodeError<R, B>> {
        self.row_encoder
            .append(row)
            .map_err(BatchEncodeError::RowEncoder)?;
        self.rows += 1;

        if self.rows >= self.batch_encoder.batch_size() {
            let cols = self.row_encoder.finish();
            let batch = self
                .batch_encoder
                .encode(cols)
                .map_err(BatchEncodeError::BatchEncoder)?;
            self.rows = 0;
            Ok(Some(batch))
        } else {
            Ok(None)
        }
    }

    pub fn finish(mut self) -> Result<Option<B::Batch>, BatchEncodeError<R, B>> {
        if self.rows == 0 {
            return Ok(None);
        }

        let cols = self.row_encoder.finish();
        self.batch_encoder
            .encode(cols)
            .map_err(BatchEncodeError::BatchEncoder)
            .map(Some)
    }
}
