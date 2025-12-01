use super::{ColumnOutput, RowEncoder};

pub trait BatchSink {
    type Error;
    type Batch;

    fn size(&self) -> usize;
    fn sink(&self, cols: Vec<ColumnOutput>) -> Result<Self::Batch, Self::Error>;
}

#[derive(Debug, thiserror::Error)]
pub enum RowPipelineError<R: RowEncoder, B: BatchSink> {
    #[error("row encoder error: {0}")]
    RowEncoder(R::Error),
    #[error("batch sink error: {0}")]
    BatchSink(B::Error),
}

pub struct RowPipeline<R, B> {
    row_encoder: R,
    batch_encoder: B,
    rows: usize,
}

impl<R, B> RowPipeline<R, B>
where
    R: RowEncoder,
    B: BatchSink,
{
    pub fn new(row_encoder: R, batch_encoder: B) -> Self {
        Self {
            row_encoder,
            batch_encoder,
            rows: 0,
        }
    }

    pub fn append_row(&mut self, row: &R::Row) -> Result<Option<B::Batch>, RowPipelineError<R, B>> {
        self.row_encoder
            .append(row)
            .map_err(RowPipelineError::RowEncoder)?;
        self.rows += 1;

        if self.rows >= self.batch_encoder.size() {
            let cols = self.row_encoder.finish();
            let batch = self
                .batch_encoder
                .sink(cols)
                .map_err(RowPipelineError::BatchSink)?;
            self.rows = 0;
            Ok(Some(batch))
        } else {
            Ok(None)
        }
    }

    pub fn finish(mut self) -> Result<Option<B::Batch>, RowPipelineError<R, B>> {
        if self.rows == 0 {
            return Ok(None);
        }

        let cols = self.row_encoder.finish();
        self.batch_encoder
            .sink(cols)
            .map_err(RowPipelineError::BatchSink)
            .map(Some)
    }
}
