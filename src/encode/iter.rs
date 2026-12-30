//! Iterator adapters over an [`Encoder`]: [`BatchIter`] (a `RecordBatch`
//! iterator) and [`ArrowBatchIter`] (the `RecordBatchReader` bridge).

use std::borrow::{Borrow, BorrowMut};
use std::marker::PhantomData;

use crate::arrow::array::RecordBatch;
use crate::arrow::datatypes::SchemaRef;
use crate::arrow::error::ArrowError;
use crate::arrow::record_batch::RecordBatchReader;
use crate::encode::Codec;

use super::encoder::{BatchError, Encoder};

impl<C: Codec> Encoder<C>
where
    C::Error: From<ArrowError>,
{
    /// Encode `rows` (owned or borrowed) into an iterator of batches, ending
    /// with a partial batch if rows are left over.
    pub fn encode<I>(self, rows: I) -> BatchIter<C, I::IntoIter>
    where
        I: IntoIterator,
        I::Item: Borrow<C::Row>,
    {
        BatchIter::new(self, rows.into_iter(), true)
    }

    /// As [`encode`](Self::encode), but keeps the encoder for more input: only
    /// full batches are yielded, and leftover rows stay pending until the next
    /// call or [`flush`](Self::flush).
    pub fn encode_ref<I>(&mut self, rows: I) -> BatchIter<C, I::IntoIter, &mut Self>
    where
        I: IntoIterator,
        I::Item: Borrow<C::Row>,
    {
        BatchIter::new(self, rows.into_iter(), false)
    }
}

/// Iterator of batches, from [`Encoder::encode`]. A row error doesn't end it:
/// keep iterating to continue with the next row.
pub struct BatchIter<C: Codec, I, E = Encoder<C>> {
    encoder: E,
    rows: I,
    /// Fused by fatal errors only; row errors leave the adapter usable.
    done: bool,
    flush_on_end: bool,
    codec: PhantomData<fn() -> C>,
}

impl<C, I, E> BatchIter<C, I, E>
where
    C: Codec,
    C::Error: From<ArrowError>,
    E: BorrowMut<Encoder<C>>,
{
    fn new(encoder: E, rows: I, flush_on_end: bool) -> Self {
        Self {
            encoder,
            rows,
            done: false,
            flush_on_end,
            codec: PhantomData,
        }
    }

    /// Rows dropped so far under [`OnRowError::Skip`](super::OnRowError::Skip).
    pub fn skipped(&self) -> u64 {
        self.encoder.borrow().skipped()
    }

    /// Adapt to arrow's [`RecordBatchReader`], which most arrow writers accept.
    pub fn into_reader(self) -> ArrowBatchIter<C, I, E> {
        ArrowBatchIter { iter: self }
    }
}

// NOTE: This loop and `poll_next` in stream.rs implement the same state machine
// (pull row -> push -> maybe emit -> on None flush+done). Any future edits to
// the fusing/done logic should touch both.
impl<C, I, E> Iterator for BatchIter<C, I, E>
where
    C: Codec,
    C::Error: From<ArrowError>,
    I: Iterator,
    I::Item: Borrow<C::Row>,
    E: BorrowMut<Encoder<C>>,
{
    type Item = Result<RecordBatch, BatchError<C::Error>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let encoder: &mut Encoder<C> = self.encoder.borrow_mut();
        for row in self.rows.by_ref() {
            match encoder.push(row.borrow()) {
                Ok(None) => {}
                Ok(Some(batch)) => return Some(Ok(batch)),
                Err(e) => {
                    self.done = !e.is_row();
                    return Some(Err(e));
                }
            }
        }
        self.done = true;
        if self.flush_on_end {
            encoder.flush().transpose()
        } else {
            None
        }
    }
}

/// A [`RecordBatchReader`] over a [`BatchIter`], from
/// [`BatchIter::into_reader`].
pub struct ArrowBatchIter<C: Codec, I, E = Encoder<C>> {
    iter: BatchIter<C, I, E>,
}

impl<C, I, E> Iterator for ArrowBatchIter<C, I, E>
where
    C: Codec,
    C::Error: From<ArrowError> + std::error::Error + Send + Sync + 'static,
    I: Iterator,
    I::Item: Borrow<C::Row>,
    E: BorrowMut<Encoder<C>>,
{
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.iter
            .next()
            .map(|result| result.map_err(|e| ArrowError::ExternalError(Box::new(e))))
    }
}

impl<C, I, E> RecordBatchReader for ArrowBatchIter<C, I, E>
where
    C: Codec,
    C::Error: From<ArrowError> + std::error::Error + Send + Sync + 'static,
    I: Iterator,
    I::Item: Borrow<C::Row>,
    E: BorrowMut<Encoder<C>>,
{
    fn schema(&self) -> SchemaRef {
        self.iter.encoder.borrow().schema().clone()
    }
}
