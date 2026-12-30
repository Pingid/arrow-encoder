//! Async [`BatchStream`] adapter over an [`Encoder`].

use futures::Stream;
use futures::ready;
use std::borrow::BorrowMut;
use std::marker::PhantomData;
use std::pin::Pin;
use std::task::{Context, Poll};

use crate::arrow::array::RecordBatch;
use crate::arrow::error::ArrowError;
use crate::encode::Codec;

use super::encoder::{BatchError, Encoder};

impl<C: Codec> Encoder<C>
where
    C::Error: From<ArrowError>,
{
    /// Encode a stream of row results into a stream of batches, ending with a
    /// partial batch if rows are left over.
    ///
    /// The row stream picks the error type: anything the codec's own error
    /// converts into. An error from the row stream itself ends the batches with
    /// [`BatchError::Source`].
    pub fn encode_stream<S, X>(self, rows: S) -> BatchStream<C, S>
    where
        S: Stream<Item = Result<C::Row, X>>,
        X: From<C::Error>,
    {
        BatchStream::new(self, rows, true)
    }

    /// As [`encode_stream`](Self::encode_stream), but keeps the encoder for
    /// more input: only full batches are yielded, and leftover rows stay pending
    /// until the next call or [`flush`](Self::flush).
    pub fn encode_stream_ref<S, X>(&mut self, rows: S) -> BatchStream<C, S, &mut Self>
    where
        S: Stream<Item = Result<C::Row, X>>,
        X: From<C::Error>,
    {
        BatchStream::new(self, rows, false)
    }
}

pin_project_lite::pin_project! {
    /// Stream of batches, from [`Encoder::encode_stream`]. A row error doesn't
    /// end it: keep polling to continue with the next row.
    pub struct BatchStream<C: Codec, S, E = Encoder<C>> {
        encoder: E,
        #[pin]
        rows: S,
        done: bool,
        flush_on_end: bool,
        codec: PhantomData<fn() -> C>,
    }
}

impl<C, S, E> BatchStream<C, S, E>
where
    C: Codec,
    C::Error: From<ArrowError>,
    E: BorrowMut<Encoder<C>>,
{
    fn new(encoder: E, rows: S, flush_on_end: bool) -> Self {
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
}

impl<C, S, E, X> Stream for BatchStream<C, S, E>
where
    C: Codec,
    C::Error: From<ArrowError>,
    S: Stream<Item = Result<C::Row, X>>,
    E: BorrowMut<Encoder<C>>,
    X: From<C::Error>,
{
    type Item = Result<RecordBatch, BatchError<X>>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let mut this = self.project();
        if *this.done {
            return Poll::Ready(None);
        }
        let encoder: &mut Encoder<C> = this.encoder.borrow_mut();

        // NOTE: This loop and `next` in iter.rs implement the same state machine
        // (pull row -> push -> maybe emit -> on None flush+done). Any future
        // edits to the fusing/done logic should touch both.
        while let Some(row) = ready!(this.rows.as_mut().poll_next(cx)) {
            let result = match row {
                Ok(row) => encoder.push(&row).map_err(|e| e.map_source(X::from)),
                Err(e) => Err(BatchError::Source(e)),
            };
            match result {
                Ok(None) => {}
                Ok(Some(batch)) => return Poll::Ready(Some(Ok(batch))),
                Err(e) => {
                    *this.done = !e.is_row();
                    return Poll::Ready(Some(Err(e)));
                }
            }
        }
        *this.done = true;
        Poll::Ready(if *this.flush_on_end {
            encoder.flush().map_err(|e| e.map_source(X::from)).transpose()
        } else {
            None
        })
    }
}
