//! Row → arrow column encoding built around a stateless [`Codec`] visitor whose
//! per-column dispatch is resolved once at build time.
//!
//! - [`Encoder`] — the entry point: a codec plus a schema, turning rows into
//!   batches.
//! - [`Codec`] — the trait a source (JSON, postgres, …) implements, split into
//!   a *selection* axis ([`Codec::locate`]) and a *coercion* axis
//!   (`coerce_<type>`).
//! - [`Ctx`] — the column a codec puts its value in.
//! - [`Prepared`] — a database statement an encoder can take its schema from.
//! - [`Fallback`] — two codecs combined: the second fills what the first defers.
//!
//! The built-in sources live in [`codec`](crate::codec).

mod batcher;
mod codec;
mod combinator;
mod ctx;
mod encoder;
mod iter;
mod prepared;
#[cfg(feature = "async")]
mod stream;

#[cfg(all(test, any(feature = "json", feature = "postgres-core")))]
pub(crate) use batcher::Batcher;
pub use codec::Codec;
pub use combinator::Fallback;
pub use ctx::{Coerced, Ctx};
pub use encoder::{BatchError, Encoder, OnRowError};
pub use iter::{ArrowBatchIter, BatchIter};
pub use prepared::{Prepared, PreparedWith};
#[cfg(feature = "async")]
pub use stream::BatchStream;

#[cfg(all(test, feature = "json"))]
mod tests;
