//! JSON → Arrow: [`JsonCodec`] encodes `serde_json::Value` rows, reporting
//! failures as [`JsonEncodeError`].

mod codec;
mod error;

pub use codec::{BinaryStrings, DateFormat, JsonCodec, Numeric};
pub use error::JsonEncodeError;

#[cfg(test)]
mod tests;
