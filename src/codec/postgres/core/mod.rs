//! PostgreSQL binary wire format → Arrow, with no client dependency. Layered
//! bottom-up: [`decoder`] is the isolated wire layer (pure byte parsing, its
//! own [`WireError`]); a [`PgTypeMapping`] resolves PG types to their default
//! Arrow type for schema derivation. Decoding is driven by the target arrow
//! type in [`PgCodec`]; client adapters (sqlx)
//! only derive the schema and extract per-row wire bytes.

mod codec;
pub mod decoder;
mod mapping;

pub use codec::{PgCodec, PgColumn, PgField, PgRow};
pub use decoder::WireError;
pub use mapping::*;

use crate::arrow::error::ArrowError;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PgErr {
    #[error("Failed to encode column: {0}")]
    Encode(String),
    #[error("Unsupported Postgres type for encoding: {0}")]
    Unsupported(String),
    #[error("Missing column in PgCtx for field: {0}")]
    MissingColumn(String),
    #[error("Failed to decode wire value: {0}")]
    Wire(#[from] WireError),
    #[error("Arrow error: {0}")]
    Arrow(#[from] ArrowError),
}
