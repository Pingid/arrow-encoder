//! SQLite values → Arrow, with no client dependency. [`SqliteCodec`] converts
//! values according to the column's arrow type; a [`SqliteTypeMapping`] picks
//! that type when the schema comes from a statement. The library adapters only
//! hand over statements and rows.

mod codec;
mod mapping;

pub use codec::{SqliteCodec, SqliteRow, SqliteValue, SqliteValueRef};
pub use mapping::{DefaultSqliteTypeMapping, SqliteTypeMapping, default_arrow_type};

use crate::arrow::error::ArrowError;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SqliteErr {
    /// SQLite columns can hold any type of value, whatever they are declared as.
    #[error("expected a {expected} value, found {found}")]
    UnexpectedType {
        expected: &'static str,
        found: &'static str,
    },
    /// The right type of value, but malformed, out of range, or not exactly
    /// representable.
    #[error("invalid {expected} value: {value}")]
    InvalidValue { expected: &'static str, value: String },
    #[error("text is not valid UTF-8: {0}")]
    Utf8(#[from] std::str::Utf8Error),
    #[error(
        "no arrow mapping for column '{column}' ({}): choose a type with a \
         SqliteTypeMapping, or pass your own schema",
        .decl_type.as_deref().map_or("no declared type".into(), |t| format!("declared as {t}"))
    )]
    Unmapped {
        column: String,
        decl_type: Option<String>,
    },
    #[error("SQLite values can't be encoded as {0}")]
    Unsupported(&'static str),
    #[error("Arrow error: {0}")]
    Arrow(#[from] ArrowError),
}
