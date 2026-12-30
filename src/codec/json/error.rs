use serde_json::Value;

use crate::arrow::{datatypes::DataType, error::ArrowError};

/// Errors from JSON encoding. Values carry no column name — the encoder wraps
/// every per-row failure in `BatchError::Row { column, row, .. }`; only nested
/// struct/map children add their own key context via [`Self::Key`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum JsonEncodeError {
    #[error("field is not nullable but the value is null")]
    UnexpectedNull,
    #[error("expected a {expected} value, found {found}")]
    UnexpectedType {
        expected: &'static str,
        found: Value,
    },
    #[error("unsupported data type: {0}")]
    UnsupportedType(DataType),
    #[error("in key '{key}': {source}")]
    Key {
        key: Box<str>,
        #[source]
        source: Box<JsonEncodeError>,
    },
    #[error(transparent)]
    Arrow(#[from] ArrowError),
    #[error("failed to serialize value: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("invalid date value: {0}")]
    InvalidDate(String),
    #[error("invalid binary value: {0}")]
    InvalidBinary(String),
    #[error("invalid timestamp value: {0}")]
    InvalidTimestamp(String),
    #[error("invalid time value: {0}")]
    InvalidTime(String),
    #[error("invalid duration value: {0}")]
    InvalidDuration(String),
    #[error("invalid interval value: {0}")]
    InvalidInterval(String),
    #[error("invalid decimal value: {0}")]
    InvalidDecimal(ArrowError),
}

/// A value whose JSON shape doesn't fit the target type.
pub(crate) fn unexpected(expected: &'static str, found: &Value) -> JsonEncodeError {
    JsonEncodeError::UnexpectedType {
        expected,
        found: found.clone(),
    }
}

/// Adds struct/map key context to a child error.
pub(crate) fn in_key(key: &str, source: JsonEncodeError) -> JsonEncodeError {
    JsonEncodeError::Key {
        key: key.into(),
        source: Box::new(source),
    }
}
