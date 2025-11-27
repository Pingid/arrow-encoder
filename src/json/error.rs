use std::sync::Arc;

use arrow::datatypes::Field;
use arrow::error::ArrowError;
use serde_json::Value as Json;

use crate::core::EncodeBuilderError;

/// Errors for JSON encoding + schema inference.
#[derive(Debug, thiserror::Error)]
pub enum JsonEncodeError {
    #[error("{kind:?} for field {field}: expected {expected}, found {found}")]
    Data {
        field: String,
        expected: String,
        found: Json,
        path: Vec<String>,
        kind: DataErrorKind,
    },
    #[error("Failed to encode RecordBatch: {0}")]
    ArrowError(#[from] ArrowError),
    #[error("Failed to create EncodeBuilder: {0}")]
    EncodeBuilderError(#[from] EncodeBuilderError),
}

#[derive(Debug, PartialEq, Eq)]
pub enum DataErrorKind {
    TypeMismatch,
    Conversion,
    OutOfBounds,
    NullNotAllowed,
    InvalidDate,
    InvalidTime,
    InvalidDuration,
    Serialize,
}

pub struct ErrorContext<'a> {
    field: Arc<Field>,
    value: &'a Json,
    path: Vec<String>,
}

impl ErrorContext<'_> {
    pub fn next<'a>(
        &self, key: impl Into<String>, field: &Arc<Field>, value: &'a Json,
    ) -> ErrorContext<'a> {
        let mut path = self.path.clone();
        path.push(key.into());
        ErrorContext {
            field: field.clone(),
            value,
            path,
        }
    }
}

impl<'a> ErrorContext<'a> {
    pub fn new(field: &Arc<Field>, row: &'a Json) -> Self {
        Self {
            field: field.clone(),
            value: row,
            path: vec![],
        }
    }

    #[track_caller]
    pub fn data(&self, kind: DataErrorKind, expected: impl Into<String>) -> JsonEncodeError {
        #[cfg(test)]
        Self::print_loc();

        JsonEncodeError::Data {
            field: self.field.name().to_string(),
            expected: expected.into(),
            found: self.value.clone(),
            path: self.path.clone(),
            kind,
        }
    }

    /// Prints caller line number and file name and backtrace
    #[track_caller]
    #[cfg(test)]
    fn print_loc() {
        let loc = std::panic::Location::caller();
        eprintln!("Error at {}:{}:{}", loc.file(), loc.line(), loc.column());
    }
}
