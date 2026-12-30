//! MySQL values → Arrow, with no client dependency. [`MysqlCodec`] converts
//! values according to the column's arrow type; a [`MysqlTypeMapping`] picks
//! that type when the schema comes from a statement. The library adapters only
//! hand over statements and rows.

mod codec;
mod mapping;
mod value;

pub use codec::MysqlCodec;
pub use mapping::{DefaultMysqlTypeMapping, MysqlType, MysqlTypeMapping, default_arrow_type};
pub use value::{MysqlDate, MysqlDateTime, MysqlRow, MysqlTime, MysqlValue, MysqlValueRef};

use crate::arrow::error::ArrowError;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum MysqlErr {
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
        "no arrow mapping for column '{column}' ({mysql_type:?}): choose a type with a \
         MysqlTypeMapping, or pass your own schema"
    )]
    Unmapped {
        column: String,
        mysql_type: MysqlType,
    },
    #[error("MySQL values can't be encoded as {0}")]
    Unsupported(&'static str),
    #[error("Arrow error: {0}")]
    Arrow(#[from] ArrowError),
}
