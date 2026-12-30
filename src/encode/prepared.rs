//! Encoders whose schema comes from a prepared statement.

use crate::arrow::datatypes::Schema;
use crate::arrow::error::ArrowError;
use crate::encode::{Codec, Encoder};

/// A prepared statement that knows its result columns. Implemented for the
/// statements of the supported database libraries.
pub trait Prepared {
    /// The codec that reads this database's values.
    type Codec: Codec + Default;
    type Error: From<ArrowError>;

    /// The schema of the results, under the default type mapping. Errors if a
    /// column's type has no mapping.
    fn schema(&self) -> Result<Schema, Self::Error>;
}

/// A [`Prepared`] statement that accepts `M` as its type mapping.
pub trait PreparedWith<M>: Prepared {
    /// As [`schema`](Prepared::schema), with a custom type mapping.
    fn schema_with(&self, mapping: &M) -> Result<Schema, Self::Error>;
}

// Generic over the codec, rather than one method per database: with several
// databases enabled, `Encoder::from_stmt` would otherwise be ambiguous.
impl<C: Codec + Default> Encoder<C>
where
    C::Error: From<ArrowError>,
{
    /// An encoder for a prepared statement's columns, with the default type
    /// mapping. Errors if a column's type has no mapping.
    pub fn from_stmt<S: Prepared<Codec = C>>(stmt: &S) -> Result<Self, S::Error> {
        Ok(Self::new(C::default(), &stmt.schema()?)?)
    }

    /// As [`from_stmt`](Self::from_stmt), with a custom type mapping.
    pub fn from_stmt_with<M, S>(mapping: &M, stmt: &S) -> Result<Self, S::Error>
    where
        S: PreparedWith<M, Codec = C>,
    {
        Ok(Self::new(C::default(), &stmt.schema_with(mapping)?)?)
    }
}
