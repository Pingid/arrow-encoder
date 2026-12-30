//! SQLite → Arrow. [`core`] converts SQLite values without a client; [`rusqlite`]
//! and [`sqlx`] run it on those libraries' queries. For any other library, build
//! a [`SqliteRow`] per row and use [`Encoder::encode`](crate::Encoder::encode).

pub mod core;
#[cfg(feature = "sqlite-rusqlite")]
pub mod rusqlite;
#[cfg(feature = "sqlite-sqlx")]
pub mod sqlx;

pub use self::core::{
    DefaultSqliteTypeMapping, SqliteCodec, SqliteErr, SqliteRow, SqliteTypeMapping, SqliteValue,
    SqliteValueRef,
};

/// An error from a query's rows: from the database library, or from encoding.
#[cfg(any(feature = "sqlite-rusqlite", feature = "sqlite-sqlx"))]
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SqliteEncodeError {
    #[error(transparent)]
    SqliteErr(#[from] SqliteErr),
    #[cfg(feature = "sqlite-rusqlite")]
    #[error("rusqlite error: {0}")]
    Rusqlite(#[from] ::rusqlite::Error),
    #[cfg(feature = "sqlite-sqlx")]
    #[error("SQLx error: {0}")]
    Sqlx(#[from] ::sqlx::Error),
    #[error(transparent)]
    Arrow(#[from] crate::arrow::error::ArrowError),
}

/// The schema for result columns given as (name, declared type) pairs. Every
/// column is nullable: SQLite doesn't report otherwise.
#[cfg(any(feature = "sqlite-rusqlite", feature = "sqlite-sqlx"))]
fn schema_from_columns<'a, M: SqliteTypeMapping>(
    mapping: &M,
    columns: impl Iterator<Item = (&'a str, Option<&'a str>)>,
) -> Result<crate::arrow::datatypes::Schema, SqliteEncodeError> {
    use crate::arrow::datatypes::{Field, Schema};

    let fields = columns
        .map(|(name, decl_type)| {
            let data_type = mapping.resolve(name, decl_type).ok_or_else(|| SqliteErr::Unmapped {
                column: name.into(),
                decl_type: decl_type.map(Into::into),
            })?;
            Ok(Field::new(name, data_type, true))
        })
        .collect::<Result<Vec<_>, SqliteErr>>()?;
    Ok(Schema::new(fields))
}

#[cfg(test)]
mod tests;
