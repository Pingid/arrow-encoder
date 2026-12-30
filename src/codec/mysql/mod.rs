//! MySQL → Arrow. [`core`] converts MySQL values without a client; [`sync`],
//! [`mysql_async`] and [`sqlx`] run it on those libraries' queries. For any
//! other library, build a [`MysqlRow`] per row and use
//! [`Encoder::encode`](crate::Encoder::encode).

#[cfg(any(feature = "mysql-async", feature = "mysql-sync"))]
mod common;
pub mod core;
#[cfg(feature = "mysql-async")]
pub mod mysql_async;
#[cfg(feature = "mysql-sqlx")]
pub mod sqlx;
#[cfg(feature = "mysql-sync")]
pub mod sync;

pub use self::core::{
    DefaultMysqlTypeMapping, MysqlCodec, MysqlDate, MysqlDateTime, MysqlErr, MysqlRow, MysqlTime,
    MysqlType, MysqlTypeMapping, MysqlValue, MysqlValueRef,
};

/// An error from a query's rows: from the database library, or from encoding.
#[cfg(any(feature = "mysql-async", feature = "mysql-sqlx", feature = "mysql-sync"))]
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum MysqlEncodeError {
    #[error(transparent)]
    MysqlErr(#[from] MysqlErr),
    #[cfg(feature = "mysql-sync")]
    #[error("mysql error: {0}")]
    Mysql(#[from] ::mysql::Error),
    #[cfg(feature = "mysql-async")]
    #[error("mysql_async error: {0}")]
    MysqlAsync(#[from] ::mysql_async::Error),
    #[cfg(feature = "mysql-sqlx")]
    #[error("SQLx error: {0}")]
    Sqlx(#[from] ::sqlx::Error),
    #[error(transparent)]
    Arrow(#[from] crate::arrow::error::ArrowError),
}

/// The schema for result columns given as (name, type) pairs. Every column is
/// nullable: not every library reports otherwise.
#[cfg(any(feature = "mysql-async", feature = "mysql-sqlx", feature = "mysql-sync"))]
fn schema_from_columns<M: MysqlTypeMapping, N: AsRef<str>>(
    mapping: &M,
    columns: impl Iterator<Item = (N, MysqlType)>,
) -> Result<crate::arrow::datatypes::Schema, MysqlEncodeError> {
    use crate::arrow::datatypes::{Field, Schema};

    let fields = columns
        .map(|(name, mysql_type)| {
            let name = name.as_ref();
            let data_type = mapping
                .resolve(name, mysql_type)
                .ok_or_else(|| MysqlErr::Unmapped { column: name.into(), mysql_type })?;
            Ok(Field::new(name, data_type, true))
        })
        .collect::<Result<Vec<_>, MysqlErr>>()?;
    Ok(Schema::new(fields))
}

#[cfg(test)]
mod tests;
