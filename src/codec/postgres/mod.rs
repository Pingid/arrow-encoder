//! PostgreSQL → Arrow. [`core`] decodes binary wire values without a client;
//! [`sqlx`] runs it on sqlx queries.

pub mod core;
#[cfg(feature = "postgres-sqlx")]
pub mod sqlx;

pub use self::core::{
    DefaultPgTypeMapping, PgCodec, PgColumn, PgErr, PgField, PgRow, PgTypeMapping,
};
#[cfg(feature = "postgres-sqlx")]
pub use self::sqlx::{PostgresEncodeError, pg_row_from_sqlx, schema_from_stmt_with};
