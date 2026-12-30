#![doc = include_str!("../README.md")]

pub mod arrow;
pub mod codec;
pub mod encode;
pub mod types;

// The names most programs need. Everything else stays in its module.
#[cfg(feature = "json")]
pub use codec::json::{JsonCodec, JsonEncodeError};
#[cfg(feature = "mysql-core")]
pub use codec::mysql::MysqlCodec;
#[cfg(any(feature = "mysql-async", feature = "mysql-sqlx", feature = "mysql-sync"))]
pub use codec::mysql::MysqlEncodeError;
#[cfg(feature = "postgres-core")]
pub use codec::postgres::PgCodec;
#[cfg(feature = "postgres-sqlx")]
pub use codec::postgres::PostgresEncodeError;
#[cfg(feature = "sqlite-core")]
pub use codec::sqlite::SqliteCodec;
#[cfg(any(feature = "sqlite-rusqlite", feature = "sqlite-sqlx"))]
pub use codec::sqlite::SqliteEncodeError;
pub use encode::{BatchError, Codec, Coerced, Ctx, Encoder, OnRowError};
