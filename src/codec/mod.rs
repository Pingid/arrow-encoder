//! The built-in sources, one module each. Every module implements
//! [`Codec`](crate::encode::Codec) for its row type; the source-agnostic engine
//! lives in [`encode`](crate::encode) and never depends on this module.

#[cfg(any(
    feature = "json",
    feature = "mysql-core",
    feature = "postgres-core",
    feature = "sqlite-core"
))]
mod decimal;
#[cfg(feature = "json")]
pub mod json;
#[cfg(feature = "mysql-core")]
pub mod mysql;
#[cfg(feature = "postgres-core")]
pub mod postgres;
#[cfg(feature = "sqlite-core")]
pub mod sqlite;
#[cfg(any(feature = "mysql-core", feature = "sqlite-core"))]
mod time;

#[cfg(any(
    feature = "mysql-async",
    feature = "mysql-sqlx",
    feature = "mysql-sync",
    feature = "postgres-sqlx",
    feature = "sqlite-rusqlite",
    feature = "sqlite-sqlx"
))]
/// Implements every `coerce_<type>` by delegating to `self.inner`: for a
/// library adapter, which only adds its own way of locating values. `$source` is its
/// [`Codec::Source`](crate::encode::Codec::Source).
macro_rules! delegate_coercions {
    ([$source:ident] { $( $(#[$fa:meta])* [$field:ident $( ($($fargs:ident),*) ),*, $method:ident, $coerce:ident $(,)? ], )* }) => {
        $(
            $(#[$fa])*
            fn $coerce<'r>(
                &self,
                src: $source<'r>,
                ctx: &mut Ctx<'_, types::$field>,
            ) -> Coerced<Self::Error> {
                self.inner.$coerce(src, ctx)
            }
        )*
    };
}
#[cfg(any(
    feature = "mysql-async",
    feature = "mysql-sqlx",
    feature = "mysql-sync",
    feature = "postgres-sqlx",
    feature = "sqlite-rusqlite",
    feature = "sqlite-sqlx"
))]
pub(crate) use delegate_coercions;
