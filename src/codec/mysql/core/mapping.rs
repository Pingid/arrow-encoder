//! Which arrow type a result column gets when the schema comes from a statement.

use std::sync::Arc;

use crate::arrow::datatypes::{DataType, TimeUnit};

/// The MySQL type of a result column, as far as the client library reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MysqlType {
    Null,
    /// `TINYINT(1)`, which `BOOLEAN` is another name for.
    Boolean,
    TinyInt { unsigned: bool },
    SmallInt { unsigned: bool },
    MediumInt { unsigned: bool },
    Int { unsigned: bool },
    BigInt { unsigned: bool },
    Float,
    Double,
    /// `size` is the precision and scale. sqlx doesn't report them.
    Decimal { size: Option<(u8, u8)> },
    Bit,
    Year,
    Date,
    DateTime,
    Timestamp,
    Time,
    /// `CHAR`, `VARCHAR` and the `TEXT` types.
    Text,
    /// `BINARY`, `VARBINARY` and the `BLOB` types.
    Binary,
    Enum,
    /// sqlx reports these as [`Text`](Self::Text).
    Set,
    Json,
    Geometry,
    /// Any other type, such as `VECTOR`.
    Other,
}

/// Chooses the arrow type of a result column.
///
/// Returning `None` means there is no good choice: schema construction fails
/// with an error naming the column. Implementations can hand anything they don't
/// handle to [`DefaultMysqlTypeMapping`].
pub trait MysqlTypeMapping: Send + Sync {
    /// `column` is the column's name in the result.
    fn resolve(&self, column: &str, mysql_type: MysqlType) -> Option<DataType>;
}

/// Runtime-pluggable mappings: `Arc<dyn MysqlTypeMapping>` is itself a mapping.
impl<T: MysqlTypeMapping + ?Sized> MysqlTypeMapping for Arc<T> {
    fn resolve(&self, column: &str, mysql_type: MysqlType) -> Option<DataType> {
        (**self).resolve(column, mysql_type)
    }
}

/// The built-in mapping: see [`default_arrow_type`].
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultMysqlTypeMapping;

impl MysqlTypeMapping for DefaultMysqlTypeMapping {
    fn resolve(&self, _column: &str, mysql_type: MysqlType) -> Option<DataType> {
        default_arrow_type(mysql_type)
    }
}

/// The default arrow type for a MySQL type, if it has one.
pub fn default_arrow_type(mysql_type: MysqlType) -> Option<DataType> {
    use MysqlType as M;
    Some(match mysql_type {
        M::Null => DataType::Null,
        M::Boolean => DataType::Boolean,
        M::TinyInt { unsigned: false } => DataType::Int8,
        M::TinyInt { unsigned: true } => DataType::UInt8,
        M::SmallInt { unsigned: false } => DataType::Int16,
        M::SmallInt { unsigned: true } | M::Year => DataType::UInt16,
        M::MediumInt { unsigned: false } | M::Int { unsigned: false } => DataType::Int32,
        M::MediumInt { unsigned: true } | M::Int { unsigned: true } => DataType::UInt32,
        M::BigInt { unsigned: false } => DataType::Int64,
        M::BigInt { unsigned: true } | M::Bit => DataType::UInt64,
        M::Float => DataType::Float32,
        M::Double => DataType::Float64,
        // MySQL allows 65 digits, which always fit a Decimal256.
        M::Decimal { size: Some((precision @ 1..=38, scale)) } => {
            DataType::Decimal128(precision, scale as i8)
        }
        M::Decimal { size: Some((precision @ 39..=65, scale)) } => {
            DataType::Decimal256(precision, scale as i8)
        }
        M::Decimal { .. } => DataType::Utf8,
        M::Date => DataType::Date32,
        // A TIMESTAMP arrives as local time in the session's time zone, which
        // the driver doesn't report, so claiming UTC could be wrong.
        M::DateTime | M::Timestamp => DataType::Timestamp(TimeUnit::Microsecond, None),
        M::Time => DataType::Time64(TimeUnit::Microsecond),
        M::Text | M::Enum | M::Set | M::Json => DataType::Utf8,
        M::Binary => DataType::Binary,
        M::Geometry | M::Other => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimals_by_size() {
        let decimal = |size| default_arrow_type(MysqlType::Decimal { size }).unwrap();
        assert_eq!(decimal(Some((38, 30))), DataType::Decimal128(38, 30));
        assert_eq!(decimal(Some((39, 0))), DataType::Decimal256(39, 0));
        assert_eq!(decimal(None), DataType::Utf8);
        assert_eq!(default_arrow_type(MysqlType::Geometry), None);
    }
}
