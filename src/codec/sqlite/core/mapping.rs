//! Which arrow type a result column gets when the schema comes from a statement.

use std::sync::Arc;

use crate::arrow::datatypes::{DataType, TimeUnit};

/// Chooses the arrow type of a result column.
///
/// Returning `None` means there is no good choice: schema construction fails
/// with an error naming the column. Implementations can hand anything they don't
/// handle to [`DefaultSqliteTypeMapping`].
pub trait SqliteTypeMapping: Send + Sync {
    /// `decl_type` is the type in the column's `CREATE TABLE`, such as
    /// `VARCHAR(20)`. Expressions like `count(*)` have none; tell them apart by
    /// `column`, the name in the result.
    fn resolve(&self, column: &str, decl_type: Option<&str>) -> Option<DataType>;
}

/// Runtime-pluggable mappings: `Arc<dyn SqliteTypeMapping>` is itself a mapping.
impl<T: SqliteTypeMapping + ?Sized> SqliteTypeMapping for Arc<T> {
    fn resolve(&self, column: &str, decl_type: Option<&str>) -> Option<DataType> {
        (**self).resolve(column, decl_type)
    }
}

/// The built-in mapping: see [`default_arrow_type`].
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultSqliteTypeMapping;

impl SqliteTypeMapping for DefaultSqliteTypeMapping {
    fn resolve(&self, _column: &str, decl_type: Option<&str>) -> Option<DataType> {
        default_arrow_type(decl_type?)
    }
}

/// The default arrow type for a declared type, if it has one. Common type names
/// come first, then [SQLite's affinity rules](https://sqlite.org/datatype3.html#determination_of_column_affinity),
/// except that an unrecognized name has no mapping.
pub fn default_arrow_type(decl_type: &str) -> Option<DataType> {
    // Arguments, as in `DECIMAL(10, 2)`, mean nothing to SQLite.
    let name = decl_type.split('(').next()?.trim().to_ascii_uppercase();
    let has = |part| name.contains(part);
    Some(match name.as_str() {
        "BOOLEAN" | "BOOL" => DataType::Boolean,
        "DATE" => DataType::Date32,
        "TIME" => DataType::Time64(TimeUnit::Microsecond),
        "DATETIME" | "TIMESTAMP" => DataType::Timestamp(TimeUnit::Microsecond, None),
        "TIMESTAMPTZ" | "TIMESTAMP WITH TIME ZONE" => {
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
        }
        // SQLite stores these as integers and doubles, whatever the name says.
        "NUMERIC" | "DECIMAL" => DataType::Float64,
        "JSON" => DataType::Utf8,
        _ if has("INT") => DataType::Int64,
        _ if has("CHAR") || has("CLOB") || has("TEXT") => DataType::Utf8,
        _ if has("BLOB") => DataType::Binary,
        _ if has("REAL") || has("FLOA") || has("DOUB") => DataType::Float64,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_mapping() {
        let timestamp = DataType::Timestamp(TimeUnit::Microsecond, None);
        for (decl_type, expected) in [
            ("INTEGER", Some(DataType::Int64)),
            ("unsigned big int", Some(DataType::Int64)),
            ("VARCHAR(255)", Some(DataType::Utf8)),
            ("text", Some(DataType::Utf8)),
            ("DOUBLE PRECISION", Some(DataType::Float64)),
            ("DECIMAL(10, 2)", Some(DataType::Float64)),
            ("BLOB", Some(DataType::Binary)),
            ("bool", Some(DataType::Boolean)),
            ("DATE", Some(DataType::Date32)),
            ("datetime", Some(timestamp)),
            ("", None),
            ("ANY", None),
            ("UUID", None),
        ] {
            assert_eq!(default_arrow_type(decl_type), expected, "{decl_type}");
        }
        assert_eq!(DefaultSqliteTypeMapping.resolve("count(*)", None), None);
    }
}
