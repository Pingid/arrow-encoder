//! Type mapping: resolves a PostgreSQL [`Type`] to its default Arrow type —
//! the single lookup behind schema derivation. Decoding is driven by the target
//! arrow type (plus the source OID) in [`PgCodec`](super::PgCodec).

use std::sync::Arc;

use postgres_types::{Kind, Type};

use crate::arrow::datatypes::{DataType, Field, IntervalUnit, TimeUnit};

/// Resolves a PostgreSQL type to its default Arrow type.
///
/// Returning `None` means the type has no Arrow mapping: schema construction
/// fails with an error naming the type. Nothing is ever silently written as a
/// placeholder. Implementations can delegate to [`DefaultPgTypeMapping`] for
/// everything they don't handle, e.g. to map a custom enum type by name.
pub trait PgTypeMapping: Send + Sync {
    fn resolve(&self, tp: &Type) -> Option<DataType>;
}

/// Runtime-pluggable mappings: `Arc<dyn PgTypeMapping>` is itself a mapping.
impl<T: PgTypeMapping + ?Sized> PgTypeMapping for Arc<T> {
    fn resolve(&self, tp: &Type) -> Option<DataType> {
        (**self).resolve(tp)
    }
}

/// The built-in mapping.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultPgTypeMapping;

impl PgTypeMapping for DefaultPgTypeMapping {
    fn resolve(&self, tp: &Type) -> Option<DataType> {
        default_arrow_type(tp)
    }
}

/// The default Arrow type for a PG type, if it has a mapping.
pub fn default_arrow_type(tp: &Type) -> Option<DataType> {
    // Arrays map to List<element>; an unmappable element makes the whole array
    // unmappable (no placeholder columns).
    if let Kind::Array(elem) = tp.kind() {
        let item = Field::new("item", default_arrow_type(elem)?, true);
        return Some(DataType::List(Arc::new(item)));
    }

    let dt = match tp {
        &Type::BOOL => DataType::Boolean,
        &Type::BYTEA => DataType::Binary,

        &Type::INT2 => DataType::Int16,
        &Type::INT4 => DataType::Int32,
        &Type::INT8 => DataType::Int64,

        // system ids (unsigned 32) — including the reg* alias types
        &Type::OID
        | &Type::XID
        | &Type::CID
        | &Type::REGPROC
        | &Type::REGPROCEDURE
        | &Type::REGOPER
        | &Type::REGOPERATOR
        | &Type::REGCLASS
        | &Type::REGTYPE
        | &Type::REGCONFIG
        | &Type::REGDICTIONARY
        | &Type::REGNAMESPACE
        | &Type::REGROLE
        | &Type::REGCOLLATION => DataType::UInt32,

        &Type::PG_LSN => DataType::UInt64,

        &Type::FLOAT4 => DataType::Float32,
        &Type::FLOAT8 => DataType::Float64,

        // timestamps are microseconds on the wire, so the default is lossless.
        &Type::DATE => DataType::Date32,
        &Type::TIME => DataType::Time64(TimeUnit::Microsecond),
        &Type::TIMESTAMP => DataType::Timestamp(TimeUnit::Microsecond, None),
        &Type::TIMESTAMPTZ => DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
        &Type::INTERVAL => DataType::Interval(IntervalUnit::MonthDayNano),

        // textual types (decoded by OID in the codec)
        &Type::NAME
        | &Type::TEXT
        | &Type::VARCHAR
        | &Type::BPCHAR
        | &Type::XML
        | &Type::JSON
        | &Type::JSONPATH
        | &Type::CSTRING
        | &Type::UNKNOWN
        | &Type::REFCURSOR
        | &Type::JSONB
        | &Type::CHAR
        | &Type::UUID
        | &Type::NUMERIC
        | &Type::MONEY
        | &Type::BIT
        | &Type::VARBIT
        | &Type::TIMETZ
        | &Type::POINT
        | &Type::LSEG
        | &Type::PATH
        | &Type::BOX
        | &Type::POLYGON
        | &Type::LINE
        | &Type::CIRCLE
        | &Type::CIDR
        | &Type::INET
        | &Type::MACADDR
        | &Type::MACADDR8
        | &Type::INT4_RANGE
        | &Type::INT8_RANGE
        | &Type::NUM_RANGE
        | &Type::TS_RANGE
        | &Type::TSTZ_RANGE
        | &Type::DATE_RANGE => DataType::Utf8,

        // everything else — tsvector, tsquery, multiranges, aclitem, ... — has
        // no faithful representation here: unmapped, so schema construction
        // errors instead of emitting placeholder values.
        _ => return None,
    };
    Some(dt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::postgres::core::{PgCodec, PgColumn, PgRow};
    use crate::encode::Batcher;

    /// Every mapped type resolves to an arrow type the codec can build a column
    /// for — schema derivation and decoding can't drift apart.
    #[test]
    fn default_mapping_columns_are_constructible() {
        let types = [
            Type::BOOL, Type::BYTEA, Type::INT2, Type::INT4, Type::INT8, Type::OID, Type::XID,
            Type::CID, Type::REGCLASS, Type::REGTYPE, Type::PG_LSN, Type::FLOAT4, Type::FLOAT8,
            Type::DATE, Type::TIME, Type::TIMESTAMP, Type::TIMESTAMPTZ, Type::INTERVAL, Type::NAME,
            Type::TEXT, Type::VARCHAR, Type::BPCHAR, Type::CHAR, Type::XML, Type::JSON, Type::JSONB,
            Type::JSONPATH, Type::UUID, Type::NUMERIC, Type::MONEY, Type::BIT, Type::VARBIT,
            Type::TIMETZ, Type::POINT, Type::LSEG, Type::PATH, Type::BOX, Type::POLYGON, Type::LINE,
            Type::CIRCLE, Type::CIDR, Type::INET, Type::MACADDR, Type::MACADDR8, Type::INT4_RANGE,
            Type::INT8_RANGE, Type::NUM_RANGE, Type::TS_RANGE, Type::TSTZ_RANGE, Type::DATE_RANGE,
            Type::TEXT_ARRAY, Type::INT4_ARRAY, Type::BOOL_ARRAY,
        ];
        for tp in types {
            let dt = default_arrow_type(&tp).unwrap_or_else(|| panic!("{} should map", tp.name()));
            let field = Arc::new(Field::new("c", dt, true));
            // A nullable column that constructs and accepts a SQL NULL row.
            let mut b = Batcher::try_new(PgCodec, vec![field], 1)
                .unwrap_or_else(|e| panic!("{}: {}", tp.name(), e));
            b.push(&PgRow::new([PgColumn {
                name: "c".into(),
                oid: tp.oid(),
                value: None,
            }]))
            .unwrap_or_else(|e| panic!("{}: {}", tp.name(), e));
        }
    }

    #[test]
    fn unmappable_types_resolve_to_none() {
        for tp in [Type::TS_VECTOR, Type::TSQUERY, Type::GTS_VECTOR, Type::ACLITEM] {
            assert!(default_arrow_type(&tp).is_none(), "{} should be unmapped", tp.name());
        }
        assert!(default_arrow_type(&Type::ACLITEM_ARRAY).is_none());
    }
}
