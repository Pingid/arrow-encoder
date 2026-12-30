//! What the `mysql` and `mysql_async` adapters share. Both crates take their row
//! types from `mysql_common`, but not always from the same version of it.

/// Implements [`Prepared`](crate::encode::Prepared) for `$library::Statement`,
/// and a codec named `RowCodec` that reads a `$library::Row` in place.
///
/// A macro, because whether the two crates' types are the same type depends on
/// the versions in the build: generic code would need an impl for each, which
/// conflict when they are.
macro_rules! mysql_common_adapter {
    ($library:ident) => {
        use $library::consts::{ColumnFlags, ColumnType};
        use $library::{Column, Row, Statement, Value};

        use crate::arrow::datatypes::{Field, Schema};
        use crate::codec::delegate_coercions;
        use crate::codec::mysql::core::{
            DefaultMysqlTypeMapping, MysqlCodec, MysqlDate, MysqlDateTime, MysqlErr, MysqlTime,
            MysqlType, MysqlTypeMapping, MysqlValueRef,
        };
        use crate::codec::mysql::{MysqlEncodeError, schema_from_columns};
        use crate::encode::{Codec, Coerced, Ctx, Prepared, PreparedWith};
        use crate::types::{self, macros};

        impl Prepared for Statement {
            type Codec = MysqlCodec;
            type Error = MysqlEncodeError;

            fn schema(&self) -> Result<Schema, MysqlEncodeError> {
                self.schema_with(&DefaultMysqlTypeMapping)
            }
        }

        impl<M: MysqlTypeMapping> PreparedWith<M> for Statement {
            fn schema_with(&self, mapping: &M) -> Result<Schema, MysqlEncodeError> {
                let columns = self.columns();
                schema_from_columns(mapping, columns.iter().map(|c| (c.name_str(), column_type(c))))
            }
        }

        fn column_type(column: &Column) -> MysqlType {
            use ColumnType::*;

            /// The id of the `binary` collation: bytes, not text.
            const BINARY: u16 = 63;

            let flags = column.flags();
            let unsigned = flags.contains(ColumnFlags::UNSIGNED_FLAG);
            match column.column_type() {
                MYSQL_TYPE_NULL => MysqlType::Null,
                MYSQL_TYPE_TINY if column.column_length() == 1 => MysqlType::Boolean,
                MYSQL_TYPE_TINY => MysqlType::TinyInt { unsigned },
                MYSQL_TYPE_SHORT => MysqlType::SmallInt { unsigned },
                MYSQL_TYPE_INT24 => MysqlType::MediumInt { unsigned },
                MYSQL_TYPE_LONG => MysqlType::Int { unsigned },
                MYSQL_TYPE_LONGLONG => MysqlType::BigInt { unsigned },
                MYSQL_TYPE_FLOAT => MysqlType::Float,
                MYSQL_TYPE_DOUBLE => MysqlType::Double,
                MYSQL_TYPE_DECIMAL | MYSQL_TYPE_NEWDECIMAL => {
                    // The length in characters, which counts a sign and a point.
                    let scale = column.decimals();
                    let extra = u32::from(!unsigned) + u32::from(scale > 0);
                    let precision = column.column_length().checked_sub(extra);
                    let size = precision
                        .and_then(|p| u8::try_from(p).ok())
                        .filter(|p| scale <= *p)
                        .map(|p| (p, scale));
                    MysqlType::Decimal { size }
                }
                MYSQL_TYPE_BIT => MysqlType::Bit,
                MYSQL_TYPE_YEAR => MysqlType::Year,
                MYSQL_TYPE_DATE => MysqlType::Date,
                MYSQL_TYPE_DATETIME => MysqlType::DateTime,
                MYSQL_TYPE_TIMESTAMP => MysqlType::Timestamp,
                MYSQL_TYPE_TIME => MysqlType::Time,
                MYSQL_TYPE_JSON => MysqlType::Json,
                MYSQL_TYPE_GEOMETRY => MysqlType::Geometry,
                MYSQL_TYPE_ENUM => MysqlType::Enum,
                MYSQL_TYPE_SET => MysqlType::Set,
                MYSQL_TYPE_VARCHAR | MYSQL_TYPE_VAR_STRING | MYSQL_TYPE_STRING
                | MYSQL_TYPE_TINY_BLOB | MYSQL_TYPE_MEDIUM_BLOB | MYSQL_TYPE_LONG_BLOB
                | MYSQL_TYPE_BLOB => {
                    if flags.contains(ColumnFlags::ENUM_FLAG) {
                        MysqlType::Enum
                    } else if flags.contains(ColumnFlags::SET_FLAG) {
                        MysqlType::Set
                    } else if column.character_set() == BINARY {
                        MysqlType::Binary
                    } else {
                        MysqlType::Text
                    }
                }
                _ => MysqlType::Other,
            }
        }

        /// `None` for a value the caller has taken out of the row.
        fn value_at(row: &Row, index: usize) -> Option<MysqlValueRef<'_>> {
            let column_type = || row.columns_ref()[index].column_type();
            Some(match *row.as_ref(index)? {
                Value::NULL => MysqlValueRef::Null,
                Value::Int(v) => MysqlValueRef::Int(v),
                Value::UInt(v) => MysqlValueRef::UInt(v),
                Value::Float(v) => MysqlValueRef::Float(v),
                Value::Double(v) => MysqlValueRef::Double(v),
                Value::Bytes(ref bits) if column_type() == ColumnType::MYSQL_TYPE_BIT => {
                    MysqlValueRef::UInt(bits.iter().fold(0, |v, b| v << 8 | u64::from(*b)))
                }
                Value::Bytes(ref v) => MysqlValueRef::Bytes(v),
                Value::Date(year, month, day, hour, minute, second, micros) => {
                    let date = MysqlDate { year, month, day };
                    match column_type() {
                        ColumnType::MYSQL_TYPE_DATE => MysqlValueRef::Date(date),
                        _ => MysqlValueRef::DateTime(MysqlDateTime {
                            date,
                            hour,
                            minute,
                            second,
                            micros,
                        }),
                    }
                }
                Value::Time(negative, days, hours, minutes, seconds, micros) => {
                    let hours = days * 24 + u32::from(hours);
                    MysqlValueRef::Time(MysqlTime { negative, hours, minutes, seconds, micros })
                }
            })
        }

        /// [`MysqlCodec`] reading a row in place.
        struct RowCodec {
            inner: MysqlCodec,
        }

        impl Codec for RowCodec {
            type Row = Row;
            type Error = MysqlErr;
            type Source<'r> = MysqlValueRef<'r>;

            fn locate<'r>(&self, field: &Field, row: &'r Row) -> Option<MysqlValueRef<'r>> {
                let name = field.name().as_bytes();
                let index = row.columns_ref().iter().position(|c| c.name_ref() == name)?;
                value_at(row, index)
            }

            /// Same rule as [`MysqlCodec`]: by position if the name matches,
            /// else by name.
            fn locate_at<'r>(
                &self,
                index: usize,
                field: &Field,
                row: &'r Row,
            ) -> Option<MysqlValueRef<'r>> {
                match row.columns_ref().get(index) {
                    Some(column) if column.name_ref() == field.name().as_bytes() => {
                        value_at(row, index)
                    }
                    _ => self.locate(field, row),
                }
            }

            macros::with_variants! { delegate_coercions!([MysqlValueRef]) }
        }
    };
}
pub(super) use mysql_common_adapter;
