use super::macros;

// ---------------- AnyType --------------------------
macro_rules! any_type {
    ({ $(#[$attr:meta])* $vis:vis $type:ident } { $( $(#[$field_attr:meta])* [$field:ident $( ($($field_args:ident),*) ),*, $($tt:tt),*], )* }) => {
        mod any_type {
            use crate::arrow::datatypes::DataType;
            use crate::types;

            $( #[$attr] )* $vis enum $type {
                $( $(#[$field_attr])* $field(types::$field), )*
            }

            impl types::BuilderType for $type {
                type Builder = types::AnyBuilder;
                fn create_builder(&self, capacity: usize) -> Self::Builder {
                    match self {
                        $( $(#[$field_attr])* $type::$field(b) => types::AnyBuilder::$field(b.create_builder(capacity)), )*
                    }
                }
            }

            $(
                $(#[$field_attr])*
                impl From<types::$field> for $type { fn from(value: types::$field) -> Self { $type::$field(value) } }
            )*

            impl $type {
                /// Resolve a `DataType` to its `AnyType`, returning an error
                /// (rather than panicking) for unsupported types. The single
                /// source of truth for which arrow types this crate encodes.
                pub fn try_from_data_type(
                    data_type: &DataType,
                ) -> Result<Self, crate::arrow::error::ArrowError> {
                    Ok(match data_type.clone() {
                        $( $(#[$field_attr])* DataType::$field $(($($field_args),*))? => AnyType::$field( types::$field $(($($field_args),*))? ), )*
                        other => return Err(crate::arrow::error::ArrowError::NotYetImplemented(
                            format!("unsupported data type: {other:?}"),
                        )),
                    })
                }
            }

            impl From<DataType> for AnyType {
                fn from(data_type: DataType) -> Self {
                    match data_type {
                        $( $(#[$field_attr])* DataType::$field $(($($field_args),*))? => AnyType::$field( types::$field $(($($field_args),*))? ), )*
                        _ => panic!("Unsupported data type: {:?}", data_type),
                    }
                }
            }

            impl From<AnyType> for DataType {
                fn from(data_type: AnyType) -> Self {
                    match data_type {
                        $( $(#[$field_attr])* AnyType::$field(types::$field $(($($field_args),*))?) => DataType::$field $(($($field_args),*))?, )*
                    }
                }
            }
       }
    };
}

macros::with_variants!(any_type!({
    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    pub AnyType
}));
use crate::arrow::datatypes::DataType;
pub use any_type::AnyType;

impl From<&DataType> for AnyType {
    fn from(data_type: &DataType) -> Self {
        AnyType::from(data_type.clone())
    }
}
