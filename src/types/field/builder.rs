use crate::arrow::datatypes::FieldRef;
use crate::arrow::error::ArrowError;
use crate::types::macros;
use crate::types::{AnyType, BuilderAppend, BuilderType, NativeOf};

pub struct FieldBuilder<T: BuilderType> {
    pub builder: T::Builder,
    pub field: FieldRef,
    pub value: Option<NativeOf<T>>,
}

// pub struct AnyFieldType(AnyType);
// impl BuilderType for AnyFieldType {
//     type Builder = FieldBuilder<AnyType>;
//     fn create_builder(&self, capacity: usize) -> Self::Builder {
//         AnyFieldBuilder::new(&self.0, capacity)
//     }
// }

impl<T: BuilderType> std::fmt::Debug for FieldBuilder<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FieldBuilder<{}>", std::any::type_name::<T>())
    }
}

// ---------------- AnyFieldBuilder --------------------------
macro_rules! field_builder {
    ({ $(#[$attr:meta])* $vis:vis $type:ident } { $( $(#[$field_attr:meta])* [$field:ident $( ($($field_args:ident),*) ),*, $($tt:tt),*], )* }) => {
        mod field_builder {
            use crate::arrow::datatypes::{Field, FieldRef};
            use crate::arrow::error::ArrowError;
            use crate::types::{self, AnyType};
            use super::FieldBuilder;

            $( #[$attr] )* $vis enum $type {
                $( $(#[$field_attr])* $field(FieldBuilder<types::$field>), )*
            }

            impl $type {
                /// Build the erased column builder for a schema field, selecting
                /// the concrete variant from the field's arrow `DataType`.
                pub fn from_field(field: FieldRef, capacity: usize) -> Self {
                    match AnyType::from(field.data_type()) {
                        $( $(#[$field_attr])* AnyType::$field(tp) =>
                            $type::$field(FieldBuilder::new(&tp, &field, capacity)), )*
                    }
                }

                /// The schema field this column builds.
                pub fn field(&self) -> &Field {
                    match self { $( $(#[$field_attr])* $type::$field(fb) => fb.field.as_ref(), )* }
                }

                #[inline]
                pub fn is_nullable(&self) -> bool {
                    self.field().is_nullable()
                }

                /// Whether a value (rather than a null) is staged for this row.
                #[inline]
                pub fn is_staged(&self) -> bool {
                    match self { $( $(#[$field_attr])* $type::$field(fb) => fb.value.is_some(), )* }
                }

                /// Discard the staged value (stages a null for this row).
                #[inline]
                pub fn set_null(&mut self) {
                    match self { $( $(#[$field_attr])* $type::$field(fb) => fb.value = None, )* }
                }

                /// Flush the staged value into the arrow builder, ending the row.
                #[inline]
                pub fn commit(&mut self) -> Result<(), ArrowError> {
                    match self { $( $(#[$field_attr])* $type::$field(fb) => fb.commit(), )* }
                }

                /// Finish the arrow builder, producing the column's array.
                pub fn finish(&mut self) -> crate::arrow::array::ArrayRef {
                    match self { $( $(#[$field_attr])* $type::$field(fb) => fb.finish(), )* }
                }
            }
       }
       pub use field_builder::*;
    };
}

macros::with_variants!(field_builder!({
    #[derive(Debug)]
    pub AnyFieldBuilder
}));

impl AnyFieldBuilder {
    /// Like [`from_field`](Self::from_field) but validates the schema up front,
    /// returning an error instead of panicking on an unsupported `DataType`, an
    /// invalid decimal precision/scale, or a malformed map entry. Recurses into
    /// nested children so a bad type at any depth is reported here rather than
    /// panicking when the column builder is created.
    pub fn try_from_field(
        field: FieldRef,
        capacity: usize,
    ) -> Result<Self, crate::arrow::error::ArrowError> {
        validate_constructible(field.data_type())?;
        Ok(Self::from_field(field, capacity))
    }
}

use crate::arrow::datatypes::{DataType, Field};

/// Validate that a `DataType` can be turned into a column builder without
/// panicking. Mirrors the construction paths in `types::field::types` /
/// `types::builder`.
fn validate_constructible(dt: &DataType) -> Result<(), crate::arrow::error::ArrowError> {
    use crate::arrow::datatypes::TimeUnit;
    // Reject unsupported types at this level (reuses the variant table).
    AnyType::try_from_data_type(dt)?;
    match dt {
        // Only the arrow-representable unit widths have a builder variant.
        DataType::Time32(TimeUnit::Second | TimeUnit::Millisecond) => Ok(()),
        DataType::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond) => Ok(()),
        DataType::Time32(u) | DataType::Time64(u) => Err(crate::arrow::error::ArrowError::NotYetImplemented(
            format!("unsupported time unit: {u:?}"),
        )),
        DataType::Decimal128(p, s) => check_decimal::<crate::arrow::datatypes::Decimal128Type>(*p, *s),
        DataType::Decimal256(p, s) => check_decimal::<crate::arrow::datatypes::Decimal256Type>(*p, *s),
        #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
        DataType::Decimal32(p, s) => check_decimal::<crate::arrow::datatypes::Decimal32Type>(*p, *s),
        #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
        DataType::Decimal64(p, s) => check_decimal::<crate::arrow::datatypes::Decimal64Type>(*p, *s),
        DataType::List(f) | DataType::LargeList(f) => validate_constructible(f.data_type()),
        DataType::FixedSizeList(f, _) => validate_constructible(f.data_type()),
        DataType::Struct(fields) => {
            fields.iter().try_for_each(|f| validate_constructible(f.data_type()))
        }
        DataType::Map(entry, _) => validate_map_entry(entry),
        _ => Ok(()),
    }
}

fn validate_map_entry(entry: &Field) -> Result<(), crate::arrow::error::ArrowError> {
    use crate::arrow::error::ArrowError;
    let DataType::Struct(fields) = entry.data_type() else {
        return Err(ArrowError::SchemaError(
            "map entry field must be a struct".into(),
        ));
    };
    if fields.len() != 2 {
        return Err(ArrowError::SchemaError(
            "map entry must have key and value fields".into(),
        ));
    }
    let key = &fields[0];
    if key.data_type() != &DataType::Utf8 || key.is_nullable() {
        return Err(ArrowError::SchemaError(
            "map keys must be non-null utf8".into(),
        ));
    }
    validate_constructible(fields[1].data_type())
}

/// Reuse arrow's own precision/scale validation (rejects negative scale and
/// out-of-range precision) without constructing the real column builder.
fn check_decimal<P: crate::arrow::datatypes::DecimalType>(
    precision: u8,
    scale: i8,
) -> Result<(), crate::arrow::error::ArrowError> {
    // arrow-cast's parse_decimal mis-scales negative-scale values, so reject
    // them here rather than store wrong numbers (arrow itself permits them).
    if scale < 0 {
        return Err(crate::arrow::error::ArrowError::NotYetImplemented(format!(
            "decimal with negative scale ({scale}) is not supported"
        )));
    }
    crate::arrow::array::builder::PrimitiveBuilder::<P>::new()
        .with_precision_and_scale(precision, scale)?;
    Ok(())
}

impl<T: BuilderType> FieldBuilder<T> {
    pub fn new(tp: &T, field: &FieldRef, capacity: usize) -> Self {
        let builder = tp.create_builder(capacity);
        Self {
            builder,
            field: field.clone(),
            value: None,
        }
    }

    /// Flush the staged value into the arrow builder and clear it.
    #[inline]
    pub fn commit(&mut self) -> Result<(), ArrowError> {
        self.builder.append(self.value.take())
    }

    /// Discard the staged value without appending.
    #[inline]
    pub fn set_null(&mut self) {
        self.value = None;
    }
}

impl<T: BuilderType> FieldBuilder<T>
where
    T::Builder: crate::arrow::array::ArrayBuilder,
{
    /// Finish the arrow builder, producing the column's array.
    #[inline]
    pub fn finish(&mut self) -> crate::arrow::array::ArrayRef {
        crate::arrow::array::ArrayBuilder::finish(&mut self.builder)
    }
}

impl FieldBuilder<AnyType> {
    pub fn from_field(field: FieldRef, capacity: usize) -> Self {
        let tp = AnyType::from(field.data_type());
        let builder = tp.create_builder(capacity);
        Self {
            builder,
            field,
            value: None,
        }
    }
}
