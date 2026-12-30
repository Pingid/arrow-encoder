mod bytes;
pub use bytes::*;

mod list;
pub use list::*;

mod nested;
pub use nested::*;

mod primitive;
pub use primitive::*;

#[allow(dead_code)] // dictionary support is deferred
mod dictionary;

// ---------------- AnyBuilder --------------------------
macro_rules! any_builder {
    ({ $(#[$attr:meta])* $vis:vis $type:ident } { $( $(#[$field_attr:meta])* [$field:ident $( ($($field_args:ident),*) ),*, $($tt:tt),*], )* }) => {
        mod any_builder {
            use crate::arrow::array::{ArrayBuilder, ArrayRef};
            use crate::arrow::error::ArrowError;
            use crate::types;

            $( #[$attr] )* $vis enum $type {
                $( $(#[$field_attr])* $field(types::BuilderOf<types::$field>), )*
            }


            impl types::BuilderAppend for $type {
                type Native = types::AnyValue;

                fn append(&mut self, state: Option<Self::Native>) -> Result<(), ArrowError> {
                    match state {
                        Some(state) => match (&mut *self, state) {
                            $( $(#[$field_attr])* (Self::$field(builder), types::AnyValue::$field(state)) => {
                                builder.append(Some(state))?;
                            }, )*
                            _ => panic!("Invalid any state"),
                        },
                        None => match &mut *self {
                            $( $(#[$field_attr])* Self::$field(builder) => builder.append(None)?, )*
                        },
                    }
                    Ok(())
                }
            }

            impl ArrayBuilder for $type {
                fn len(&self) -> usize {
                    match self { $( $(#[$field_attr])* Self::$field(builder) => ArrayBuilder::len(builder), )* }
                }
                fn is_empty(&self) -> bool {
                    match self { $( $(#[$field_attr])* Self::$field(builder) => ArrayBuilder::is_empty(builder), )* }
                }
                fn finish(&mut self) -> ArrayRef {
                    match self { $( $(#[$field_attr])* Self::$field(builder) => ArrayBuilder::finish(builder), )* }
                }
                fn finish_cloned(&self) -> ArrayRef {
                    match self { $( $(#[$field_attr])* Self::$field(builder) => ArrayBuilder::finish_cloned(builder), )* }
                }
                fn as_any(&self) -> &dyn std::any::Any {
                    match self { $( $(#[$field_attr])* Self::$field(builder) => ArrayBuilder::as_any(builder), )* }
                }
                fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                    match self { $( $(#[$field_attr])* Self::$field(builder) => ArrayBuilder::as_any_mut(builder), )* }
                }
                fn into_box_any(self: Box<Self>) -> Box<dyn std::any::Any> {
                    match *self { $( $(#[$field_attr])* Self::$field(builder) => ArrayBuilder::into_box_any(Box::new(builder)), )* }
                }
            }

            impl ArrayBuilder for Box<$type> {
                fn len(&self) -> usize {
                    ArrayBuilder::len(self.as_ref())
                }
                fn is_empty(&self) -> bool {
                    ArrayBuilder::is_empty(self.as_ref())
                }
                fn finish(&mut self) -> ArrayRef {
                    ArrayBuilder::finish(self.as_mut())
                }
                fn finish_cloned(&self) -> ArrayRef {
                    ArrayBuilder::finish_cloned(self.as_ref())
                }
                fn as_any(&self) -> &dyn std::any::Any {
                    ArrayBuilder::as_any(self.as_ref())
                }
                fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                    ArrayBuilder::as_any_mut(self.as_mut())
                }
                fn into_box_any(self: Box<Self>) -> Box<dyn std::any::Any> {
                    self
                }
            }
        }
    };
}

use crate::types::macros;

macros::with_variants!(any_builder!({
    #[derive(Debug)]
    pub AnyBuilder
}));

pub use any_builder::AnyBuilder;
