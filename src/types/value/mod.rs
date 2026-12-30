use crate::types::macros;

// ---------------- AnyValue --------------------------
macro_rules! any_value {
    ({ $(#[$attr:meta])* $vis:vis $type:ident } { $( $(#[$field_attr:meta])* [$field:ident $( ($($field_args:ident),*) ),*, $create_value:ident, $($tt:tt),*], )* }) => {
        mod any_value {
            use crate::types;

            $( #[$attr] )* $vis enum $type {
                $( $(#[$field_attr])* $field(types::NativeOf<types::$field>), )*
            }


            $(
                $(#[$field_attr])*
                pub fn $create_value(value: impl Into<types::NativeOf<types::$field>>) -> $type {
                    $type::$field(value.into())
                }
            )*
       }
    };
}

macros::with_variants!(any_value!({
    #[derive(Debug, Clone)]
    pub AnyValue
}));
pub use any_value::*;
