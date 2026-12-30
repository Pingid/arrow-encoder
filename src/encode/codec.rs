use core::ops::ControlFlow::Continue;

use crate::arrow::datatypes::Field;
use crate::encode::ctx::{Coerced, Ctx, Origin};
use crate::types::{self, AnyFieldBuilder, macros};

/// Encodes rows of `Row` into arrow columns.
///
/// A codec is **stateless** (`&self`) and works along two orthogonal axes:
///
/// * **Selection** — [`locate`](Codec::locate) picks the source datum for a
///   column.
/// * **Coercion** — one `coerce_<type>` method per arrow type turns a located
///   [`Source`](Codec::Source) into the column's value, ending with
///   `Ok(ctx.set(value))`. Implement only the types the source can produce; the
///   rest default to [`defer`](Ctx::defer).
///
/// Each per-type entry method (`boolean`, `int32`, …) is dispatched by the
/// build-time table in `resolve`; its default glue is `locate` then the
/// matching `coerce_*`. Leave the entry methods alone unless you need to replace
/// that glue.
pub trait Codec {
    type Row;
    type Error;
    /// The located sub-value for one column of one row (e.g. `&'r Value`).
    type Source<'r>
    where
        Self::Row: 'r;

    /// Locate the source datum feeding `field` in `row`. `None` = absent. For a
    /// [renamed](crate::Encoder::rename) column, `field` has the source name.
    fn locate<'r>(&self, field: &Field, row: &'r Self::Row) -> Option<Self::Source<'r>>;

    /// As [`locate`](Codec::locate), also given the column's position in the
    /// schema. Override it when names alone can't identify the source, such as
    /// SQL results with repeated column names. Defaults to `locate`.
    fn locate_at<'r>(
        &self,
        index: usize,
        field: &Field,
        row: &'r Self::Row,
    ) -> Option<Self::Source<'r>> {
        let _ = index;
        self.locate(field, row)
    }

    macros::with_variants! { codec_methods!([]) }
}

/// Generates, per arrow type, the dispatched entry method (glue: locate then
/// coerce) and the overridable `coerce_<type>` (defaults to *defer*).
macro_rules! codec_methods {
    ([] { $( $(#[$fa:meta])* [$field:ident $( ($($fargs:ident),*) ),*, $method:ident, $coerce:ident $(,)? ], )* }) => {
        $(
            $(#[$fa])*
            #[doc = concat!("Dispatched entry for `", stringify!($field), "` columns.")]
            fn $method(
                &self,
                row: &Self::Row,
                ctx: &mut Ctx<'_, types::$field>,
            ) -> Coerced<Self::Error> {
                match self.locate_at(ctx.index(), ctx.source_field(), row) {
                    Some(src) => self.$coerce(src, ctx),
                    None => Ok(Continue(())),
                }
            }

            $(#[$fa])*
            #[doc = concat!("Coerce a located source into a `", stringify!($field), "` native.")]
            fn $coerce<'r>(
                &self,
                src: Self::Source<'r>,
                ctx: &mut Ctx<'_, types::$field>,
            ) -> Coerced<Self::Error> {
                let _ = (src, ctx);
                Ok(Continue(()))
            }
        )*
    };
}
use codec_methods;

/// A column resolved to its monomorphized entry method for codec `C`.
///
/// Carries `&C::Row` (not `C::Source`): a higher-ranked pointer over the
/// `Source<'r>` GAT is not well-formed, so selection happens *inside* the
/// method, where the lifetime is concrete.
pub type Dispatch<C> = for<'r, 'b> fn(
    &C,
    &'r <C as Codec>::Row,
    Origin<'b>,
    &'b mut AnyFieldBuilder,
) -> Coerced<<C as Codec>::Error>;

/// Selects the entry method for a column's arrow builder **once**, at build
/// time. The hot loop then makes a direct call instead of re-matching the
/// ~35-way builder enum per cell.
macro_rules! codec_resolve {
    ([] { $( $(#[$fa:meta])* [$field:ident $( ($($fargs:ident),*) ),*, $method:ident, $coerce:ident $(,)? ], )* }) => {
        pub fn resolve<C: Codec>(builder: &AnyFieldBuilder) -> Dispatch<C> {
            match builder {
                $(
                    $(#[$fa])*
                    AnyFieldBuilder::$field(_) => |c, row, origin, any| match any {
                        AnyFieldBuilder::$field(fb) => c.$method(row, &mut Ctx::at(fb, origin)),
                        // The variant is invariant for a column's lifetime.
                        #[allow(unreachable_patterns)]
                        _ => unreachable!(concat!("resolved for ", stringify!($field))),
                    },
                )*
            }
        }
    };
}
macros::with_variants! { codec_resolve!([]) }
