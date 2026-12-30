use core::ops::ControlFlow::{Break, Continue};

use crate::arrow::datatypes::Field;
use crate::encode::{Codec, Coerced, Ctx};
use crate::types::{self, macros};

/// Try `first`, then `second` for any cell `first` defers on.
///
/// Composes on the **coercion/handling** axis: each per-type entry runs its own
/// `locate` + `coerce`, and `Break` short-circuits — so a codec that claims a
/// cell stops the chain. `first` wins ties.
///
/// Composition is over the dispatched entry methods, so only `Row` and `Error`
/// need to line up; the `Source` types of the two codecs are independent.
pub struct Fallback<A, B> {
    pub first: A,
    pub second: B,
}

impl<A, B> Fallback<A, B> {
    pub fn new(first: A, second: B) -> Self {
        Self { first, second }
    }
}

macro_rules! fallback_methods {
    ([] { $( $(#[$fa:meta])* [$field:ident $( ($($fargs:ident),*) ),*, $method:ident, $coerce:ident $(,)? ], )* }) => {
        $(
            $(#[$fa])*
            fn $method(
                &self,
                row: &Self::Row,
                ctx: &mut Ctx<'_, types::$field>,
            ) -> Coerced<Self::Error> {
                match self.first.$method(row, ctx)? {
                    Break(()) => Ok(Break(())),
                    Continue(()) => self.second.$method(row, ctx),
                }
            }
        )*
    };
}

impl<A, B> Codec for Fallback<A, B>
where
    A: Codec,
    B: Codec<Row = A::Row, Error = A::Error>,
{
    type Row = A::Row;
    type Error = A::Error;
    type Source<'r>
        = A::Source<'r>
    where
        Self::Row: 'r;

    fn locate<'r>(&self, field: &Field, row: &'r Self::Row) -> Option<Self::Source<'r>> {
        self.first.locate(field, row)
    }

    fn locate_at<'r>(
        &self,
        index: usize,
        field: &Field,
        row: &'r Self::Row,
    ) -> Option<Self::Source<'r>> {
        self.first.locate_at(index, field, row)
    }

    macros::with_variants! { fallback_methods!([]) }
}
