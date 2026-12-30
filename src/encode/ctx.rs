use core::ops::ControlFlow::{self, Break, Continue};

use crate::arrow::datatypes::Field;
use crate::types::{BuilderType, FieldBuilder, NativeOf};

/// The outcome of a `coerce_<type>` method: return what [`Ctx::set`],
/// [`Ctx::set_null`] or [`Ctx::defer`] gave you, wrapped in `Ok`.
pub type Coerced<E> = Result<ControlFlow<()>, E>;

/// Where a column's value comes from in a row.
#[derive(Clone, Copy)]
pub struct Origin<'a> {
    /// The column's position in the schema.
    pub(crate) index: usize,
    /// The field to look up, if the column is renamed.
    pub(crate) renamed: Option<&'a Field>,
}

/// One column of the row being encoded. A [`Codec`](super::Codec) puts the
/// value here; it reaches the arrow builder once the whole row has succeeded.
pub struct Ctx<'a, T: BuilderType> {
    // Holds no value of its own: the staged native lives in the `FieldBuilder`,
    // typed, never erased through `AnyValue`.
    builder: &'a mut FieldBuilder<T>,
    origin: Origin<'a>,
}

impl<'a, T: BuilderType> Ctx<'a, T> {
    #[inline]
    pub fn new(builder: &'a mut FieldBuilder<T>) -> Self {
        let origin = Origin { index: 0, renamed: None };
        Self::at(builder, origin)
    }

    #[inline]
    pub(crate) fn at(builder: &'a mut FieldBuilder<T>, origin: Origin<'a>) -> Self {
        Self { builder, origin }
    }

    /// The column's position in the schema.
    #[inline]
    pub fn index(&self) -> usize {
        self.origin.index
    }

    /// The schema field for this column.
    #[inline]
    pub fn field(&self) -> &Field {
        self.builder.field.as_ref()
    }

    /// The field to look up in the row: [`field`](Self::field), under its source
    /// name if the column is renamed.
    #[inline]
    pub(crate) fn source_field(&self) -> &Field {
        self.origin.renamed.unwrap_or(self.field())
    }

    /// Use `value` for this row.
    #[inline]
    pub fn set(&mut self, value: NativeOf<T>) -> ControlFlow<()> {
        self.set_opt(Some(value))
    }

    /// Use a value, or null, for this row.
    #[inline]
    pub fn set_opt(&mut self, value: Option<NativeOf<T>>) -> ControlFlow<()> {
        self.builder.value = value;
        Break(())
    }

    /// Use null for this row.
    #[inline]
    pub fn set_null(&mut self) -> ControlFlow<()> {
        self.set_opt(None)
    }

    /// Leave the value to someone else: the next codec in a
    /// [`Fallback`](super::Fallback), or else null (an error if the column isn't
    /// nullable).
    #[inline]
    pub fn defer(&self) -> ControlFlow<()> {
        Continue(())
    }

    /// Whether a value has been set for this row.
    #[inline]
    pub fn is_staged(&self) -> bool {
        self.builder.value.is_some()
    }
}
