use crate::arrow::datatypes::FieldRef;

use crate::arrow::array;
use crate::types::{BuilderOf, macros};
use crate::{BuilderAppend, BuilderType, NativeOf};

// #[derive(Debug)]
pub struct ColumnBuilder<T: BuilderType> {
    pub(crate) builder: T::Builder,
    pub(crate) pending: Option<NativeOf<T>>,
}

impl<T: BuilderType> std::fmt::Debug for ColumnBuilder<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PendingBuilder<{}>", std::any::type_name::<T>())
    }
}

impl<T: BuilderType> ColumnBuilder<T> {
    pub fn new(tp: &T, capacity: usize) -> Self {
        ColumnBuilder {
            builder: tp.create_builder(capacity),
            pending: None,
        }
    }
}

impl<T: BuilderType> BuilderAppend for ColumnBuilder<T> {
    type Native = ();
    fn append(&mut self, _: Option<Self::Native>) -> Result<(), arrow_v56::error::ArrowError> {
        let value = self.pending.take();
        self.builder.append(value)
    }
}

impl<T: BuilderType> array::ArrayBuilder for ColumnBuilder<T>
where
    T: Send + Sync + 'static,
    NativeOf<T>: Send + Sync,
    BuilderOf<T>: array::ArrayBuilder,
{
    macros::delegate_array_builder! { builder }
}
