use crate::arrow::datatypes::DataType;
use crate::arrow::error::ArrowError;

mod builder;
pub(crate) mod field;
pub mod macros;
pub mod value;

pub use builder::{AnyBuilder, IntervalState};
pub use field::*;
pub use value::AnyValue;

pub trait BuilderType: Sized {
    type Builder: BuilderAppend;
    fn create_builder(&self, capacity: usize) -> Self::Builder;
}

pub trait BuilderAppend {
    type Native;

    fn append(&mut self, state: Option<Self::Native>) -> Result<(), ArrowError>;
}

pub type BuilderOf<T> = <T as BuilderType>::Builder;
pub type NativeOf<T> = <BuilderOf<T> as BuilderAppend>::Native;

// ---------------- DataType impl --------------------------
impl BuilderType for DataType {
    type Builder = AnyBuilder;
    fn create_builder(&self, capacity: usize) -> Self::Builder {
        AnyType::from(self).create_builder(capacity)
    }
}
