use crate::arrow::array;
use crate::arrow::datatypes::{
    BinaryViewType, ByteArrayType, ByteViewType, GenericBinaryType, GenericStringType,
    StringViewType,
};
use crate::arrow::error::ArrowError;
use crate::types::BuilderAppend;
use crate::types::macros;

pub struct BytesBuilder<T: ByteArrayType> {
    builder: array::GenericByteBuilder<T>,
}

impl<T: ByteArrayType> std::fmt::Debug for BytesBuilder<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BytesBuilder<{}>", std::any::type_name::<T>())
    }
}

impl<T: ByteArrayType> BytesBuilder<T> {
    pub fn with_capacity(capacity: usize, size_hint: usize) -> Self {
        Self {
            builder: array::GenericByteBuilder::with_capacity(capacity, size_hint),
        }
    }
}

impl<T: ByteArrayType> BuilderAppend for BytesBuilder<T> {
    type Native = Box<T::Native>;
    macros::builder_append_array_infallable!({ builder });
}

impl<T: ByteArrayType> array::ArrayBuilder for BytesBuilder<T> {
    macros::delegate_array_builder! { builder }
}

pub type BinaryBuilder = BytesBuilder<GenericBinaryType<i32>>;
pub type LargeBinaryBuilder = BytesBuilder<GenericBinaryType<i64>>;
pub type StringBuilder = BytesBuilder<GenericStringType<i32>>;
pub type LargeStringBuilder = BytesBuilder<GenericStringType<i64>>;

pub struct ByteViewBuilder<T: ByteViewType> {
    builder: array::GenericByteViewBuilder<T>,
}

impl<T: ByteViewType> std::fmt::Debug for ByteViewBuilder<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ByteViewBuilder<{}>", std::any::type_name::<T>())
    }
}

impl<T: ByteViewType> ByteViewBuilder<T> {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            builder: array::GenericByteViewBuilder::with_capacity(capacity),
        }
    }
}

impl<T: ByteViewType> BuilderAppend for ByteViewBuilder<T> {
    type Native = Box<T::Native>;
    macros::builder_append_array_infallable!({ builder });
}

impl<T: ByteViewType> array::ArrayBuilder for ByteViewBuilder<T> {
    macros::delegate_array_builder! { builder }
}

pub type BinaryViewBuilder = ByteViewBuilder<BinaryViewType>;
pub type StringViewBuilder = ByteViewBuilder<StringViewType>;

#[derive(Debug)]
pub struct FixedSizeBinaryBuilder {
    builder: array::FixedSizeBinaryBuilder,
}

impl FixedSizeBinaryBuilder {
    pub fn with_capacity(capacity: usize, byte_width: i32) -> Self {
        Self {
            builder: array::FixedSizeBinaryBuilder::with_capacity(capacity, byte_width),
        }
    }
}

impl BuilderAppend for FixedSizeBinaryBuilder {
    type Native = Vec<u8>;

    fn append(&mut self, state: Option<Self::Native>) -> Result<(), ArrowError> {
        match state {
            Some(v) => self.builder.append_value(v)?,
            None => self.builder.append_null(),
        };
        Ok(())
    }
}

// delegate_array_builder!(FixedSizeBinaryBuilder, builder);
impl array::ArrayBuilder for FixedSizeBinaryBuilder {
    macros::delegate_array_builder! { builder }
}
