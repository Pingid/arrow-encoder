use super::BoxedBuilder;
use crate::arrow::array;
use crate::arrow::datatypes::Field;
use crate::arrow::error::ArrowError;
use crate::types::BuilderAppend;
use std::sync::Arc;

macro_rules! declare_var_list_builder {
    ($name:ident, $arrow:ident) => {
        #[derive(Debug)]
        pub struct $name<T: array::ArrayBuilder> {
            builder: array::$arrow<BoxedBuilder<T>>,
        }

        impl<T: BuilderAppend + array::ArrayBuilder> $name<T> {
            pub fn with_capacity(capacity: usize, values: T) -> Self {
                Self {
                    builder: array::$arrow::with_capacity(BoxedBuilder::new(values), capacity),
                }
            }

            pub fn with_field(mut self, field: Arc<Field>) -> Self {
                self.builder = self.builder.with_field(field);
                self
            }
        }

        impl<T: BuilderAppend + array::ArrayBuilder> BuilderAppend for $name<T> {
            type Native = Vec<Option<<T as BuilderAppend>::Native>>;

            fn append(&mut self, state: Option<Self::Native>) -> Result<(), ArrowError> {
                match state {
                    Some(items) => {
                        for item in items.into_iter() {
                            self.builder.values().append(item)?;
                        }
                        self.builder.append(true);
                    }
                    None => self.builder.append(false),
                };
                Ok(())
            }
        }

        impl<T: array::ArrayBuilder> array::ArrayBuilder for $name<T> {
            fn len(&self) -> usize {
                array::ArrayBuilder::len(&self.builder)
            }
            fn is_empty(&self) -> bool {
                array::ArrayBuilder::is_empty(&self.builder)
            }
            fn finish(&mut self) -> array::ArrayRef {
                array::ArrayBuilder::finish(&mut self.builder)
            }
            fn finish_cloned(&self) -> array::ArrayRef {
                array::ArrayBuilder::finish_cloned(&self.builder)
            }
            fn as_any(&self) -> &dyn std::any::Any {
                array::ArrayBuilder::as_any(&self.builder)
            }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                array::ArrayBuilder::as_any_mut(&mut self.builder)
            }
            fn into_box_any(self: Box<Self>) -> Box<dyn std::any::Any> {
                array::ArrayBuilder::into_box_any(Box::new(self.builder))
            }
        }
    };
}

declare_var_list_builder!(ListBuilder, ListBuilder);
declare_var_list_builder!(LargeListBuilder, LargeListBuilder);

#[derive(Debug)]
pub struct FixedSizeListBuilder<T: array::ArrayBuilder> {
    builder: array::FixedSizeListBuilder<BoxedBuilder<T>>,
    size: i32,
}

impl<T: BuilderAppend + array::ArrayBuilder> FixedSizeListBuilder<T> {
    pub fn with_capacity(capacity: usize, size: i32, values: T) -> Self {
        Self {
            builder: array::FixedSizeListBuilder::with_capacity(
                BoxedBuilder::new(values),
                size,
                capacity,
            ),
            size,
        }
    }

    pub fn with_field(mut self, field: Arc<Field>) -> Self {
        self.builder = self.builder.with_field(field);
        self
    }
}

impl<T: BuilderAppend + array::ArrayBuilder> BuilderAppend for FixedSizeListBuilder<T> {
    type Native = Vec<Option<<T as BuilderAppend>::Native>>;

    fn append(&mut self, state: Option<Self::Native>) -> Result<(), ArrowError> {
        match state {
            Some(items) => {
                for item in items.into_iter() {
                    self.builder.values().append(item)?;
                }
                self.builder.append(true);
            }
            None => {
                // arrow's fixed-size-list builder requires exactly `size` child
                // values per row, even for a null row — pad with nulls.
                for _ in 0..self.size {
                    self.builder.values().append(None)?;
                }
                self.builder.append(false);
            }
        };
        Ok(())
    }
}

impl<T: array::ArrayBuilder> array::ArrayBuilder for FixedSizeListBuilder<T> {
    fn len(&self) -> usize {
        array::ArrayBuilder::len(&self.builder)
    }
    fn is_empty(&self) -> bool {
        array::ArrayBuilder::is_empty(&self.builder)
    }
    fn finish(&mut self) -> array::ArrayRef {
        array::ArrayBuilder::finish(&mut self.builder)
    }
    fn finish_cloned(&self) -> array::ArrayRef {
        array::ArrayBuilder::finish_cloned(&self.builder)
    }
    fn as_any(&self) -> &dyn std::any::Any {
        array::ArrayBuilder::as_any(&self.builder)
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        array::ArrayBuilder::as_any_mut(&mut self.builder)
    }
    fn into_box_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        array::ArrayBuilder::into_box_any(Box::new(self.builder))
    }
}
