use crate::arrow::array::builder::{NullBufferBuilder, StringDictionaryBuilder};
use crate::arrow::array::{self, Array, MapArray, StructArray};
use crate::arrow::datatypes::{
    DataType, Field, Fields, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use crate::arrow::error::ArrowError;
use crate::types::BuilderAppend;
use crate::types::{AnyBuilder, AnyValue};
use std::sync::Arc;

#[derive(Debug)]
pub struct StructBuilder {
    fields: Fields,
    builders: Vec<AnyBuilder>,
    nulls: NullBufferBuilder,
}

impl StructBuilder {
    pub fn new(fields: Fields, builders: Vec<AnyBuilder>) -> Self {
        assert_eq!(
            fields.len(),
            builders.len(),
            "struct fields/builders mismatch"
        );
        Self {
            fields,
            builders,
            nulls: NullBufferBuilder::new(0),
        }
    }
}

impl BuilderAppend for StructBuilder {
    type Native = Vec<Option<AnyValue>>;

    fn append(&mut self, state: Option<Self::Native>) -> Result<(), ArrowError> {
        match state {
            Some(fields) => {
                assert_eq!(fields.len(), self.builders.len(), "struct state arity");
                for (builder, field) in self.builders.iter_mut().zip(fields) {
                    builder.append(field)?;
                }
                self.nulls.append(true);
            }
            None => {
                // A null struct row must still pad every child builder so
                // their lengths stay in step with the null buffer.
                for builder in self.builders.iter_mut() {
                    builder.append(None)?;
                }
                self.nulls.append(false);
            }
        };
        Ok(())
    }
}

impl array::ArrayBuilder for StructBuilder {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
    fn into_box_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
    fn len(&self) -> usize {
        self.nulls.len()
    }
    fn finish(&mut self) -> array::ArrayRef {
        if self.fields.is_empty() {
            return Arc::new(StructArray::new_empty_fields(
                self.len(),
                self.nulls.finish(),
            ));
        }
        let arrays = self
            .builders
            .iter_mut()
            .map(|b| array::ArrayBuilder::finish(b))
            .collect();
        let nulls = self.nulls.finish();
        Arc::new(StructArray::new(self.fields.clone(), arrays, nulls))
    }
    fn finish_cloned(&self) -> array::ArrayRef {
        if self.fields.is_empty() {
            return Arc::new(StructArray::new_empty_fields(
                self.len(),
                self.nulls.finish_cloned(),
            ));
        }
        let arrays = self
            .builders
            .iter()
            .map(|b| array::ArrayBuilder::finish_cloned(b))
            .collect();
        Arc::new(StructArray::new(
            self.fields.clone(),
            arrays,
            self.nulls.finish_cloned(),
        ))
    }
}

#[allow(dead_code)] // dictionary support is deferred
pub enum DictionaryBuilder {
    I8(StringDictionaryBuilder<Int8Type>),
    I16(StringDictionaryBuilder<Int16Type>),
    I32(StringDictionaryBuilder<Int32Type>),
    I64(StringDictionaryBuilder<Int64Type>),
    U8(StringDictionaryBuilder<UInt8Type>),
    U16(StringDictionaryBuilder<UInt16Type>),
    U32(StringDictionaryBuilder<UInt32Type>),
    U64(StringDictionaryBuilder<UInt64Type>),
}

macro_rules! dict_match {
    ($self:expr, $b:ident => $body:expr) => {
        match $self {
            DictionaryBuilder::I8($b) => $body,
            DictionaryBuilder::I16($b) => $body,
            DictionaryBuilder::I32($b) => $body,
            DictionaryBuilder::I64($b) => $body,
            DictionaryBuilder::U8($b) => $body,
            DictionaryBuilder::U16($b) => $body,
            DictionaryBuilder::U32($b) => $body,
            DictionaryBuilder::U64($b) => $body,
        }
    };
}

impl std::fmt::Debug for DictionaryBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DictionaryBuilder::I8(_) => write!(f, "DictionaryBuilder::I8"),
            DictionaryBuilder::I16(_) => write!(f, "DictionaryBuilder::I16"),
            DictionaryBuilder::I32(_) => write!(f, "DictionaryBuilder::I32"),
            DictionaryBuilder::I64(_) => write!(f, "DictionaryBuilder::I64"),
            DictionaryBuilder::U8(_) => write!(f, "DictionaryBuilder::U8"),
            DictionaryBuilder::U16(_) => write!(f, "DictionaryBuilder::U16"),
            DictionaryBuilder::U32(_) => write!(f, "DictionaryBuilder::U32"),
            DictionaryBuilder::U64(_) => write!(f, "DictionaryBuilder::U64"),
        }
    }
}

#[allow(dead_code)] // dictionary support is deferred
impl DictionaryBuilder {
    pub fn with_capacity(key_type: &DataType, capacity: usize) -> Self {
        let (k, v, d) = (capacity, capacity, capacity);
        match key_type {
            DataType::Int8 => Self::I8(StringDictionaryBuilder::with_capacity(k, v, d)),
            DataType::Int16 => Self::I16(StringDictionaryBuilder::with_capacity(k, v, d)),
            DataType::Int32 => Self::I32(StringDictionaryBuilder::with_capacity(k, v, d)),
            DataType::Int64 => Self::I64(StringDictionaryBuilder::with_capacity(k, v, d)),
            DataType::UInt8 => Self::U8(StringDictionaryBuilder::with_capacity(k, v, d)),
            DataType::UInt16 => Self::U16(StringDictionaryBuilder::with_capacity(k, v, d)),
            DataType::UInt32 => Self::U32(StringDictionaryBuilder::with_capacity(k, v, d)),
            DataType::UInt64 => Self::U64(StringDictionaryBuilder::with_capacity(k, v, d)),
            other => panic!("unsupported dictionary key type: {:?}", other),
        }
    }
}

impl BuilderAppend for DictionaryBuilder {
    type Native = String;

    fn append(&mut self, state: Option<Self::Native>) -> Result<(), ArrowError> {
        match state {
            Some(v) => {
                dict_match!(self, b => {
                    b.append(v).expect("dictionary key overflow");
                });
            }
            None => dict_match!(self, b => b.append_null()),
        };
        Ok(())
    }
}

impl array::ArrayBuilder for DictionaryBuilder {
    fn as_any(&self) -> &dyn std::any::Any {
        dict_match!(self, b => array::ArrayBuilder::as_any(b))
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        dict_match!(self, b => array::ArrayBuilder::as_any_mut(b))
    }
    fn into_box_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        dict_match!(*self, b => array::ArrayBuilder::into_box_any(Box::new(b)))
    }
    fn len(&self) -> usize {
        dict_match!(self, b => array::ArrayBuilder::len(b))
    }
    fn finish(&mut self) -> array::ArrayRef {
        dict_match!(self, b => Arc::new(b.finish()))
    }
    fn finish_cloned(&self) -> array::ArrayRef {
        dict_match!(self, b => Arc::new(b.finish_cloned()))
    }
}

#[derive(Debug)]
pub struct MapBuilder {
    builder: array::MapBuilder<array::StringBuilder, Box<AnyBuilder>>,
    entry_field: Arc<Field>,
    sorted: bool,
}

impl MapBuilder {
    pub fn new(
        builder: array::MapBuilder<array::StringBuilder, Box<AnyBuilder>>,
        entry_field: Arc<Field>,
        sorted: bool,
    ) -> Self {
        Self {
            builder,
            entry_field,
            sorted,
        }
    }

    fn rebuild(&self, map: MapArray) -> Result<MapArray, ArrowError> {
        MapArray::try_new(
            self.entry_field.clone(),
            map.offsets().clone(),
            map.entries().clone(),
            map.nulls().cloned(),
            self.sorted,
        )
    }
}

impl BuilderAppend for MapBuilder {
    // The value carries an `Option` so a null map value (`{"k": null}` with a
    // nullable value field) is representable; keys are always non-null utf8.
    type Native = Vec<(String, Option<AnyValue>)>;

    fn append(&mut self, state: Option<Self::Native>) -> Result<(), ArrowError> {
        match state {
            Some(entries) => {
                for (key, value) in entries {
                    self.builder.keys().append_value(key);
                    self.builder.values().append(value)?;
                }
                self.builder.append(true)?;
            }
            None => self.builder.append(false)?,
        };
        Ok(())
    }
}

impl array::ArrayBuilder for MapBuilder {
    fn as_any(&self) -> &dyn std::any::Any {
        &self.builder as &dyn std::any::Any
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        &mut self.builder as &mut dyn std::any::Any
    }
    fn into_box_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        Box::new(self.builder)
    }
    fn len(&self) -> usize {
        array::ArrayBuilder::len(&self.builder)
    }
    fn finish(&mut self) -> array::ArrayRef {
        array::ArrayBuilder::finish(&mut self.builder)
    }
    fn finish_cloned(&self) -> array::ArrayRef {
        let map = self.builder.finish_cloned();
        Arc::new(self.rebuild(map).expect("map entries match declared field"))
    }
}
