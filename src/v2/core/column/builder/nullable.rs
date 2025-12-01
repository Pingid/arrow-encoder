// src/v2/core/column/builder/nullable.rs
use super::{BufferKind, ColumnBuffer, ValueStorage};

#[derive(Debug)]
pub struct NullableBuilder<S: ValueStorage> {
    storage: S,
    validity: Vec<bool>,
}

impl<S> Default for NullableBuilder<S>
where S: ValueStorage + Default
{
    fn default() -> Self {
        Self {
            storage: S::default(),
            validity: Vec::new(),
        }
    }
}

impl<S> NullableBuilder<S>
where S: ValueStorage + Into<BufferKind>
{
    pub fn with_capacity(rows: usize, value_hint: usize) -> Self {
        Self {
            storage: S::with_capacity(rows, value_hint),
            validity: Vec::with_capacity(rows),
        }
    }

    #[inline]
    pub fn append(&mut self, v: Option<S::Item>) {
        match v {
            Some(x) => self.append_some(x),
            None => self.append_null(),
        }
    }

    #[inline]
    pub fn append_some(&mut self, v: S::Item) {
        self.storage.push(v);
        self.validity.push(true);
    }

    #[inline]
    pub fn append_null(&mut self) {
        self.validity.push(false);
        self.storage.push_null();
    }

    pub fn len(&self) -> usize {
        self.validity.len()
    }

    pub fn finish(self) -> ColumnBuffer {
        ColumnBuffer {
            kind: self.storage.into(),
            validity: self.validity,
        }
    }
}
