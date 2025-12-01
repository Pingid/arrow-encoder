use super::{ColumnOutput, FinishableStorage, ValueStorage};

#[derive(Debug, Clone)]
pub struct NullableBuilder<S: ValueStorage> {
    pub storage: S,
    pub validity: Vec<bool>,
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
where S: ValueStorage + FinishableStorage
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

    pub fn finish(&mut self) -> ColumnOutput {
        let len = self.validity.len();
        let validity = std::mem::replace(&mut self.validity, Vec::with_capacity(len));
        ColumnOutput {
            kind: self.storage.finish(),
            validity,
        }
    }
}
