// src/v2/core/column/nested.rs
use std::collections::HashMap;

use super::{BufferKind, CastPolicy, CoerceError, ColumnBuffer, ColumnBuilder};
use crate::v2::core::RawValue;

/// Builder for a `List<T>` column.
#[derive(Debug)]
pub struct ListBuilder {
    offsets: Vec<i32>,
    validity: Vec<bool>,
    values: Box<ColumnBuilder>, // child builder
}

impl ListBuilder {
    pub fn new(child: ColumnBuilder, rows_hint: usize) -> Self {
        let mut offsets = Vec::with_capacity(rows_hint + 1);
        offsets.push(0);
        Self {
            offsets,
            validity: Vec::with_capacity(rows_hint),
            values: Box::new(child),
        }
    }

    pub fn len(&self) -> usize {
        self.validity.len()
    }

    pub fn append_raw<P: CastPolicy>(
        &mut self, policy: &P, raw: RawValue<'_>,
    ) -> Result<(), CoerceError> {
        match raw {
            RawValue::Null => {
                let last = *self.offsets.last().unwrap();
                self.offsets.push(last);
                self.validity.push(false);
                Ok(())
            }
            RawValue::List(items) => {
                let mut count = 0_i32;
                for item in items {
                    self.values.append_raw(policy, item)?;
                    count += 1;
                }
                let last = *self.offsets.last().unwrap();
                self.offsets.push(last + count);
                self.validity.push(true);
                Ok(())
            }
            other => Err(CoerceError::mismatch("list", &other)),
        }
    }

    pub fn finish(self) -> ColumnBuffer {
        ColumnBuffer {
            kind: BufferKind::List {
                offsets: self.offsets,
                values: Box::new(self.values.finish()),
            },
            validity: self.validity,
        }
    }
}

/// Builder for a struct column.
///
/// Stores child columns in *schema* order; field names only exist here so we
/// can route row values correctly. The final `BufferKind::Struct` doesn’t need names.
#[derive(Debug)]
pub struct StructBuilder {
    field_names: Vec<String>,
    fields: Vec<ColumnBuilder>,
    validity: Vec<bool>,
    name_to_index: HashMap<String, usize>,
}

impl StructBuilder {
    pub fn new(field_names: Vec<String>, fields: Vec<ColumnBuilder>, rows_hint: usize) -> Self {
        assert_eq!(field_names.len(), fields.len());
        let name_to_index = field_names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), i))
            .collect();

        Self {
            field_names,
            fields,
            validity: Vec::with_capacity(rows_hint),
            name_to_index,
        }
    }

    pub fn len(&self) -> usize {
        self.validity.len()
    }

    pub fn append_raw<P: CastPolicy>(
        &mut self, policy: &P, raw: RawValue<'_>,
    ) -> Result<(), CoerceError> {
        match raw {
            RawValue::Null => {
                // entire struct is null: don't append to child fields, just mark null.
                self.validity.push(false);
                Ok(())
            }
            RawValue::Struct(entries) => {
                // map row values by name for easy lookup
                let map: HashMap<&str, &RawValue<'_>> =
                    entries.iter().map(|(name, v)| (*name, v)).collect();

                // for each struct field in schema order, append raw or null
                for (name, col) in self.field_names.iter().zip(self.fields.iter_mut()) {
                    let raw_field = map.get(name.as_str()).copied().unwrap_or(&RawValue::Null);
                    col.append_raw(policy, raw_field.clone())?;
                }

                // mark struct itself valid
                self.validity.push(true);
                Ok(())
            }
            other => Err(CoerceError::mismatch("struct", &other)),
        }
    }

    pub fn finish(self) -> ColumnBuffer {
        let fields = self.fields.into_iter().map(|c| c.finish()).collect();
        ColumnBuffer {
            kind: BufferKind::Struct { fields },
            validity: self.validity,
        }
    }
}
