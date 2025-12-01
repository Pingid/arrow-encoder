use std::collections::HashMap;

use super::{
    CoerceError, CoercePolicy, ColumnBuilder, ColumnOutput, ColumnValues, PathSegment, SourceValue,
};

/// Builder for a `List<T>` column.
#[derive(Debug, Clone)]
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

    pub fn append_null(&mut self) {
        // For null lists, we push the same offset (empty list)
        let last = *self.offsets.last().unwrap();
        self.offsets.push(last);
        self.validity.push(false);
        // No need to append to child values since it's an empty list
    }

    pub fn append_raw<P: CoercePolicy>(
        &mut self, policy: &P, raw: SourceValue<'_>,
    ) -> Result<(), CoerceError> {
        match raw {
            SourceValue::Null => {
                self.append_null();
                Ok(())
            }
            SourceValue::List(items) => {
                let mut count = 0_i32;
                for (idx, item) in items.into_iter().enumerate() {
                    self.values
                        .append_raw(policy, item)
                        .map_err(|e| e.at(PathSegment::Index(idx)))?;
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

    pub fn finish(&mut self) -> ColumnOutput {
        let offset_len = self.offsets.len();
        let offsets = std::mem::replace(&mut self.offsets, Vec::with_capacity(offset_len));
        self.offsets.push(0);
        let validity_len = self.validity.len();
        let validity = std::mem::replace(&mut self.validity, Vec::with_capacity(validity_len));
        ColumnOutput {
            kind: ColumnValues::List {
                offsets,
                values: Box::new(self.values.finish()),
            },
            validity,
        }
    }
}

/// Builder for a struct column.
///
/// Stores child columns in *schema* order; field names only exist here so we
/// can route row values correctly. The final `BufferKind::Struct` doesn't need names.
#[derive(Debug, Clone)]
pub struct StructBuilder {
    field_names: Vec<String>,
    fields: Vec<ColumnBuilder>,
    validity: Vec<bool>,
}

impl StructBuilder {
    pub fn new(field_names: Vec<String>, fields: Vec<ColumnBuilder>, rows_hint: usize) -> Self {
        assert_eq!(field_names.len(), fields.len());

        Self {
            field_names,
            fields,
            validity: Vec::with_capacity(rows_hint),
        }
    }

    pub fn len(&self) -> usize {
        self.validity.len()
    }

    pub fn append_null(&mut self) {
        self.validity.push(false);
        // CRITICAL: Keep children in sync!
        for col in &mut self.fields {
            col.append_null();
        }
    }

    pub fn append_raw<P: CoercePolicy>(
        &mut self, policy: &P, raw: SourceValue<'_>,
    ) -> Result<(), CoerceError> {
        match raw {
            SourceValue::Null => {
                self.append_null();
                Ok(())
            }
            SourceValue::Struct(entries) => {
                // map row values by name for easy lookup
                let map: HashMap<&str, &SourceValue<'_>> =
                    entries.iter().map(|(name, v)| (*name, v)).collect();

                // for each struct field in schema order, append raw or null
                for (name, col) in self.field_names.iter().zip(self.fields.iter_mut()) {
                    let raw_field = map
                        .get(name.as_str())
                        .map(|v| (*v).clone())
                        .unwrap_or(SourceValue::Null);
                    col.append_raw(policy, raw_field)
                        .map_err(|e| e.at(PathSegment::Field(name.clone())))?;
                }

                // mark struct itself valid
                self.validity.push(true);
                Ok(())
            }
            other => Err(CoerceError::mismatch("struct", &other)),
        }
    }

    pub fn finish(&mut self) -> ColumnOutput {
        let validity_len = self.validity.len();
        let validity = std::mem::replace(&mut self.validity, Vec::with_capacity(validity_len));
        let fields = self.fields.iter_mut().map(|c| c.finish()).collect();
        ColumnOutput {
            kind: ColumnValues::Struct { fields },
            validity,
        }
    }
}
