use core::ops::ControlFlow::{Break, Continue};
use std::sync::Arc;

use crate::arrow::datatypes::{DataType, Field, FieldRef};
use crate::arrow::error::ArrowError;
use crate::encode::Codec;
use crate::encode::codec::{Dispatch, resolve};
use crate::encode::ctx::Origin;
use crate::types::AnyFieldBuilder;

/// A staging failure, classified so the [`Encoder`](super::Encoder) can turn it
/// into the right [`BatchError`](super::BatchError). A `Row` fault leaves every
/// column builder uncommitted, so the row is skippable and the batcher stays
/// reusable.
pub(crate) enum StageFault<E> {
    /// A coerce error, or a required field that no codec supplied. Skippable.
    Row { column: Arc<str>, source: E },
}

/// One column: its arrow builder (owning the staged value) plus the entry
/// method resolved for it at build time.
pub(crate) struct ColumnSlot<C: Codec> {
    builder: AnyFieldBuilder,
    dispatch: Dispatch<C>,
    /// Whether a row may leave this column null.
    nullable: bool,
    /// The field to look up in the row, if not the column's own.
    renamed: Option<Field>,
}

impl<C: Codec> ColumnSlot<C> {
    fn name(&self) -> Arc<str> {
        Arc::from(self.builder.field().name().as_str())
    }
}

/// Push-driven encoder core: one [`ColumnSlot`] per schema field, sharing a
/// single stateless [`Codec`]. This is the raw phase-split engine; row-count
/// batching and error policy live in [`Encoder`](super::Encoder).
pub(crate) struct Batcher<C: Codec> {
    codec: C,
    columns: Vec<ColumnSlot<C>>,
}

impl<C: Codec> Batcher<C> {
    /// Build a batcher, validating each field's `DataType` up front and
    /// returning an error (rather than panicking) on an unsupported type,
    /// invalid decimal precision/scale, or a malformed map entry.
    pub fn try_new<I>(codec: C, fields: I, capacity: usize) -> Result<Self, ArrowError>
    where
        I: IntoIterator<Item = FieldRef>,
    {
        let columns = fields
            .into_iter()
            .map(|field| {
                let builder = AnyFieldBuilder::try_from_field(field, capacity)?;
                let dispatch = resolve::<C>(&builder);
                // A `Null` column holds nothing but nulls, whatever its field says.
                let nullable = builder.is_nullable() || *builder.field().data_type() == DataType::Null;
                Ok(ColumnSlot { builder, dispatch, nullable, renamed: None })
            })
            .collect::<Result<_, ArrowError>>()?;
        Ok(Self { codec, columns })
    }

    /// Convert the codec, keeping the column builders and any rows in them.
    #[cfg(any(
        feature = "mysql-async",
        feature = "mysql-sqlx",
        feature = "mysql-sync",
        feature = "postgres-sqlx",
        feature = "sqlite-rusqlite",
        feature = "sqlite-sqlx"
    ))]
    pub(crate) fn map_codec<D: Codec>(self, f: impl FnOnce(C) -> D) -> Batcher<D> {
        let columns = self
            .columns
            .into_iter()
            .map(|ColumnSlot { builder, nullable, renamed, .. }| {
                let dispatch = resolve::<D>(&builder);
                ColumnSlot { builder, dispatch, nullable, renamed }
            })
            .collect();
        Batcher { codec: f(self.codec), columns }
    }

    /// Set the source name of every column for which `source` returns one, and
    /// return how many there were.
    pub(crate) fn rename(&mut self, mut source: impl FnMut(&str) -> Option<String>) -> usize {
        let mut count = 0;
        for slot in &mut self.columns {
            let field = slot.builder.field();
            if let Some(name) = source(field.name()) {
                slot.renamed = (name != *field.name()).then(|| field.clone().with_name(name));
                count += 1;
            }
        }
        count
    }
}

impl<C: Codec> Batcher<C>
where
    C::Error: From<ArrowError>,
{
    /// Phase 1: stage every column into its builder cell. On `Err` **no** column
    /// has been committed, so the row is skippable and the batcher is reusable
    /// (every column re-stages on the next row).
    pub(crate) fn stage_row(&mut self, row: &C::Row) -> Result<(), StageFault<C::Error>> {
        for (index, slot) in self.columns.iter_mut().enumerate() {
            let origin = Origin { index, renamed: slot.renamed.as_ref() };
            let handled = (slot.dispatch)(&self.codec, row, origin, &mut slot.builder)
                .map_err(|source| StageFault::Row { column: slot.name(), source })?;
            // Codecs needn't check nullability: a null that got through here would
            // only surface when the batch is built, losing every row in it.
            let problem = match handled {
                Break(()) if slot.nullable || slot.builder.is_staged() => continue,
                Break(()) => "null value in non-nullable field",
                Continue(()) if slot.nullable => {
                    slot.builder.set_null();
                    continue;
                }
                Continue(()) => "missing required field",
            };
            let name = slot.builder.field().name();
            return Err(StageFault::Row {
                column: slot.name(),
                source: ArrowError::InvalidArgumentError(format!("{problem}: {name}")).into(),
            });
        }
        Ok(())
    }

    /// Phase 2: flush staged cells into the arrow builders. A failure here is
    /// fatal — the builders may be ragged, so the batcher must be poisoned.
    pub(crate) fn commit_row(&mut self) -> Result<(), (Arc<str>, ArrowError)> {
        for slot in &mut self.columns {
            slot.builder.commit().map_err(|e| (slot.name(), e))?;
        }
        Ok(())
    }

    /// Finish all columns into their arrays, resetting the builders. Assembling
    /// them into a `RecordBatch` is the caller's job.
    pub(crate) fn finish_columns(&mut self) -> Vec<crate::arrow::array::ArrayRef> {
        self.columns.iter_mut().map(|slot| slot.builder.finish()).collect()
    }
}

/// Batch-free shortcuts for the codecs' own tests.
#[cfg(all(test, any(feature = "json", feature = "postgres-core")))]
impl<C: Codec> Batcher<C>
where
    C::Error: From<ArrowError>,
{
    pub fn new(codec: C, fields: Vec<FieldRef>, capacity: usize) -> Self {
        Self::try_new(codec, fields, capacity).unwrap()
    }

    pub fn push(&mut self, row: &C::Row) -> Result<(), C::Error> {
        match self.stage_row(row) {
            Ok(()) => {}
            Err(StageFault::Row { source, .. }) => return Err(source),
        }
        self.commit_row().map_err(|(_, e)| e.into())
    }

    pub fn finish(&mut self) -> Result<crate::arrow::array::RecordBatch, C::Error> {
        let fields: Vec<_> = self.columns.iter().map(|c| c.builder.field().clone()).collect();
        let schema = Arc::new(crate::arrow::datatypes::Schema::new(fields));
        crate::arrow::array::RecordBatch::try_new(schema, self.finish_columns()).map_err(Into::into)
    }
}
