// src/v2/core/column/builder/storage.rs
use super::BufferKind;
use crate::v2::core::{DurationNano, TimestampNano};

pub trait ValueStorage {
    type Item;

    fn with_capacity(rows: usize, value_hint: usize) -> Self;
    fn push(&mut self, v: Self::Item);
    fn push_null(&mut self) {}
}

#[derive(Debug, Default, Clone, Copy)]
pub struct NullStorage;

impl ValueStorage for NullStorage {
    type Item = ();

    fn with_capacity(_rows: usize, _value_hint: usize) -> Self {
        NullStorage
    }

    fn push(&mut self, _v: ()) {}
}

impl From<NullStorage> for BufferKind {
    fn from(_: NullStorage) -> BufferKind {
        BufferKind::Null
    }
}

#[derive(Debug)]
pub struct PrimitiveStorage<T>(pub Vec<T>);

impl<T> Default for PrimitiveStorage<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T> ValueStorage for PrimitiveStorage<T> {
    type Item = T;

    fn with_capacity(rows: usize, _value_hint: usize) -> Self {
        Self(Vec::with_capacity(rows))
    }

    fn push(&mut self, v: Self::Item) {
        self.0.push(v);
    }
}

macro_rules! primitive_buffer_kind {
    ($($variant:ident => $type:ty),* $(,)?) => {
        $(
            impl From<PrimitiveStorage<$type>> for BufferKind {
                fn from(s: PrimitiveStorage<$type>) -> BufferKind {
                    BufferKind::$variant(s.0)
                }
            }
        )*
    };
}

primitive_buffer_kind!(
    Boolean => bool,
    Int8 => i8,
    Int16 => i16,
    Int32 => i32,
    Int64 => i64,
    UInt8 => u8,
    UInt16 => u16,
    UInt32 => u32,
    UInt64 => u64,
    Float32 => f32,
    Float64 => f64,
    Timestamp => TimestampNano,
    Duration => DurationNano,
);

#[derive(Debug)]
pub struct SliceStorage {
    pub offsets: Vec<i32>,
    pub values: Vec<u8>,
}

impl Default for SliceStorage {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            values: Vec::new(),
        }
    }
}

impl ValueStorage for SliceStorage {
    type Item = Vec<u8>;

    fn with_capacity(rows: usize, bytes_hint: usize) -> Self {
        let mut offsets = Vec::with_capacity(rows + 1);
        offsets.push(0);
        Self {
            offsets,
            values: Vec::with_capacity(bytes_hint),
        }
    }

    fn push(&mut self, s: Vec<u8>) {
        self.values.extend_from_slice(&s);
        let last = *self.offsets.last().unwrap();
        self.offsets.push(last + s.len() as i32);
    }
}

impl From<SliceStorage> for BufferKind {
    fn from(s: SliceStorage) -> BufferKind {
        BufferKind::Slice {
            offsets: s.offsets,
            values: s.values,
        }
    }
}
