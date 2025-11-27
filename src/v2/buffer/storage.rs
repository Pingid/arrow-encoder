use super::buffer::BufferKind;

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

    fn push(&mut self, _v: ()) {
        // nothing to store
    }
}

impl From<NullStorage> for BufferKind {
    fn from(s: NullStorage) -> BufferKind {
        BufferKind::Null
    }
}

pub struct PrimitiveStorage<T>(Vec<T>);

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
    I16 => i16,
    I32 => i32,
    I64 => i64,
    UI8 => u8,
    UI16 => u16,
    UI32 => u32,
    UI64 => u64,
    F16 => half::f16,
    F32 => f32,
    F64 => f64,
);

pub struct StrStorage {
    offsets: Vec<i32>,
    values: Vec<u8>,
}

impl Default for StrStorage {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            values: Vec::new(),
        }
    }
}

impl ValueStorage for StrStorage {
    type Item = String;

    fn with_capacity(rows: usize, bytes_hint: usize) -> Self {
        let mut offsets = Vec::with_capacity(rows + 1);
        offsets.push(0);
        Self {
            offsets,
            values: Vec::with_capacity(bytes_hint),
        }
    }

    fn push(&mut self, s: String) {
        self.values.extend_from_slice(s.as_bytes());
        let last = *self.offsets.last().unwrap();
        self.offsets.push(last + s.len() as i32);
    }
}

impl From<StrStorage> for BufferKind {
    fn from(s: StrStorage) -> BufferKind {
        BufferKind::Str {
            offsets: s.offsets,
            values: s.values,
        }
    }
}
