use super::{ColumnValues, DurationNano, TemporalNano};

pub trait ValueStorage {
    type Item;

    fn with_capacity(rows: usize, value_hint: usize) -> Self;
    fn push(&mut self, v: Self::Item);
    fn push_null(&mut self) {}
}

pub trait FinishableStorage {
    fn finish(&mut self) -> ColumnValues;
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

impl FinishableStorage for NullStorage {
    fn finish(&mut self) -> ColumnValues {
        ColumnValues::Null
    }
}

#[derive(Debug, Clone)]
pub struct PrimitiveStorage<T>(pub Vec<T>);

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
            impl FinishableStorage for PrimitiveStorage<$type> {
                fn finish(&mut self) -> ColumnValues {
                    let len = self.0.len();
                    let items = std::mem::replace(&mut self.0, Vec::with_capacity(len));
                    ColumnValues::$variant(items)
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
    Timestamp => TemporalNano,
    Duration => DurationNano,
);

#[derive(Debug, Clone)]
pub enum SliceStorage {
    Utf8 { offsets: Vec<i32>, values: Vec<u8> },
    Binary { offsets: Vec<i32>, values: Vec<u8> },
}

impl Default for SliceStorage {
    fn default() -> Self {
        // Default to Utf8
        Self::Utf8 {
            offsets: vec![0],
            values: Vec::new(),
        }
    }
}

impl SliceStorage {
    pub fn utf8() -> Self {
        Self::Utf8 {
            offsets: vec![0],
            values: Vec::new(),
        }
    }

    pub fn binary() -> Self {
        Self::Binary {
            offsets: vec![0],
            values: Vec::new(),
        }
    }

    pub fn utf8_with_capacity(rows: usize, bytes_hint: usize) -> Self {
        let mut offsets = Vec::with_capacity(rows + 1);
        offsets.push(0);
        Self::Utf8 {
            offsets,
            values: Vec::with_capacity(bytes_hint),
        }
    }

    pub fn binary_with_capacity(rows: usize, bytes_hint: usize) -> Self {
        let mut offsets = Vec::with_capacity(rows + 1);
        offsets.push(0);
        Self::Binary {
            offsets,
            values: Vec::with_capacity(bytes_hint),
        }
    }
}

impl ValueStorage for SliceStorage {
    type Item = Vec<u8>;

    fn with_capacity(rows: usize, bytes_hint: usize) -> Self {
        // Default to Utf8
        Self::utf8_with_capacity(rows, bytes_hint)
    }

    fn push(&mut self, s: Vec<u8>) {
        match self {
            Self::Utf8 { offsets, values } | Self::Binary { offsets, values } => {
                values.extend_from_slice(&s);
                let last = *offsets.last().unwrap();
                offsets.push(last + s.len() as i32);
            }
        }
    }
}

impl FinishableStorage for SliceStorage {
    fn finish(&mut self) -> ColumnValues {
        match self {
            Self::Utf8 { offsets, values } => {
                let len = offsets.len();
                let offsets_vec = std::mem::replace(offsets, Vec::with_capacity(len));
                offsets.push(0);
                let values_vec = std::mem::replace(values, Vec::with_capacity(len));
                ColumnValues::Utf8 {
                    offsets: offsets_vec,
                    values: values_vec,
                }
            }
            Self::Binary { offsets, values } => {
                let len = offsets.len();
                let offsets_vec = std::mem::replace(offsets, Vec::with_capacity(len));
                offsets.push(0);
                let values_vec = std::mem::replace(values, Vec::with_capacity(len));
                ColumnValues::Binary {
                    offsets: offsets_vec,
                    values: values_vec,
                }
            }
        }
    }
}
