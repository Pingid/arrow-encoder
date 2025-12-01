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

impl<T: Default> ValueStorage for PrimitiveStorage<T> {
    type Item = T;

    fn with_capacity(rows: usize, _value_hint: usize) -> Self {
        Self(Vec::with_capacity(rows))
    }

    fn push(&mut self, v: Self::Item) {
        self.0.push(v);
    }

    fn push_null(&mut self) {
        self.0.push(T::default());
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
    Decimal128 => i128,
);

#[derive(Debug, Clone)]
pub enum SliceStorage {
    Utf8 { offsets: Vec<i32>, values: Vec<u8> },
    Binary { offsets: Vec<i32>, values: Vec<u8> },
    LargeUtf8 { offsets: Vec<i64>, values: Vec<u8> },
    LargeBinary { offsets: Vec<i64>, values: Vec<u8> },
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

    pub fn large_utf8() -> Self {
        Self::LargeUtf8 {
            offsets: vec![0],
            values: Vec::new(),
        }
    }

    pub fn large_binary() -> Self {
        Self::LargeBinary {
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

    pub fn large_utf8_with_capacity(rows: usize, bytes_hint: usize) -> Self {
        let mut offsets = Vec::with_capacity(rows + 1);
        offsets.push(0);
        Self::LargeUtf8 {
            offsets,
            values: Vec::with_capacity(bytes_hint),
        }
    }

    pub fn large_binary_with_capacity(rows: usize, bytes_hint: usize) -> Self {
        let mut offsets = Vec::with_capacity(rows + 1);
        offsets.push(0);
        Self::LargeBinary {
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
            Self::LargeUtf8 { offsets, values } | Self::LargeBinary { offsets, values } => {
                values.extend_from_slice(&s);
                let last = *offsets.last().unwrap();
                offsets.push(last + s.len() as i64);
            }
        }
    }

    fn push_null(&mut self) {
        // Push same offset again to represent a zero-length null value
        match self {
            Self::Utf8 { offsets, .. } | Self::Binary { offsets, .. } => {
                let last = *offsets.last().unwrap();
                offsets.push(last);
            }
            Self::LargeUtf8 { offsets, .. } | Self::LargeBinary { offsets, .. } => {
                let last = *offsets.last().unwrap();
                offsets.push(last);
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
            Self::LargeUtf8 { offsets, values } => {
                let len = offsets.len();
                let offsets_vec = std::mem::replace(offsets, Vec::with_capacity(len));
                offsets.push(0);
                let values_vec = std::mem::replace(values, Vec::with_capacity(len));
                ColumnValues::LargeUtf8 {
                    offsets: offsets_vec,
                    values: values_vec,
                }
            }
            Self::LargeBinary { offsets, values } => {
                let len = offsets.len();
                let offsets_vec = std::mem::replace(offsets, Vec::with_capacity(len));
                offsets.push(0);
                let values_vec = std::mem::replace(values, Vec::with_capacity(len));
                ColumnValues::LargeBinary {
                    offsets: offsets_vec,
                    values: values_vec,
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct FixedSizeBinaryStorage {
    pub size: i32,
    pub values: Vec<u8>,
}

impl FixedSizeBinaryStorage {
    pub fn new(size: i32) -> Self {
        Self {
            size,
            values: Vec::new(),
        }
    }

    pub fn with_capacity(size: i32, rows: usize) -> Self {
        Self {
            size,
            values: Vec::with_capacity(rows * size as usize),
        }
    }
}

impl ValueStorage for FixedSizeBinaryStorage {
    type Item = Vec<u8>;

    fn with_capacity(_rows: usize, _value_hint: usize) -> Self {
        panic!(
            "FixedSizeBinaryStorage requires size parameter, use FixedSizeBinaryStorage::with_capacity(size, rows)"
        )
    }

    fn push(&mut self, v: Vec<u8>) {
        assert_eq!(
            v.len(),
            self.size as usize,
            "FixedSizeBinary value must be exactly {} bytes",
            self.size
        );
        self.values.extend_from_slice(&v);
    }

    fn push_null(&mut self) {
        self.values
            .extend(std::iter::repeat(0).take(self.size as usize));
    }
}

impl FinishableStorage for FixedSizeBinaryStorage {
    fn finish(&mut self) -> ColumnValues {
        let values = std::mem::take(&mut self.values);
        ColumnValues::FixedSizeBinary {
            size: self.size,
            values,
        }
    }
}
