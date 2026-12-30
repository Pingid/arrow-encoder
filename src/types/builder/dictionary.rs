use crate::arrow::array::builder::GenericByteDictionaryBuilder;
use crate::arrow::datatypes::{ArrowDictionaryKeyType, ByteArrayType};

// pub struct GenericByteDictionaryBuilder<K, T>
// where
//     K: ArrowDictionaryKeyType,
//     T: ByteArrayType,
// {

pub struct DictionaryBuilder<K, T>
where
    K: ArrowDictionaryKeyType,
    T: ByteArrayType,
{
    builder: GenericByteDictionaryBuilder<K, T>,
}

// impl<K, T> DictionaryBuilder<K, T>
// where
//     K: ArrowDictionaryKeyType,
//     T: ByteArrayType,

// macro_rules! with_prim_type_variants {
//     ($(types:tt)*) => {
//         $macro!( $($args),* {
//             [Int8],
//             [Int16],
//             [Int32],
//             [Int64],
//             [UInt8],
//             [UInt16],
//             [UInt32],
//             [UInt64],
//             [Float16],
//             [Float32],
//             [Float64],
//             [Timestamp],
//             [Date32],
//             [Date64],
//             [Time32],
//             [Time64],
//             [Interval],
//             [Duration],
//         });
//     };
// }

// pub(crate) use with_prim_type_variants;
