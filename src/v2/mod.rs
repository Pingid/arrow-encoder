mod backend;
mod buffer;
mod core;
mod encode;
mod source;

pub use backend::*;
pub use buffer::*;
pub use encode::*;
pub use source::*;

/// Consumer api examples
#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::{DataType, Field, Schema};
    use serde_json::json;

    use super::*;

    #[test]
    fn json_encode_arrow_record_batch() {
        let rows = vec![
            json!({ "name": "John", "age": 30 }),
            json!({ "name": "Jane", "age": 25 }),
            json!({ "name": "Jim", "age": 35 }),
        ];

        let schema = Arc::new(Schema::new(vec![
            Field::new("name", DataType::Utf8, true),
            Field::new("age", DataType::Int64, true),
        ]));

        let encoder = JsonEncoder::from_schema(&schema);
        let batcher = ArrowRecordBatcher::new(schema, 1);
        let mut batches = BatchEncode::new(encoder, batcher);
        for row in rows.into_iter() {
            match batches.append_row(&row) {
                Ok(Some(batch)) => println!("Batch: {:?}", batch),
                Ok(None) => (),
                Err(e) => panic!("Error: {:?}", e),
            }
        }
    }
}
