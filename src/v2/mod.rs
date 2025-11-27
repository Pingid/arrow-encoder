mod arrow_array;
mod backend;
mod buffer;
mod encode;

pub use arrow_array::*;
pub use backend::*;
pub use buffer::*;
pub use encode::*;

/// Consumer api examples
#[cfg(test)]
mod tests {
    use arrow::datatypes::{DataType, Field, Schema};
    use serde_json::json;

    #[test]
    fn json_encode_arrow_record_batch() {
        let rows = vec![
            json!({ "name": "John", "age": 30 }),
            json!({ "name": "Jane", "age": 25 }),
            json!({ "name": "Jim", "age": 35 }),
        ];

        let schema = Schema::new(vec![
            Field::new("name", DataType::Utf8, true),
            Field::new("age", DataType::Int64, true),
        ]);

        let mut encoder = JsonEncoder::from_schema(schema).coerce_policy(JsonCastPolicy);
        let batches = RecordBatchEncoder::new(encoder, 1 /* batch size */);
        for row in rows.into_iter() {
            if let Ok(Some(batch)) = batch_iter.append_row(&row) {
                println!("Batch: {:?}", batch);
            }
        }
        let last = batches.finish();
        println!("Last batch: {:?}", last);
    }
}
