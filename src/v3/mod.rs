mod encoding;
mod sources;
mod targets;

pub use encoding::*;
pub use sources::*;
pub use targets::*;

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

        let encoder = JsonRowEncoder::from_columns(&schema);
        let batcher = ArrowRecordBatcher::new(schema, 2);
        let mut batches = RowPipeline::new(encoder, batcher);
        for row in rows.into_iter() {
            match batches.append_row(&row) {
                Ok(Some(batch)) => println!("Batch: {:?}", batch),
                Ok(None) => (),
                Err(e) => panic!("Error: {:?}", e),
            }
        }
        panic!("Rows: {:?}", batches.finish());
    }
}
