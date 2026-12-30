use std::sync::Arc;

use serde_json::json;

use crate::arrow::array::{Array, BooleanArray, StringArray, UInt64Array};
use crate::arrow::datatypes::{DataType, Field, FieldRef, Schema};
use crate::codec::json::{JsonCodec, JsonEncodeError};
use crate::encode::{Batcher, Codec, Coerced, Ctx, Fallback};
use crate::types;

fn field(name: &str, dt: DataType, nullable: bool) -> FieldRef {
    Arc::new(Field::new(name, dt, nullable))
}

#[test]
fn encodes_supported_columns() {
    let fields = vec![
        field("flag", DataType::Boolean, true),
        field("count", DataType::UInt64, true),
        field("name", DataType::Utf8, true),
    ];
    let mut batcher = Batcher::new(JsonCodec::default(), fields, 8);

    batcher
        .push(&json!({ "flag": true, "count": 7, "name": "ada" }))
        .unwrap();
    batcher
        .push(&json!({ "flag": false, "count": 0, "name": "lin" }))
        .unwrap();

    let batch = batcher.finish().unwrap();
    assert_eq!(batch.num_rows(), 2);

    let flags = batch.column(0).as_any().downcast_ref::<BooleanArray>().unwrap();
    assert!(flags.value(0));
    assert!(!flags.value(1));

    let counts = batch.column(1).as_any().downcast_ref::<UInt64Array>().unwrap();
    assert_eq!(counts.value(0), 7);

    let names = batch.column(2).as_any().downcast_ref::<StringArray>().unwrap();
    assert_eq!(names.value(0), "ada");
}

#[test]
fn missing_nullable_field_becomes_null() {
    let fields = vec![field("flag", DataType::Boolean, true)];
    let mut batcher = Batcher::new(JsonCodec::default(), fields, 8);

    batcher.push(&json!({})).unwrap();

    let batch = batcher.finish().unwrap();
    let flags = batch.column(0).as_any().downcast_ref::<BooleanArray>().unwrap();
    assert!(flags.is_null(0));
}

#[test]
fn missing_required_field_errors() {
    let fields = vec![field("flag", DataType::Boolean, false)];
    let mut batcher = Batcher::new(JsonCodec::default(), fields, 8);

    let err = batcher.push(&json!({})).unwrap_err().to_string();
    assert!(err.contains("missing required field: flag"), "{err}");
}

#[test]
fn renamed_columns_read_other_source_fields() {
    use crate::encode::Encoder;

    let schema = Schema::new(vec![
        field("user_id", DataType::Int32, false),
        field("name", DataType::Utf8, false),
    ]);
    let row = [json!({"userId": 7, "name": "ada", "NAME": "ADA"})];
    let encode = |encoder: Encoder<JsonCodec>| {
        let batch = encoder.encode(&row).next().unwrap().unwrap();
        // Only the lookup changes, not the output.
        assert_eq!(batch.schema().as_ref(), &schema);
        let names = batch.column(1).as_any().downcast_ref::<StringArray>().unwrap();
        names.value(0).to_string()
    };
    let encoder = || Encoder::new(JsonCodec::default(), &schema).unwrap();

    assert_eq!(encode(encoder().rename("user_id", "userId").unwrap()), "ada");

    // A map and captured variables work.
    let map = std::collections::HashMap::from([("user_id", "userId"), ("name", "NAME")]);
    assert_eq!(encode(encoder().rename_all(|column| map[column].to_string())), "ADA");

    // The last rename wins, including back to the column's own name.
    let encoder = encoder().rename_all(|column| map[column].to_string());
    assert_eq!(encode(encoder.rename("name", "name").unwrap()), "ada");
}

#[test]
fn renaming_an_unknown_column_errors() {
    use crate::encode::Encoder;

    let schema = Schema::new(vec![field("a", DataType::Int32, true)]);
    let encoder = Encoder::new(JsonCodec::default(), &schema).unwrap();
    let err = encoder.rename("b", "c").err().unwrap();
    assert!(err.to_string().contains("'b'"), "{err}");
}

/// A codec that only knows how to fill a `Utf8` column with a constant, used to
/// show `Fallback` handing off cells the first codec defers on.
#[derive(Clone, Copy)]
struct ConstName(&'static str);

impl Codec for ConstName {
    type Row = serde_json::Value;
    type Error = JsonEncodeError;
    type Source<'r> = &'r serde_json::Value;

    fn locate<'r>(&self, _field: &Field, row: &'r Self::Row) -> Option<Self::Source<'r>> {
        Some(row)
    }

    fn coerce_utf8<'r>(
        &self,
        _src: Self::Source<'r>,
        ctx: &mut Ctx<'_, types::Utf8>,
    ) -> Coerced<JsonEncodeError> {
        Ok(ctx.set(self.0.into()))
    }
}

#[test]
fn fallback_defers_to_second_codec() {
    let fields = vec![
        field("flag", DataType::Boolean, true),
        field("name", DataType::Utf8, true),
    ];
    // JSON handles `flag`; it has no coercion staged for `name` when absent, so
    // it defers and ConstName fills it.
    let codec = Fallback::new(JsonCodec::default(), ConstName("fallback"));
    let mut batcher = Batcher::new(codec, fields, 8);

    batcher.push(&json!({ "flag": true })).unwrap();

    let batch = batcher.finish().unwrap();
    let names = batch.column(1).as_any().downcast_ref::<StringArray>().unwrap();
    assert_eq!(names.value(0), "fallback");
}

#[test]
fn encodes_nested_and_typed_columns() {
    use crate::arrow::array::{Decimal128Array, ListArray, StructArray};
    use crate::arrow::datatypes::{Fields, TimeUnit};

    let tags_item = field("item", DataType::Int32, true);
    let point = Fields::from(vec![
        Field::new("x", DataType::Int32, false),
        Field::new("y", DataType::Int32, true),
    ]);
    let fields = vec![
        field("tags", DataType::List(tags_item), true),
        field("point", DataType::Struct(point), true),
        field("price", DataType::Decimal128(10, 2), true),
        field("ts", DataType::Timestamp(TimeUnit::Millisecond, None), true),
    ];
    let mut batcher = Batcher::new(JsonCodec::default(), fields, 8);

    batcher
        .push(&json!({
            "tags": [1, null, 3],
            "point": { "x": 4, "y": 5 },
            "price": "12.34",
            "ts": "1970-01-01T00:00:01Z",
        }))
        .unwrap();

    let batch = batcher.finish().unwrap();
    assert_eq!(batch.num_rows(), 1);

    let tags = batch.column(0).as_any().downcast_ref::<ListArray>().unwrap();
    let first = tags.value(0);
    let ints = first.as_any().downcast_ref::<crate::arrow::array::Int32Array>().unwrap();
    assert_eq!(ints.len(), 3);
    assert_eq!(ints.value(0), 1);
    assert!(ints.is_null(1));
    assert_eq!(ints.value(2), 3);

    let point = batch.column(1).as_any().downcast_ref::<StructArray>().unwrap();
    let xs = point.column(0).as_any().downcast_ref::<crate::arrow::array::Int32Array>().unwrap();
    assert_eq!(xs.value(0), 4);

    let price = batch.column(2).as_any().downcast_ref::<Decimal128Array>().unwrap();
    assert_eq!(price.value(0), 1234); // 12.34 at scale 2

    let ts = batch
        .column(3)
        .as_any()
        .downcast_ref::<crate::arrow::array::TimestampMillisecondArray>()
        .unwrap();
    assert_eq!(ts.value(0), 1000); // 1 second in millis
}

#[test]
fn encoder_batches_and_bridges_to_record_batch_reader() {
    use crate::arrow::record_batch::RecordBatchReader;
    use crate::encode::Encoder;

    let fields = vec![field("count", DataType::UInt64, true)];
    let encoder = Encoder::new(JsonCodec::default(), &Schema::new(fields))
        .unwrap()
        .with_batch_size(2); // batch_size = 2

    let rows = vec![json!({ "count": 1 }), json!({ "count": 2 }), json!({ "count": 3 })];
    let reader = encoder.encode(rows).into_reader();
    assert_eq!(reader.schema().field(0).name(), "count");

    let batches: Vec<_> = reader.collect::<Result<_, _>>().unwrap();
    // 3 rows at batch_size 2 => [2 rows][1 row]
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].num_rows(), 2);
    assert_eq!(batches[1].num_rows(), 1);
}

#[test]
fn encoder_skip_policy_drops_bad_rows() {
    use crate::encode::{Encoder, OnRowError};

    let fields = vec![field("count", DataType::UInt64, false)]; // required
    let mut encoder = Encoder::new(JsonCodec::default(), &Schema::new(fields))
        .unwrap()
        .with_batch_size(8).with_on_row_error(OnRowError::Skip);

    let rows = vec![json!({ "count": 1 }), json!({}), json!({ "count": 3 })];
    let mut batches: Vec<_> = encoder.encode_ref(&rows).collect::<Result<_, _>>().unwrap();
    batches.extend(encoder.flush().unwrap());

    let total: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total, 2); // the two rows with `count`
    assert_eq!(encoder.skipped(), 1); // the empty row
}

#[test]
fn row_errors_report_the_input_position() {
    use crate::encode::{BatchError, Encoder};

    let schema = Schema::new(vec![field("n", DataType::Int32, false)]);
    let rows = [json!({"n": 1}), json!({}), json!({"n": 2}), json!({"n": "bad"})];

    let positions: Vec<_> = Encoder::new(JsonCodec::default(), &schema)
        .unwrap()
        .encode(&rows)
        .filter_map(|batch| match batch {
            Err(BatchError::Row { row, .. }) => Some(row),
            _ => None,
        })
        .collect();
    assert_eq!(positions, [1, 3]);
}

#[test]
fn batch_size_zero_means_one() {
    use crate::encode::Encoder;

    let schema = Schema::new(vec![field("n", DataType::Int32, false)]);
    let encoder = Encoder::new(JsonCodec::default(), &schema).unwrap().with_batch_size(0);

    let batches: Vec<_> =
        encoder.encode([json!({"n": 1}), json!({"n": 2})]).collect::<Result<_, _>>().unwrap();
    assert_eq!(batches.iter().map(|b| b.num_rows()).collect::<Vec<_>>(), [1, 1]);
}

#[test]
fn encoder_keeps_schema_metadata() {
    use crate::encode::Encoder;

    let metadata = std::collections::HashMap::from([("origin".into(), "test".into())]);
    let schema = Schema::new_with_metadata(vec![field("n", DataType::Int32, false)], metadata);
    let mut encoder = Encoder::new(JsonCodec::default(), &schema).unwrap();
    encoder.push(&json!({"n": 1})).unwrap();
    assert_eq!(encoder.flush().unwrap().unwrap().schema().as_ref(), &schema);
}

#[test]
fn unsupported_type_errors_instead_of_panicking() {
    use crate::encode::Encoder;

    let dictionary = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
    let schema = Schema::new(vec![field("d", dictionary, true)]);
    assert!(Encoder::new(JsonCodec::default(), &schema).is_err());
}

#[cfg(feature = "async")]
#[tokio::test]
async fn stream_picks_the_error_type_and_ends_on_source_error() {
    use crate::encode::{BatchError, Encoder};
    use futures::StreamExt;

    #[derive(Debug, PartialEq)]
    enum AppError {
        Codec,
        Network,
    }
    impl From<JsonEncodeError> for AppError {
        fn from(_: JsonEncodeError) -> Self {
            AppError::Codec
        }
    }

    let schema = Schema::new(vec![field("n", DataType::Int32, false)]);
    let rows = [Ok(json!({"n": 1})), Ok(json!({})), Err(AppError::Network), Ok(json!({"n": 2}))];
    let results: Vec<_> = Encoder::new(JsonCodec::default(), &schema)
        .unwrap()
        .encode_stream(futures::stream::iter(rows))
        .collect()
        .await;

    assert_eq!(results.len(), 2);
    assert!(matches!(&results[0], Err(BatchError::Row { row: 1, source: AppError::Codec, .. })));
    assert!(matches!(&results[1], Err(BatchError::Source(AppError::Network))));
}

#[test]
fn null_type_column_accepts_nulls_even_if_non_nullable() {
    use crate::encode::Encoder;

    let schema = Schema::new(vec![field("n", DataType::Null, false)]);
    let encoder = Encoder::new(JsonCodec::default(), &schema).unwrap();
    let batch = encoder.encode([json!({"n": null})]).next().unwrap().unwrap();
    assert_eq!(batch.num_rows(), 1);
}

#[test]
fn nested_json_nulls_in_non_nullable_children_are_row_errors() {
    use crate::encode::Encoder;

    let child = field("item", DataType::Int32, false);
    for (data_type, value) in [
        (DataType::List(child.clone()), json!([1, null])),
        (DataType::Struct(vec![child].into()), json!({"item": null})),
    ] {
        let schema = Schema::new(vec![field("c", data_type, true)]);
        let mut encoder = Encoder::new(JsonCodec::default(), &schema).unwrap();
        assert!(encoder.push(&json!({"c": value})).unwrap_err().is_row());
    }
}
