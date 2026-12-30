//! Behavior tests for the JSON backend: pipeline-level contracts (null
//! handling, builder identity, the two-phase append) plus per-type coercion,
//! organized by type family.

use std::sync::Arc;

use serde_json::{Value, json};

use crate::arrow::array::cast::AsArray;
use crate::arrow::array::{Array, RecordBatch};
use crate::arrow::datatypes::Decimal128Type;
use crate::arrow::datatypes::DurationMicrosecondType;
use crate::arrow::datatypes::DurationMillisecondType;
use crate::arrow::datatypes::DurationNanosecondType;
use crate::arrow::datatypes::DurationSecondType;
use crate::arrow::datatypes::TimestampMicrosecondType;
use crate::arrow::datatypes::TimestampMillisecondType;
use crate::arrow::datatypes::TimestampSecondType;
use crate::arrow::datatypes::{DataType as DT, Field, IntervalUnit, Schema, TimeUnit};

use super::*;
use crate::arrow::datatypes::FieldRef;
use crate::encode::{Batcher, Encoder, OnRowError};



fn schema_with(field: Field) -> Arc<Schema> {
    Arc::new(Schema::new(vec![field]))
}



fn encode_values_with(
    schema: Arc<Schema>,
    values: &[Value],
    codec: &JsonCodec,
) -> Result<Vec<RecordBatch>, JsonEncodeError> {
    let fields: Vec<FieldRef> = schema.fields().iter().cloned().collect();
    let mut batcher = Batcher::try_new(codec.clone(), fields, 1024)?;
    for v in values {
        batcher.push(v)?;
    }
    Ok(vec![batcher.finish()?])
}

fn encode_values(
    schema: Arc<Schema>,
    values: &[Value],
) -> Result<Vec<RecordBatch>, JsonEncodeError> {
    let batches = encode_values_with(schema, values, &JsonCodec::default())?;
    let row_count: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(row_count, values.len(), "batch row-count mismatch");
    Ok(batches)
}

fn encode_single(schema: Arc<Schema>, value: Value) -> Result<Vec<RecordBatch>, JsonEncodeError> {
    encode_values(schema, &[value])
}

fn encode_single_with(
    schema: Arc<Schema>,
    value: Value,
    codec: &JsonCodec,
) -> Result<Vec<RecordBatch>, JsonEncodeError> {
    encode_values_with(schema, &[value], codec)
}

fn assert_encode_error<F>(schema: Arc<Schema>, value: Value, error_check: F)
where
    F: Fn(&JsonEncodeError) -> bool,
{
    let result = encode_single(schema, value);
    assert!(result.is_err());
    assert!(error_check(&result.unwrap_err()));
}

/// Pipeline-level tests: null handling in the compiled column, builder
/// identity and padding, and the two-phase append contract.
mod pipeline {
    use super::*;

    #[test]
    fn test_null_type() {
        let schema = schema_with(Field::new("null", DT::Null, true));
        encode_single(schema, json!({"null": null})).unwrap();
    }

    #[test]
    fn test_nullable_field_with_value() {
        let schema = schema_with(Field::new("val", DT::Int32, true));
        encode_single(schema.clone(), json!({"val": 42})).unwrap();
        encode_single(schema, json!({"val": null})).unwrap();
    }

    #[test]
    fn test_non_nullable_missing_field() {
        // A missing required field is now surfaced by the batcher itself as an
        // arrow "missing required field" error (was UnexpectedNull).
        let schema = schema_with(Field::new("val", DT::Int32, false));
        let err = encode_single(schema, json!({})).unwrap_err().to_string();
        assert!(err.contains("missing required field: val"), "{err}");
    }

    #[test]
    fn test_explicit_null_on_required_field() {
        // An explicit JSON null into a non-nullable column is UnexpectedNull.
        let schema = schema_with(Field::new("val", DT::Int32, false));
        assert_encode_error(schema, json!({"val": null}), |e| {
            matches!(e, JsonEncodeError::UnexpectedNull)
        });
    }

    #[test]
    fn test_struct_null_value() {
        let struct_type = DT::Struct(
            vec![
                Field::new("a", DT::Utf8, true),
                Field::new("b", DT::Int32, true),
            ]
            .into(),
        );
        let schema = schema_with(Field::new("s", struct_type, true));
        let batches = encode_values(
            schema,
            &[json!({"s": null}), json!({"s": {"a": "x", "b": 1}})],
        )
        .unwrap();
        let col = batches[0].column(0);
        assert!(col.is_null(0));
        assert!(col.is_valid(1));
    }

    #[test]
    fn test_fixed_size_list_null_row() {
        let schema = schema_with(Field::new(
            "fsl",
            DT::FixedSizeList(Arc::new(Field::new("item", DT::Int32, true)), 3),
            true,
        ));
        let batches =
            encode_values(schema, &[json!({"fsl": null}), json!({"fsl": [1, 2, 3]})]).unwrap();
        let col = batches[0].column(0);
        assert!(col.is_null(0));
        assert!(col.is_valid(1));
    }

    #[test]
    fn test_list_field_identity() {
        let mut metadata = std::collections::HashMap::new();
        metadata.insert("k".to_string(), "v".to_string());
        let item = Field::new("element", DT::Int32, false).with_metadata(metadata);
        let schema = schema_with(Field::new("list", DT::List(Arc::new(item.clone())), false));
        let batches = encode_values(schema, &[json!({"list": [1, 2]})]).unwrap();
        assert_eq!(batches[0].column(0).data_type(), &DT::List(Arc::new(item)));
    }

    #[test]
    fn test_map_nullable_key_rejected() {
        // A nullable / non-Utf8 map key is now rejected at construction
        // (Batcher::try_new) rather than as a Builder error per row.
        let entries_field = Field::new(
            "entries",
            DT::Struct(
                vec![
                    Field::new("key", DT::Utf8, true), // nullable key: invalid
                    Field::new("value", DT::Int32, true),
                ]
                .into(),
            ),
            false,
        );
        let fields = vec![Arc::new(Field::new(
            "map",
            DT::Map(Arc::new(entries_field), false),
            false,
        )) as FieldRef];
        let err = Batcher::try_new(JsonCodec::default(), fields, 8).err().unwrap().to_string();
        assert!(err.contains("map keys must be non-null utf8"), "{err}");
    }

    #[test]
    fn test_unsupported_type_errors_at_construction() {
        // An unsupported arrow type is rejected by Batcher::try_new.
        let fields = vec![Arc::new(Field::new(
            "v",
            DT::RunEndEncoded(
                Arc::new(Field::new("run_ends", DT::Int32, false)),
                Arc::new(Field::new("values", DT::Utf8, true)),
            ),
            false,
        )) as FieldRef];
        let err = Batcher::try_new(JsonCodec::default(), fields, 8).err().unwrap().to_string();
        assert!(err.contains("unsupported data type"), "{err}");
    }

    // --- encoder policy: the two-phase append contract & OnRowError ---

    fn encoder(fields: Vec<FieldRef>, batch_size: usize) -> Encoder<JsonCodec> {
        Encoder::new(JsonCodec::default(), &Schema::new(fields))
            .unwrap()
            .with_batch_size(batch_size)
    }

    #[test]
    fn test_bad_row_leaves_batcher_consistent() {
        let fields = vec![
            Arc::new(Field::new("a", DT::Int32, false)) as FieldRef,
            Arc::new(Field::new("b", DT::Utf8, false)) as FieldRef,
        ];
        let mut encoder = encoder(fields, 8);

        let err = encoder.push(&json!({"a": 1})).unwrap_err();
        assert!(err.is_row(), "expected skippable row error, got {err}");
        let err = encoder.push(&json!({"b": "x"})).unwrap_err();
        assert!(err.is_row());

        encoder.push(&json!({"a": 2, "b": "y"})).unwrap();
        encoder.push(&json!({"a": 3, "b": "z"})).unwrap();
        let batch = encoder.flush().unwrap().unwrap();
        assert_eq!(batch.num_rows(), 2);
        assert_eq!(batch.column(0).len(), batch.column(1).len());
    }

    #[test]
    fn test_skip_policy_drops_bad_rows() {
        let fields = vec![Arc::new(Field::new("v", DT::Int32, false)) as FieldRef];
        let rows = vec![
            json!({"v": 1}),
            json!({"v": "bad"}),
            json!({"v": 3}),
            json!({}),
            json!({"v": 5}),
        ];
        let encoder = encoder(fields, 1024).with_on_row_error(OnRowError::Skip);
        let mut enc = encoder.encode(rows);
        let mut batches = Vec::new();
        for item in enc.by_ref() {
            batches.push(item.unwrap());
        }
        assert_eq!(enc.skipped(), 2);
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 3);
    }

    #[test]
    fn test_fail_policy_yields_row_errors_without_fusing() {
        let fields = vec![Arc::new(Field::new("v", DT::Int32, false)) as FieldRef];
        let rows = vec![json!({"v": 1}), json!({"v": "bad"}), json!({"v": 3})];
        let encoder = encoder(fields, 1024);
        let mut enc = encoder.encode(rows);
        let first = enc.next().unwrap();
        assert!(matches!(first, Err(ref e) if e.is_row()));
        let second = enc.next().unwrap().unwrap();
        assert_eq!(second.num_rows(), 2);
        assert!(enc.next().is_none());
    }
}

mod scalar {
    use super::*;

    #[test]
    fn test_i8_boundaries() {
        let schema = schema_with(Field::new("i8", DT::Int8, false));
        encode_single(schema.clone(), json!({"i8": 127})).unwrap();
        encode_single(schema.clone(), json!({"i8": -128})).unwrap();
        assert_encode_error(schema.clone(), json!({"i8": 128}), |e| {
            matches!(e, JsonEncodeError::UnexpectedType { .. })
        });
        assert_encode_error(schema, json!({"i8": -129}), |e| {
            matches!(e, JsonEncodeError::UnexpectedType { .. })
        });
    }

    #[test]
    fn test_i16_boundaries() {
        let schema = schema_with(Field::new("i16", DT::Int16, false));
        encode_single(schema.clone(), json!({"i16": 32767})).unwrap();
        encode_single(schema.clone(), json!({"i16": -32768})).unwrap();
        assert_encode_error(schema.clone(), json!({"i16": 32768}), |e| {
            matches!(e, JsonEncodeError::UnexpectedType { .. })
        });
        assert_encode_error(schema, json!({"i16": -32769}), |e| {
            matches!(e, JsonEncodeError::UnexpectedType { .. })
        });
    }

    #[test]
    fn test_i32_boundaries() {
        let schema = schema_with(Field::new("i32", DT::Int32, false));
        encode_single(schema.clone(), json!({"i32": 2147483647})).unwrap();
        encode_single(schema.clone(), json!({"i32": -2147483648i64})).unwrap();
        assert_encode_error(schema.clone(), json!({"i32": 2147483648i64}), |e| {
            matches!(e, JsonEncodeError::UnexpectedType { .. })
        });
        assert_encode_error(schema, json!({"i32": -2147483649i64}), |e| {
            matches!(e, JsonEncodeError::UnexpectedType { .. })
        });
    }

    #[test]
    fn test_u8_boundaries() {
        let schema = schema_with(Field::new("u8", DT::UInt8, false));
        encode_single(schema.clone(), json!({"u8": 255})).unwrap();
        encode_single(schema.clone(), json!({"u8": 0})).unwrap();
        assert_encode_error(schema, json!({"u8": 256}), |e| {
            matches!(e, JsonEncodeError::UnexpectedType { .. })
        });
    }

    #[test]
    fn test_u16_boundaries() {
        let schema = schema_with(Field::new("u16", DT::UInt16, false));
        encode_single(schema.clone(), json!({"u16": 65535})).unwrap();
        encode_single(schema.clone(), json!({"u16": 0})).unwrap();
        assert_encode_error(schema, json!({"u16": 65536}), |e| {
            matches!(e, JsonEncodeError::UnexpectedType { .. })
        });
    }

    #[test]
    fn test_u32_boundaries() {
        let schema = schema_with(Field::new("u32", DT::UInt32, false));
        encode_single(schema.clone(), json!({"u32": 4294967295u64})).unwrap();
        encode_single(schema.clone(), json!({"u32": 0})).unwrap();
        assert_encode_error(schema, json!({"u32": 4294967296u64}), |e| {
            matches!(e, JsonEncodeError::UnexpectedType { .. })
        });
    }

    #[test]
    fn test_float16_precision() {
        let schema = schema_with(Field::new("f16", DT::Float16, false));
        encode_single(schema.clone(), json!({"f16": 65504.0})).unwrap(); // max f16
        encode_single(schema.clone(), json!({"f16": -65504.0})).unwrap();
        encode_single(schema, json!({"f16": 0.00006103515625})).unwrap(); // min positive normal
    }

    #[test]
    fn test_float32_special_values() {
        let schema = schema_with(Field::new("f32", DT::Float32, false));
        encode_single(schema.clone(), json!({"f32": 3.4028235e38})).unwrap();
        encode_single(schema.clone(), json!({"f32": -3.4028235e38})).unwrap();
        encode_single(schema, json!({"f32": 1.175494e-38})).unwrap();
    }

    #[test]
    fn test_float_special_values() {
        let f32_schema = schema_with(Field::new("f32", DT::Float32, false));
        encode_single(f32_schema, json!({"f32": 0.1})).unwrap();

        let f64_schema = schema_with(Field::new("f64", DT::Float64, false));
        encode_single(f64_schema, json!({"f64": 1.7976931348623157e308})).unwrap();
    }

    #[test]
    fn test_type_mismatch_bool() {
        let schema = schema_with(Field::new("bool", DT::Boolean, false));
        assert_encode_error(schema, json!({"bool": "true"}), |e| {
            matches!(e, JsonEncodeError::UnexpectedType { .. })
        });
    }

    #[test]
    fn test_type_mismatch_number() {
        let schema = schema_with(Field::new("i32", DT::Int32, false));
        assert_encode_error(schema, json!({"i32": "123"}), |e| {
            matches!(e, JsonEncodeError::UnexpectedType { .. })
        });
    }
}

mod timestamp {
    use super::*;

    #[test]
    fn test_timestamp_rfc3339() {
        let schema = schema_with(Field::new(
            "ts",
            DT::Timestamp(TimeUnit::Second, None),
            false,
        ));
        encode_single(schema, json!({"ts": "2025-09-02T21:15:22Z"})).unwrap();
    }

    #[test]
    fn test_timestamp_rfc2822_dropped() {
        // RFC 2822 support was dropped with the switch to arrow-cast's parser.
        let schema = schema_with(Field::new(
            "ts",
            DT::Timestamp(TimeUnit::Second, None),
            false,
        ));
        assert_encode_error(
            schema,
            json!({"ts": "Tue, 02 Sep 2025 21:15:22 +0000"}),
            |e| matches!(e, JsonEncodeError::InvalidTimestamp(_)),
        );
    }

    #[test]
    fn test_timestamp_naive() {
        let schema = schema_with(Field::new(
            "ts",
            DT::Timestamp(TimeUnit::Second, None),
            false,
        ));
        encode_single(schema, json!({"ts": "2025-09-02T21:15:22.276"})).unwrap();
    }

    #[test]
    fn test_timestamp_unix() {
        // Numbers are taken in the column's own unit by default.
        let schema = schema_with(Field::new(
            "ts",
            DT::Timestamp(TimeUnit::Second, None),
            false,
        ));
        let batches = encode_single(schema, json!({"ts": 1756847722})).unwrap();
        let col = batches[0].column(0).as_primitive::<TimestampSecondType>();
        assert_eq!(col.value(0), 1756847722);
    }

    #[test]
    fn test_timestamp_milliseconds() {
        let schema = schema_with(Field::new(
            "ts",
            DT::Timestamp(TimeUnit::Millisecond, None),
            false,
        ));
        encode_single(schema, json!({"ts": "2025-09-02T21:15:22.276Z"})).unwrap();
    }

    #[test]
    fn test_timestamp_microseconds() {
        let schema = schema_with(Field::new(
            "ts",
            DT::Timestamp(TimeUnit::Microsecond, None),
            false,
        ));
        encode_single(schema, json!({"ts": "2025-09-02T21:15:22.276123Z"})).unwrap();
    }

    #[test]
    fn test_timestamp_nanoseconds() {
        let schema = schema_with(Field::new(
            "ts",
            DT::Timestamp(TimeUnit::Nanosecond, None),
            false,
        ));
        encode_single(schema, json!({"ts": "2025-09-02T21:15:22.276123456Z"})).unwrap();
    }

    #[test]
    fn test_timestamp_edge_cases() {
        let schema = schema_with(Field::new(
            "ts",
            DT::Timestamp(TimeUnit::Nanosecond, None),
            false,
        ));
        encode_single(schema.clone(), json!({"ts": "1970-01-01T00:00:00Z"})).unwrap(); // epoch
        encode_single(schema, json!({"ts": 0})).unwrap(); // unix timestamp 0
    }

    #[test]
    fn test_timestamp_micro_roundtrip() {
        let schema = schema_with(Field::new(
            "ts",
            DT::Timestamp(TimeUnit::Microsecond, None),
            false,
        ));
        let batches = encode_values(
            schema,
            &[
                json!({"ts": "2025-09-02T21:15:22.276123Z"}),
                json!({"ts": 1756847722276123i64}),
            ],
        )
        .unwrap();
        let col = batches[0]
            .column(0)
            .as_primitive::<TimestampMicrosecondType>();
        assert_eq!(col.value(0), 1756847722276123);
        assert_eq!(col.value(1), 1756847722276123);
    }

    #[test]
    fn test_numeric_timestamp_negative_no_wrap() {
        // Old heuristic code computed ((i % 1000) * 1_000_000) as u32 on
        // negative values, wrapping into garbage nanoseconds.
        let schema = schema_with(Field::new(
            "ts",
            DT::Timestamp(TimeUnit::Millisecond, None),
            false,
        ));
        // ColumnUnit (default): the number is already in the column unit.
        let batches =
            encode_single(schema.clone(), json!({"ts": -1756847722276i64})).unwrap();
        let col = batches[0]
            .column(0)
            .as_primitive::<TimestampMillisecondType>();
        assert_eq!(col.value(0), -1756847722276);

        // Unit(Millisecond) with a negative value
        let codec = JsonCodec::new().with_numeric_timestamps(Numeric::Unit(TimeUnit::Millisecond));
        let batches = encode_single_with(schema, json!({"ts": -1500}), &codec).unwrap();
        let col = batches[0]
            .column(0)
            .as_primitive::<TimestampMillisecondType>();
        assert_eq!(col.value(0), -1500);
    }

    #[test]
    fn test_numeric_timestamp_unit_rescale_floors() {
        // -1500ms into a seconds column floors to -2s (div_euclid), not -1s.
        let schema = schema_with(Field::new(
            "ts",
            DT::Timestamp(TimeUnit::Second, None),
            false,
        ));
        let codec = JsonCodec::new().with_numeric_timestamps(Numeric::Unit(TimeUnit::Millisecond));
        let batches = encode_single_with(schema, json!({"ts": -1500}), &codec).unwrap();
        let col = batches[0].column(0).as_primitive::<TimestampSecondType>();
        assert_eq!(col.value(0), -2);
    }

    #[test]
    fn test_numeric_timestamp_reject_mode() {
        let schema = schema_with(Field::new(
            "ts",
            DT::Timestamp(TimeUnit::Second, None),
            false,
        ));
        let codec = JsonCodec::new().with_numeric_timestamps(Numeric::Reject);
        let err = encode_single_with(schema, json!({"ts": 1756847722}), &codec).unwrap_err();
        assert!(matches!(err, JsonEncodeError::InvalidTimestamp(_)));
    }
}

mod date {
    use super::*;

    #[test]
    fn test_date32_string_formats() {
        // ISO only by default — %m/%d/%Y vs %d/%m/%Y was ambiguity-by-default.
        let schema = schema_with(Field::new("date", DT::Date32, false));
        encode_single(schema.clone(), json!({"date": "2025-09-02"})).unwrap();
        assert_encode_error(schema.clone(), json!({"date": "09/02/2025"}), |e| {
            matches!(e, JsonEncodeError::InvalidDate(_))
        });
        assert_encode_error(schema, json!({"date": "02/09/2025"}), |e| {
            matches!(e, JsonEncodeError::InvalidDate(_))
        });
    }

    #[test]
    fn test_date32_custom_formats() {
        let schema = schema_with(Field::new("date", DT::Date32, false));
        let codec = JsonCodec::new().with_date_format(DateFormat::Custom(vec!["%m/%d/%Y".into()]));
        encode_single_with(schema, json!({"date": "09/02/2025"}), &codec).unwrap();
    }

    #[test]
    fn test_date32_numeric() {
        let schema = schema_with(Field::new("date", DT::Date32, false));
        encode_single(schema, json!({"date": 20335})).unwrap(); // days since epoch
    }

    #[test]
    fn test_date64_string() {
        let schema = schema_with(Field::new("date", DT::Date64, false));
        encode_single(schema, json!({"date": "2025-09-02"})).unwrap();
    }
}

mod time {
    use super::*;

    #[test]
    fn test_time32_second() {
        let schema = schema_with(Field::new("time", DT::Time32(TimeUnit::Second), false));
        encode_single(schema.clone(), json!({"time": "21:15:22"})).unwrap();
        encode_single(schema, json!({"time": 76522})).unwrap(); // seconds since midnight
    }

    #[test]
    fn test_time32_millisecond() {
        let schema = schema_with(Field::new("time", DT::Time32(TimeUnit::Millisecond), false));
        encode_single(schema.clone(), json!({"time": "21:15:22.276"})).unwrap();
        encode_single(schema, json!({"time": "21:15:22"})).unwrap();
    }

    #[test]
    fn test_time64_microsecond() {
        let schema = schema_with(Field::new("time", DT::Time64(TimeUnit::Microsecond), false));
        encode_single(schema.clone(), json!({"time": "21:15:22.276123"})).unwrap();
        encode_single(schema, json!({"time": "21:15"})).unwrap();
    }

    #[test]
    fn test_time64_nanosecond() {
        let schema = schema_with(Field::new("time", DT::Time64(TimeUnit::Nanosecond), false));
        encode_single(schema, json!({"time": "21:15:22.276123456"})).unwrap();
    }

    #[test]
    fn test_unsupported_time_units_rejected_at_compile() {
        for dt in [
            DT::Time32(TimeUnit::Microsecond),
            DT::Time64(TimeUnit::Second),
        ] {
            let schema = schema_with(Field::new("time", dt, false));
            // Rejected at construction (Batcher::try_new) as an arrow error.
            let err = encode_single(schema, json!({"time": "21:15:22"}))
                .unwrap_err()
                .to_string();
            assert!(err.contains("unsupported time unit"), "{err}");
        }
    }
}

mod duration {
    use super::*;

    #[test]
    fn test_duration_seconds() {
        let schema = schema_with(Field::new("dur", DT::Duration(TimeUnit::Second), false));
        encode_single(schema.clone(), json!({"dur": "90s"})).unwrap();
        encode_single(schema, json!({"dur": 90})).unwrap();
    }

    #[test]
    fn test_duration_minutes() {
        let schema = schema_with(Field::new("dur", DT::Duration(TimeUnit::Second), false));
        encode_single(schema, json!({"dur": "2m"})).unwrap();
    }

    #[test]
    fn test_duration_hours() {
        let schema = schema_with(Field::new("dur", DT::Duration(TimeUnit::Second), false));
        encode_single(schema, json!({"dur": "1h"})).unwrap();
    }

    #[test]
    fn test_duration_milliseconds() {
        let schema = schema_with(Field::new(
            "dur",
            DT::Duration(TimeUnit::Millisecond),
            false,
        ));
        let batches =
            encode_values(schema, &[json!({"dur": "90s"}), json!({"dur": 90000})]).unwrap();
        let col = batches[0]
            .column(0)
            .as_primitive::<DurationMillisecondType>();
        assert_eq!(col.value(0), 90_000); // "90s" widened to ms
        assert_eq!(col.value(1), 90_000); // numbers are already column-unit
    }

    #[test]
    fn test_duration_ms_suffix() {
        // "100ms" used to hit the ends_with('s') branch and fail parsing
        // "100m" with a misleading "seconds" error.
        let ms_schema = schema_with(Field::new(
            "dur",
            DT::Duration(TimeUnit::Millisecond),
            false,
        ));
        let batches = encode_single(ms_schema, json!({"dur": "100ms"})).unwrap();
        let col = batches[0]
            .column(0)
            .as_primitive::<DurationMillisecondType>();
        assert_eq!(col.value(0), 100);

        // narrowing must be exact
        let s_schema = schema_with(Field::new("dur", DT::Duration(TimeUnit::Second), false));
        assert_encode_error(s_schema.clone(), json!({"dur": "100ms"}), |e| {
            matches!(e, JsonEncodeError::InvalidDuration(_))
        });
        let batches = encode_single(s_schema, json!({"dur": "2000ms"})).unwrap();
        let col = batches[0].column(0).as_primitive::<DurationSecondType>();
        assert_eq!(col.value(0), 2);

        // sub-millisecond suffixes
        let us_schema = schema_with(Field::new(
            "dur",
            DT::Duration(TimeUnit::Microsecond),
            false,
        ));
        let batches = encode_single(us_schema, json!({"dur": "10us"})).unwrap();
        let col = batches[0]
            .column(0)
            .as_primitive::<DurationMicrosecondType>();
        assert_eq!(col.value(0), 10);

        let ns_schema = schema_with(Field::new("dur", DT::Duration(TimeUnit::Nanosecond), false));
        let batches = encode_single(ns_schema, json!({"dur": "5ns"})).unwrap();
        let col = batches[0]
            .column(0)
            .as_primitive::<DurationNanosecondType>();
        assert_eq!(col.value(0), 5);
    }

    #[test]
    fn test_duration_iso8601() {
        let schema = schema_with(Field::new("dur", DT::Duration(TimeUnit::Second), false));
        let batches = encode_single(schema.clone(), json!({"dur": "PT1H30M"})).unwrap();
        let col = batches[0].column(0).as_primitive::<DurationSecondType>();
        assert_eq!(col.value(0), 5400);

        // calendar components need an Interval column
        assert_encode_error(schema, json!({"dur": "PT1D"}), |e| {
            matches!(e, JsonEncodeError::InvalidDuration(_))
        });
    }
}

mod interval {
    use super::*;

    #[test]
    fn test_interval_year_month_object() {
        let schema = schema_with(Field::new(
            "interval",
            DT::Interval(IntervalUnit::YearMonth),
            false,
        ));
        encode_single(schema, json!({"interval": {"years": 2, "months": 3}})).unwrap();
    }

    #[test]
    fn test_interval_year_month_number() {
        let schema = schema_with(Field::new(
            "interval",
            DT::Interval(IntervalUnit::YearMonth),
            false,
        ));
        encode_single(schema, json!({"interval": 27})).unwrap(); // 27 months
    }

    #[test]
    fn test_interval_day_time() {
        let schema = schema_with(Field::new(
            "interval",
            DT::Interval(IntervalUnit::DayTime),
            false,
        ));
        encode_single(
            schema,
            json!({"interval": {"days": 5, "milliseconds": 3600000}}),
        )
        .unwrap();
    }

    #[test]
    fn test_interval_month_day_nano() {
        let schema = schema_with(Field::new(
            "interval",
            DT::Interval(IntervalUnit::MonthDayNano),
            false,
        ));
        encode_single(
            schema,
            json!({"interval": {"months": 1, "days": 15, "nanoseconds": 1000000}}),
        )
        .unwrap();
    }

    #[test]
    fn test_interval_edge_cases() {
        let schema = schema_with(Field::new(
            "interval",
            DT::Interval(IntervalUnit::YearMonth),
            false,
        ));
        encode_single(
            schema.clone(),
            json!({"interval": {"years": 0, "months": 0}}),
        )
        .unwrap();
        encode_single(schema, json!({"interval": 0})).unwrap();

        let schema = schema_with(Field::new(
            "interval",
            DT::Interval(IntervalUnit::DayTime),
            false,
        ));
        encode_single(schema, json!({"interval": {"days": 0, "milliseconds": 0}})).unwrap();
    }

    #[test]
    fn test_interval_unknown_key() {
        // {"monts": 3} silently became 0 before.
        let schema = schema_with(Field::new(
            "interval",
            DT::Interval(IntervalUnit::YearMonth),
            false,
        ));
        assert_encode_error(schema.clone(), json!({"interval": {"monts": 3}}), |e| {
            matches!(e, JsonEncodeError::InvalidInterval(_))
        });

        // lenient opt-in restores the old behavior
        let codec = JsonCodec::new().with_lenient_interval_keys(true);
        encode_single_with(schema, json!({"interval": {"monts": 3}}), &codec).unwrap();
    }

    #[test]
    fn test_interval_component_out_of_range() {
        let schema = schema_with(Field::new(
            "interval",
            DT::Interval(IntervalUnit::YearMonth),
            false,
        ));
        assert_encode_error(schema, json!({"interval": {"years": 300000000}}), |e| {
            matches!(e, JsonEncodeError::InvalidInterval(_))
        });
    }
}

mod binary {
    use super::*;

    #[test]
    fn test_binary_base64() {
        let schema = schema_with(Field::new("bin", DT::Binary, false));
        encode_single(schema, json!({"bin": "SGVsbG8gV29ybGQ="})).unwrap(); // "Hello World"
    }

    #[test]
    fn test_binary_invalid_base64_errors() {
        // Was: silent fallback to raw bytes — any base64-alphabet string was
        // ambiguous. Now strict base64 by default.
        let schema = schema_with(Field::new("bin", DT::Binary, false));
        assert_encode_error(schema, json!({"bin": "raw bytes"}), |e| {
            matches!(e, JsonEncodeError::InvalidBinary(_))
        });
    }

    #[test]
    fn test_binary_utf8bytes_mode() {
        let schema = schema_with(Field::new("bin", DT::Binary, false));
        let codec = JsonCodec::new().with_binary_strings(BinaryStrings::Utf8Bytes);
        let batches = encode_single_with(schema, json!({"bin": "raw bytes"}), &codec).unwrap();
        let col = batches[0].column(0).as_binary::<i32>();
        assert_eq!(col.value(0), b"raw bytes");
    }

    #[test]
    fn test_binary_hex_mode() {
        let schema = schema_with(Field::new("bin", DT::Binary, false));
        let codec = JsonCodec::new().with_binary_strings(BinaryStrings::Hex);
        let batches =
            encode_single_with(schema.clone(), json!({"bin": "48656c6C6F"}), &codec).unwrap();
        let col = batches[0].column(0).as_binary::<i32>();
        assert_eq!(col.value(0), b"Hello");

        // odd length / non-hex error
        let err = encode_single_with(schema, json!({"bin": "48g"}), &codec).unwrap_err();
        assert!(matches!(err, JsonEncodeError::InvalidBinary(_)));
    }

    #[test]
    fn test_binary_array() {
        let schema = schema_with(Field::new("bin", DT::Binary, false));
        encode_single(schema, json!({"bin": [72, 101, 108, 108, 111]})).unwrap(); // "Hello"
    }

    #[test]
    fn test_binary_empty() {
        let schema = schema_with(Field::new("bin", DT::Binary, false));
        encode_single(schema.clone(), json!({"bin": ""})).unwrap(); // empty string
        encode_single(schema, json!({"bin": []})).unwrap(); // empty array
    }

    #[test]
    fn test_fixed_size_binary_base64() {
        let schema = schema_with(Field::new("bin", DT::FixedSizeBinary(5), false));
        encode_single(schema, json!({"bin": "SGVsbG8="})).unwrap(); // "Hello" (5 bytes)
    }

    #[test]
    fn test_fixed_size_binary_array() {
        let schema = schema_with(Field::new("bin", DT::FixedSizeBinary(3), false));
        encode_single(schema.clone(), json!({"bin": [65, 66, 67]})).unwrap();
        assert_encode_error(schema, json!({"bin": [65, 66]}), |e| {
            matches!(e, JsonEncodeError::UnexpectedType { .. })
        });
    }

    #[test]
    fn test_large_binary() {
        let schema = schema_with(Field::new("bin", DT::LargeBinary, false));
        encode_single(schema.clone(), json!({"bin": "SGVsbG8gV29ybGQ="})).unwrap();
        encode_single(schema, json!({"bin": [72, 101, 108, 108, 111]})).unwrap();
    }

    #[test]
    fn test_binary_view() {
        let schema = schema_with(Field::new("bin", DT::BinaryView, false));
        encode_single(schema.clone(), json!({"bin": "SGVsbG8gV29ybGQ="})).unwrap();
        encode_single(schema, json!({"bin": [72, 101, 108, 108, 111]})).unwrap();
    }

    #[test]
    fn test_invalid_binary_byte_value() {
        let schema = schema_with(Field::new("bin", DT::Binary, false));
        assert_encode_error(schema, json!({"bin": [256]}), |e| {
            matches!(e, JsonEncodeError::UnexpectedType { .. })
        });
    }

    #[test]
    fn test_large_types_consistency() {
        // Binary, LargeBinary and BinaryView handle the same data consistently.
        let binary_schema = schema_with(Field::new("bin", DT::Binary, false));
        let large_binary_schema = schema_with(Field::new("bin", DT::LargeBinary, false));
        let binary_view_schema = schema_with(Field::new("bin", DT::BinaryView, false));

        let test_data = json!({"bin": "SGVsbG8gV29ybGQ="});
        encode_single(binary_schema, test_data.clone()).unwrap();
        encode_single(large_binary_schema, test_data.clone()).unwrap();
        encode_single(binary_view_schema, test_data).unwrap();
    }
}

mod utf8 {
    use super::*;

    #[test]
    fn test_utf8_string() {
        let schema = schema_with(Field::new("str", DT::Utf8, false));
        encode_single(schema.clone(), json!({"str": "Hello"})).unwrap();
        encode_single(schema, json!({"str": ""})).unwrap();
    }

    #[test]
    fn test_utf8_non_string_errors_by_default() {
        // Was: arbitrary JSON silently serialized into Utf8 columns.
        let schema = schema_with(Field::new("str", DT::Utf8, false));
        assert_encode_error(schema.clone(), json!({"str": {"nested": "value"}}), |e| {
            matches!(e, JsonEncodeError::UnexpectedType { .. })
        });
        assert_encode_error(schema, json!({"str": [1, 2, 3]}), |e| {
            matches!(e, JsonEncodeError::UnexpectedType { .. })
        });
    }

    #[test]
    fn test_utf8_stringify_opt_in() {
        let schema = schema_with(Field::new("str", DT::Utf8, false));
        let codec = JsonCodec::new().with_stringify_fallback(true);
        let batches =
            encode_single_with(schema, json!({"str": {"nested": "value"}}), &codec).unwrap();
        let col = batches[0].column(0).as_string::<i32>();
        assert_eq!(col.value(0), r#"{"nested":"value"}"#);
    }

    #[test]
    fn test_large_utf8() {
        let schema = schema_with(Field::new("str", DT::LargeUtf8, false));
        encode_single(schema, json!({"str": "Large string"})).unwrap();
    }

    #[test]
    fn test_utf8_view() {
        let schema = schema_with(Field::new("str", DT::Utf8View, false));
        encode_single(schema, json!({"str": "View string"})).unwrap();
    }

    #[test]
    fn test_empty_string_variants() {
        let utf8_schema = schema_with(Field::new("str", DT::Utf8, false));
        encode_single(utf8_schema, json!({"str": ""})).unwrap();

        let large_utf8_schema = schema_with(Field::new("str", DT::LargeUtf8, false));
        encode_single(large_utf8_schema, json!({"str": ""})).unwrap();

        let utf8_view_schema = schema_with(Field::new("str", DT::Utf8View, false));
        encode_single(utf8_view_schema, json!({"str": ""})).unwrap();
    }

    // Dictionary(_, Utf8) is not yet supported by the new dispatch table
    // (no AnyFieldBuilder variant); tracked as a follow-up.
    #[test]
    #[ignore = "dictionary support deferred: no Dictionary variant in the dispatch table"]
    fn test_dictionary_string() {
        let schema = schema_with(Field::new(
            "dict",
            DT::Dictionary(Box::new(DT::Int32), Box::new(DT::Utf8)),
            false,
        ));
        encode_single(schema.clone(), json!({"dict": "apple"})).unwrap();
        encode_single(schema.clone(), json!({"dict": "banana"})).unwrap();
        encode_single(schema, json!({"dict": "apple"})).unwrap(); // repeat value
    }

    #[test]
    #[ignore = "dictionary support deferred: no Dictionary variant in the dispatch table"]
    fn test_dictionary_with_nulls() {
        let schema = schema_with(Field::new(
            "nullable_dict",
            DT::Dictionary(Box::new(DT::Int32), Box::new(DT::Utf8)),
            true,
        ));
        encode_single(schema, json!({"nullable_dict": null})).unwrap();
    }
}

mod decimal {
    use super::*;

    #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
    #[test]
    fn test_decimal32() {
        let schema = schema_with(Field::new("dec32", DT::Decimal32(6, 2), false));
        encode_single(schema.clone(), json!({"dec32": 123.45})).unwrap();
        encode_single(schema, json!({"dec32": "456.78"})).unwrap();
    }

    #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
    #[test]
    fn test_decimal64() {
        let schema = schema_with(Field::new("dec64", DT::Decimal64(12, 3), false));
        encode_single(schema.clone(), json!({"dec64": 123.456})).unwrap();
        encode_single(schema, json!({"dec64": "789.012"})).unwrap();
    }

    #[test]
    fn test_decimal128() {
        let schema = schema_with(Field::new("dec128", DT::Decimal128(28, 6), false));
        encode_single(schema.clone(), json!({"dec128": 123456789.123456})).unwrap();
        encode_single(schema, json!({"dec128": "987654321.654321"})).unwrap();
    }

    #[test]
    fn test_decimal256() {
        let schema = schema_with(Field::new("dec256", DT::Decimal256(38, 8), false));
        encode_single(schema.clone(), json!({"dec256": 12345678901234.123})).unwrap();
        encode_single(schema, json!({"dec256": "98765432109876.87654321"})).unwrap();
    }

    #[test]
    fn test_decimal_precision_edge_cases() {
        // zero scale
        let schema = schema_with(Field::new("dec", DT::Decimal128(10, 0), false));
        encode_single(schema.clone(), json!({"dec": 12345})).unwrap();
        encode_single(schema, json!({"dec": "67890"})).unwrap();
    }

    #[test]
    fn test_decimal_negative_scale_rejected() {
        // arrow-cast's parse_decimal mis-scales negative-scale values; the
        // column is rejected at construction.
        let schema = schema_with(Field::new("dec", DT::Decimal128(5, -2), false));
        assert_encode_error(schema, json!({"dec": "12300"}), |e| {
            e.to_string().contains("negative scale")
        });
    }

    #[test]
    fn test_decimal_precision_overflow_errors() {
        // Was: silent saturation. Now: an error.
        let schema = schema_with(Field::new("dec", DT::Decimal128(3, 2), false));
        assert_encode_error(schema.clone(), json!({"dec": "12.34"}), |e| {
            matches!(e, JsonEncodeError::InvalidDecimal(_))
        });
        assert_encode_error(schema, json!({"dec": 12.34}), |e| {
            matches!(e, JsonEncodeError::InvalidDecimal(_))
        });
    }

    #[test]
    fn test_decimal_scientific_notation() {
        let schema = schema_with(Field::new("dec", DT::Decimal128(10, 2), false));
        let batches = encode_values(schema, &[json!({"dec": "1.5e2"})]).unwrap();
        let col = batches[0].column(0).as_primitive::<Decimal128Type>();
        assert_eq!(col.value(0), 15000); // 150.00
    }

    #[test]
    fn test_decimal_excess_digits_truncate() {
        // Digits beyond the scale are truncated (documented behavior).
        let schema = schema_with(Field::new("dec", DT::Decimal128(10, 2), false));
        let batches = encode_values(schema, &[json!({"dec": "1.009"})]).unwrap();
        let col = batches[0].column(0).as_primitive::<Decimal128Type>();
        assert_eq!(col.value(0), 100); // 1.00
    }

    #[test]
    fn test_decimal_scale_zero_truncates() {
        let schema = schema_with(Field::new("dec", DT::Decimal128(10, 0), false));
        let batches = encode_values(schema, &[json!({"dec": 1.9}), json!({"dec": "1.9"})]).unwrap();
        let col = batches[0].column(0).as_primitive::<Decimal128Type>();
        assert_eq!(col.values(), &[1, 1]);
    }
}

mod nested {
    use super::*;

    #[test]
    fn test_list_i32() {
        let schema = schema_with(Field::new(
            "list",
            DT::List(Arc::new(Field::new("item", DT::Int32, false))),
            false,
        ));
        encode_single(schema, json!({"list": [1, 2, 3, 4, 5]})).unwrap();
    }

    #[test]
    fn test_list_nullable_elements() {
        let schema = schema_with(Field::new(
            "list",
            DT::List(Arc::new(Field::new("item", DT::Int32, true))),
            false,
        ));
        encode_single(schema, json!({"list": [1, null, 3, null, 5]})).unwrap();
    }

    #[test]
    fn test_list_non_nullable_with_null() {
        let schema = schema_with(Field::new(
            "list",
            DT::List(Arc::new(Field::new("item", DT::Int32, false))),
            false,
        ));
        assert_encode_error(schema, json!({"list": [1, null, 3]}), |e| {
            matches!(e, JsonEncodeError::UnexpectedNull)
        });
    }

    #[test]
    fn test_list_empty() {
        let schema = schema_with(Field::new(
            "list",
            DT::List(Arc::new(Field::new("item", DT::Int32, false))),
            false,
        ));
        encode_single(schema, json!({"list": []})).unwrap();
    }

    #[test]
    fn test_list_deeply_nested() {
        let inner_list = DT::List(Arc::new(Field::new("item", DT::Int32, false)));
        let outer_list = DT::List(Arc::new(Field::new("inner", inner_list, false)));
        let schema = schema_with(Field::new("nested_list", outer_list, false));
        encode_single(schema, json!({"nested_list": [[1, 2], [3, 4, 5], []]})).unwrap();
    }

    #[test]
    fn test_list_of_strings() {
        let schema = schema_with(Field::new(
            "string_list",
            DT::List(Arc::new(Field::new("item", DT::Utf8, false))),
            false,
        ));
        encode_single(schema, json!({"string_list": ["hello", "world", "!"]})).unwrap();
    }

    #[test]
    fn test_large_list() {
        let schema = schema_with(Field::new(
            "large_list",
            DT::LargeList(Arc::new(Field::new("item", DT::Utf8, false))),
            false,
        ));
        encode_single(
            schema,
            json!({"large_list": ["hello", "world", "large", "list"]}),
        )
        .unwrap();
    }

    #[test]
    fn test_large_list_empty() {
        let schema = schema_with(Field::new(
            "large_list",
            DT::LargeList(Arc::new(Field::new("item", DT::Boolean, false))),
            false,
        ));
        encode_single(schema, json!({"large_list": []})).unwrap();
    }

    #[test]
    fn test_large_list_with_nullable_elements() {
        let schema = schema_with(Field::new(
            "nullable_large_list",
            DT::LargeList(Arc::new(Field::new("item", DT::Float64, true))),
            false,
        ));
        encode_single(
            schema,
            json!({"nullable_large_list": [1.1, null, 3.3, null, 5.5]}),
        )
        .unwrap();
    }

    #[test]
    fn test_fixed_size_list() {
        let schema = schema_with(Field::new(
            "fixed_list",
            DT::FixedSizeList(Arc::new(Field::new("item", DT::Int32, false)), 3),
            false,
        ));
        encode_single(schema.clone(), json!({"fixed_list": [1, 2, 3]})).unwrap();

        // wrong size - should fail
        assert_encode_error(schema, json!({"fixed_list": [1, 2]}), |e| {
            matches!(e, JsonEncodeError::UnexpectedType { .. })
        });
    }

    #[test]
    fn test_struct_simple() {
        let struct_type = DT::Struct(
            vec![
                Field::new("name", DT::Utf8, false),
                Field::new("age", DT::Int32, false),
                Field::new("active", DT::Boolean, false),
            ]
            .into(),
        );
        let schema = schema_with(Field::new("person", struct_type, false));
        encode_single(
            schema,
            json!({"person": {"name": "Alice", "age": 30, "active": true}}),
        )
        .unwrap();
    }

    #[test]
    fn test_struct_nullable_fields() {
        let struct_type = DT::Struct(
            vec![
                Field::new("name", DT::Utf8, false),
                Field::new("age", DT::Int32, true),
                Field::new("email", DT::Utf8, true),
            ]
            .into(),
        );
        let schema = schema_with(Field::new("person", struct_type, false));
        encode_single(
            schema.clone(),
            json!({"person": {"name": "Bob", "age": null, "email": "bob@example.com"}}),
        )
        .unwrap();
        encode_single(
            schema,
            json!({"person": {"name": "Charlie", "age": 25, "email": null}}),
        )
        .unwrap();
    }

    #[test]
    fn test_struct_nested() {
        let address_type = DT::Struct(
            vec![
                Field::new("street", DT::Utf8, false),
                Field::new("city", DT::Utf8, false),
                Field::new("zip", DT::Int32, true),
            ]
            .into(),
        );
        let person_type = DT::Struct(
            vec![
                Field::new("name", DT::Utf8, false),
                Field::new("address", address_type, false),
            ]
            .into(),
        );
        let schema = schema_with(Field::new("person", person_type, false));
        encode_single(
            schema,
            json!({
                "person": {
                    "name": "Alice",
                    "address": {
                        "street": "123 Main St",
                        "city": "Springfield",
                        "zip": 12345
                    }
                }
            }),
        )
        .unwrap();
    }

    #[test]
    fn test_struct_missing_required_field() {
        let struct_type = DT::Struct(
            vec![
                Field::new("name", DT::Utf8, false),
                Field::new("age", DT::Int32, false),
            ]
            .into(),
        );
        let schema = schema_with(Field::new("person", struct_type, false));
        // Struct children wrap their error with the offending key.
        assert_encode_error(schema, json!({"person": {"name": "Alice"}}), |e| {
            matches!(
                e,
                JsonEncodeError::Key { key, source }
                    if &**key == "age" && matches!(**source, JsonEncodeError::UnexpectedNull)
            )
        });
    }

    #[test]
    fn test_struct_with_list() {
        let struct_type = DT::Struct(
            vec![
                Field::new("name", DT::Utf8, false),
                Field::new(
                    "scores",
                    DT::List(Arc::new(Field::new("item", DT::Int32, false))),
                    false,
                ),
            ]
            .into(),
        );
        let schema = schema_with(Field::new("student", struct_type, false));
        encode_single(
            schema,
            json!({"student": {"name": "Alice", "scores": [90, 85, 88, 92]}}),
        )
        .unwrap();
    }

    #[test]
    fn test_struct_empty_object() {
        let struct_type = DT::Struct(
            vec![
                Field::new("opt1", DT::Utf8, true),
                Field::new("opt2", DT::Int32, true),
            ]
            .into(),
        );
        let schema = schema_with(Field::new("config", struct_type, false));
        encode_single(schema, json!({"config": {}})).unwrap();
    }

    #[test]
    fn test_struct_with_all_nullable() {
        let struct_type = DT::Struct(
            vec![
                Field::new("opt1", DT::Utf8, true),
                Field::new("opt2", DT::Int32, true),
                Field::new("opt3", DT::Boolean, true),
            ]
            .into(),
        );
        let schema = schema_with(Field::new("optional_struct", struct_type, false));
        encode_single(
            schema,
            json!({"optional_struct": {"opt1": null, "opt2": null, "opt3": null}}),
        )
        .unwrap();
    }

    #[test]
    fn test_map_simple() {
        let entries_field = Field::new(
            "entries",
            DT::Struct(
                vec![
                    Field::new("key", DT::Utf8, false),
                    Field::new("value", DT::Int32, true),
                ]
                .into(),
            ),
            false,
        );

        let schema = schema_with(Field::new(
            "map",
            DT::Map(Arc::new(entries_field), false),
            false,
        ));
        encode_single(
            schema,
            json!({"map": {"name": 100, "age": 25, "score": null}}),
        )
        .unwrap();
    }

    #[test]
    fn test_nested_structures() {
        // FixedSizeList of Structs
        let struct_type = DT::Struct(
            vec![
                Field::new("x", DT::Int32, false),
                Field::new("y", DT::Int32, false),
            ]
            .into(),
        );

        let schema = schema_with(Field::new(
            "points",
            DT::FixedSizeList(Arc::new(Field::new("point", struct_type, false)), 2),
            false,
        ));
        encode_single(
            schema,
            json!({"points": [{"x": 1, "y": 2}, {"x": 3, "y": 4}]}),
        )
        .unwrap();
    }
}
