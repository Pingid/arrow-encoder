use arrow::datatypes::Schema;
use serde_json::Value as Json;

use super::super::{RawValue, RowAccess};

pub struct JsonEncoder {
    fields: Vec<JsonField>,
}

impl JsonEncoder {
    pub fn from_schema(schema: &Schema) -> Self {
        Self {
            fields: schema
                .fields()
                .iter()
                .map(|f| JsonField {
                    name: f.name().to_string(),
                })
                .collect(),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum JsonRowError {
    #[error("type mismatch: expected {0}, found {1}")]
    TypeMismatch(String, String),
}

impl JsonRowError {
    pub fn mismatch(expected: impl Into<String>, found: &Json) -> Self {
        Self::TypeMismatch(expected.into(), format!("{}", found))
    }
}

pub struct JsonField {
    pub name: String,
}

pub struct JsonRow<'a> {
    pub row: &'a Json,
    pub fields: &'a [JsonField],
}

impl<'a> RowAccess for JsonRow<'a> {
    type Error = JsonRowError;

    fn get_raw(&self, idx: usize) -> Result<RawValue<'a>, Self::Error> {
        let field = &self.fields[idx];
        let obj = self
            .row
            .as_object()
            .ok_or_else(|| JsonRowError::mismatch("object", &self.row))?;

        let v = obj.get(&field.name).unwrap_or(&Json::Null);

        Ok(v.into())
    }
}

impl<'a> From<&'a Json> for RawValue<'a> {
    fn from(v: &'a Json) -> Self {
        match v {
            Json::Null => RawValue::Null,
            Json::Bool(b) => RawValue::Bool(*b),
            Json::Number(n) => {
                if n.is_f64() {
                    RawValue::Float64(n.as_f64().unwrap())
                } else if n.is_i64() {
                    RawValue::Int64(n.as_i64().unwrap())
                } else if n.is_u64() {
                    RawValue::UInt64(n.as_u64().unwrap())
                } else {
                    RawValue::Null
                }
            }
            Json::String(s) => RawValue::Utf8(s),
            Json::Array(arr) => RawValue::List(arr.iter().map(|v| RawValue::from(v)).collect()),
            Json::Object(obj) => RawValue::Struct(
                obj.iter()
                    .map(|(k, v)| (k.clone(), RawValue::from(v)))
                    .collect(),
            ),
        }
    }
}
