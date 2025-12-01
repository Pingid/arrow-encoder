use serde_json::Value as Json;

use super::super::{
    CoercePolicy, ColumnOutput, ColumnSpec, GenericRowEncoder, JsonCoercePolicy, RowAccess,
    RowEncoder, RowError, SourceValue,
};

#[derive(Debug, thiserror::Error)]
pub enum JsonRowError {
    #[error("type mismatch: expected {0}, found {1}")]
    TypeMismatch(String, String),
}

impl JsonRowError {
    pub fn mismatch(expected: impl Into<String>, found: &Json) -> Self {
        Self::TypeMismatch(expected.into(), found.to_string())
    }
}

#[derive(Debug)]
pub struct JsonRowEncoder<P: CoercePolicy> {
    inner: GenericRowEncoder,
    fields: Vec<String>,
    policy: P,
}

impl JsonRowEncoder<JsonCoercePolicy> {
    pub fn from_columns<T: ColumnSpec>(columns: &T) -> Self {
        let columns = columns.build_columns(0, 0);
        let fields = columns.iter().map(|c| c.name.clone()).collect();
        Self {
            inner: GenericRowEncoder::new(columns),
            fields,
            policy: JsonCoercePolicy,
        }
    }
}

impl<P: CoercePolicy> RowEncoder for JsonRowEncoder<P> {
    type Error = RowError<JsonRowError>;
    type Row = Json;

    fn append(&mut self, row: &Self::Row) -> Result<(), Self::Error> {
        let view = JsonRow {
            row,
            fields: &self.fields,
        };
        self.inner.append_row(&self.policy, &view)
    }

    fn finish(&mut self) -> Vec<ColumnOutput> {
        self.inner.finish().collect()
    }
}

#[derive(Debug)]
pub struct JsonRow<'a> {
    pub row: &'a Json,
    pub fields: &'a [String],
}

impl<'a> RowAccess for JsonRow<'a> {
    type Error = JsonRowError;

    fn get_raw(&self, idx: usize) -> Result<SourceValue<'_>, Self::Error> {
        let field = &self.fields[idx];
        let obj = self
            .row
            .as_object()
            .ok_or_else(|| JsonRowError::mismatch("object", self.row))?;

        let v = obj.get(field).unwrap_or(&Json::Null);
        Ok(v.into())
    }
}

impl<'a> From<&'a Json> for SourceValue<'a> {
    fn from(v: &'a Json) -> Self {
        match v {
            Json::Null => SourceValue::Null,
            Json::Bool(b) => SourceValue::Boolean(*b),
            Json::Number(n) => {
                if n.is_f64() {
                    SourceValue::Float64(n.as_f64().unwrap())
                } else if n.is_i64() {
                    SourceValue::Int64(n.as_i64().unwrap())
                } else if n.is_u64() {
                    SourceValue::UInt64(n.as_u64().unwrap())
                } else {
                    SourceValue::Null
                }
            }
            Json::String(s) => SourceValue::Utf8(s.as_str()),
            Json::Array(arr) => SourceValue::List(arr.iter().map(SourceValue::from).collect()),
            Json::Object(obj) => SourceValue::Struct(
                obj.iter()
                    .map(|(k, v)| (k.as_str(), SourceValue::from(v)))
                    .collect(),
            ),
        }
    }
}
