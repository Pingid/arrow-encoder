use std::borrow::Cow;

use super::RawValue;

/// Errors during casting / coercion from `RawValue` to target types.
#[derive(Debug, thiserror::Error)]
pub enum CoerceError {
    #[error("type mismatch: expected {0}, found {1}")]
    TypeMismatch(String, String),
}

impl CoerceError {
    pub fn mismatch(expected: impl Into<String>, found: &RawValue<'_>) -> Self {
        Self::TypeMismatch(expected.into(), format!("{:?}", found))
    }
}

/// Numeric casting profile: “any number to any number” lives here.
pub trait NumericPolicy {
    fn as_i64(&self, raw: RawValue<'_>) -> Result<Option<i64>, CoerceError>;
    fn as_f64(&self, raw: RawValue<'_>) -> Result<Option<f64>, CoerceError>;
}

/// Temporal casting profile: timestamps / dates.
pub trait TemporalPolicy {
    /// Timestamp in milliseconds since Unix epoch.
    fn as_timestamp_ms(&self, raw: RawValue<'_>) -> Result<Option<i64>, CoerceError>;

    /// Date32: days since Unix epoch.
    fn as_date32(&self, raw: RawValue<'_>) -> Result<Option<i32>, CoerceError>;
}

/// Text casting profile.
pub trait TextPolicy {
    fn as_str<'a>(&self, raw: RawValue<'a>) -> Result<Option<Cow<'a, str>>, CoerceError>;
}

/// Aggregate policy trait encoders depend on.
/// Backends pick a concrete implementation (e.g. `JsonCastPolicy`).
pub trait CastPolicy: NumericPolicy + TemporalPolicy + TextPolicy {
    // --- basic / boolean ---

    fn coerce_bool<'a>(&self, raw: RawValue<'a>) -> Result<Option<bool>, CoerceError> {
        match raw {
            RawValue::Null => Ok(None),
            RawValue::Bool(b) => Ok(Some(b)),
            other => Err(CoerceError::mismatch("bool", &other)),
        }
    }

    // --- integer family, via `as_i64` ---

    fn coerce_i8<'a>(&self, raw: RawValue<'a>) -> Result<Option<i8>, CoerceError> {
        let v = match self.as_i64(raw)? {
            None => return Ok(None),
            Some(v) => v,
        };
        if v < i8::MIN as i64 || v > i8::MAX as i64 {
            return Err(CoerceError::mismatch("i8 in range", &RawValue::Int64(v)));
        }
        Ok(Some(v as i8))
    }

    fn coerce_i16<'a>(&self, raw: RawValue<'a>) -> Result<Option<i16>, CoerceError> {
        let v = match self.as_i64(raw)? {
            None => return Ok(None),
            Some(v) => v,
        };
        if v < i16::MIN as i64 || v > i16::MAX as i64 {
            return Err(CoerceError::mismatch("i16 in range", &RawValue::Int64(v)));
        }
        Ok(Some(v as i16))
    }

    fn coerce_i32<'a>(&self, raw: RawValue<'a>) -> Result<Option<i32>, CoerceError> {
        let v = match self.as_i64(raw)? {
            None => return Ok(None),
            Some(v) => v,
        };
        if v < i32::MIN as i64 || v > i32::MAX as i64 {
            return Err(CoerceError::mismatch("i32 in range", &RawValue::Int64(v)));
        }
        Ok(Some(v as i32))
    }

    fn coerce_i64<'a>(&self, raw: RawValue<'a>) -> Result<Option<i64>, CoerceError> {
        self.as_i64(raw)
    }

    fn coerce_u8<'a>(&self, raw: RawValue<'a>) -> Result<Option<u8>, CoerceError> {
        let v = match self.as_i64(raw)? {
            None => return Ok(None),
            Some(v) => v,
        };
        if v < u8::MIN as i64 || v > u8::MAX as i64 {
            return Err(CoerceError::mismatch("u8 in range", &RawValue::Int64(v)));
        }
        Ok(Some(v as u8))
    }

    fn coerce_u16<'a>(&self, raw: RawValue<'a>) -> Result<Option<u16>, CoerceError> {
        let v = match self.as_i64(raw)? {
            None => return Ok(None),
            Some(v) => v,
        };
        if v < u16::MIN as i64 || v > u16::MAX as i64 {
            return Err(CoerceError::mismatch("u16 in range", &RawValue::Int64(v)));
        }
        Ok(Some(v as u16))
    }

    fn coerce_u32<'a>(&self, raw: RawValue<'a>) -> Result<Option<u32>, CoerceError> {
        let v = match self.as_i64(raw)? {
            None => return Ok(None),
            Some(v) => v,
        };
        if v < u32::MIN as i64 || v > u32::MAX as i64 {
            return Err(CoerceError::mismatch("u32 in range", &RawValue::Int64(v)));
        }
        Ok(Some(v as u32))
    }

    fn coerce_u64<'a>(&self, raw: RawValue<'a>) -> Result<Option<u64>, CoerceError> {
        let v = match self.as_i64(raw)? {
            None => return Ok(None),
            Some(v) => v,
        };
        if v < 0 {
            return Err(CoerceError::mismatch("non-negative", &RawValue::Int64(v)));
        }
        Ok(Some(v as u64))
    }

    // --- float family, via `as_f64` ---

    fn coerce_f32<'a>(&self, raw: RawValue<'a>) -> Result<Option<f32>, CoerceError> {
        Ok(self.as_f64(raw)?.map(|v| v as f32))
    }

    fn coerce_f64<'a>(&self, raw: RawValue<'a>) -> Result<Option<f64>, CoerceError> {
        self.as_f64(raw)
    }

    // --- text / temporal ---

    fn coerce_str<'a>(&self, raw: RawValue<'a>) -> Result<Option<Cow<'a, str>>, CoerceError> {
        self.as_str(raw)
    }

    fn coerce_timestamp_ms<'a>(&self, raw: RawValue<'a>) -> Result<Option<i64>, CoerceError> {
        self.as_timestamp_ms(raw)
    }

    fn coerce_date32<'a>(&self, raw: RawValue<'a>) -> Result<Option<i32>, CoerceError> {
        self.as_date32(raw)
    }
}

// Concrete policy building blocks
//

/// Strict numeric policy: only numeric `RawValue` (no string parsing).
#[derive(Debug, Default, Clone, Copy)]
pub struct Numeric;

impl NumericPolicy for Numeric {
    fn as_i64(&self, raw: RawValue<'_>) -> Result<Option<i64>, CoerceError> {
        use RawValue::*;
        Ok(match raw {
            Null => None,
            Int8(v) => Some(v as i64),
            Int16(v) => Some(v as i64),
            Int32(v) => Some(v as i64),
            Int64(v) => Some(v),
            UInt8(v) => Some(v as i64),
            UInt16(v) => Some(v as i64),
            UInt32(v) => Some(v as i64),
            UInt64(v) => {
                if v > i64::MAX as u64 {
                    return Err(CoerceError::mismatch("i64 range", &raw));
                }
                Some(v as i64)
            }
            Float16(v) => Some(v.to_f32() as i64),
            Float32(v) => Some(v as i64),
            Float64(v) => Some(v as i64),
            other => return Err(CoerceError::mismatch("numeric", &other)),
        })
    }

    fn as_f64(&self, raw: RawValue<'_>) -> Result<Option<f64>, CoerceError> {
        use RawValue::*;
        Ok(match raw {
            Null => None,
            Int8(v) => Some(v as f64),
            Int16(v) => Some(v as f64),
            Int32(v) => Some(v as f64),
            Int64(v) => Some(v as f64),
            UInt8(v) => Some(v as f64),
            UInt16(v) => Some(v as f64),
            UInt32(v) => Some(v as f64),
            UInt64(v) => Some(v as f64),
            Float16(v) => Some(v.to_f32() as f64),
            Float32(v) => Some(v as f64),
            Float64(v) => Some(v),
            other => return Err(CoerceError::mismatch("numeric", &other)),
        })
    }
}

/// Strict temporal policy: only accepts dedicated temporal variants (none yet).
#[derive(Debug, Default, Clone, Copy)]
pub struct StrictTemporal;

impl TemporalPolicy for StrictTemporal {
    fn as_timestamp_ms(&self, raw: RawValue<'_>) -> Result<Option<i64>, CoerceError> {
        match raw {
            RawValue::Null => Ok(None),
            other => Err(CoerceError::mismatch("timestamp", &other)),
        }
    }

    fn as_date32(&self, raw: RawValue<'_>) -> Result<Option<i32>, CoerceError> {
        match raw {
            RawValue::Null => Ok(None),
            other => Err(CoerceError::mismatch("date", &other)),
        }
    }
}

/// JSON-style temporal policy:
/// - `Str -> Timestamp` (RFC3339 / RFC2822)
/// - numeric seconds / millis heuristics
/// - `Str -> Date` via common formats
#[derive(Debug, Default, Clone, Copy)]
pub struct JsonTemporal;

impl TemporalPolicy for JsonTemporal {
    fn as_timestamp_ms(&self, raw: RawValue<'_>) -> Result<Option<i64>, CoerceError> {
        use RawValue::*;
        Ok(match raw {
            Null => None,

            // String timestamps (RFC3339, RFC2822).
            Utf8(s) => {
                let dt = chrono::DateTime::parse_from_rfc3339(s)
                    .or_else(|_| chrono::DateTime::parse_from_rfc2822(s))
                    .map_err(|_| CoerceError::mismatch("timestamp string", &raw))?;
                Some(dt.timestamp_millis())
            }

            // Numeric timestamps.
            Int64(v) => {
                if v.abs() > 1_000_000_000_000 {
                    Some(v) // looks like ms
                } else {
                    Some(v * 1000)
                }
            }
            UInt64(v) => {
                let v = v as i64;
                if v > 1_000_000_000_000 {
                    Some(v)
                } else {
                    Some(v * 1000)
                }
            }
            Float64(v) => Some((v * 1000.0) as i64),

            other => return Err(CoerceError::mismatch("timestamp", &other)),
        })
    }

    fn as_date32(&self, raw: RawValue<'_>) -> Result<Option<i32>, CoerceError> {
        use RawValue::*;
        Ok(match raw {
            Null => None,
            Utf8(s) => {
                if s.trim().is_empty() {
                    None
                } else {
                    let date = chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d")
                        .or_else(|_| chrono::NaiveDate::parse_from_str(s, "%d/%m/%Y"))
                        .or_else(|_| chrono::NaiveDate::parse_from_str(s, "%m/%d/%Y"))
                        .map_err(|_| CoerceError::mismatch("date string", &raw))?;

                    let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
                    Some((date - epoch).num_days() as i32)
                }
            }
            Int64(days) => Some(days as i32),
            other => return Err(CoerceError::mismatch("date", &other)),
        })
    }
}

/// Simple text policy:
/// - `Str` passes through
/// - everything else becomes `format!("{:?}", ...)`.
#[derive(Debug, Default, Clone, Copy)]
pub struct SimpleText;

impl TextPolicy for SimpleText {
    fn as_str<'a>(&self, raw: RawValue<'a>) -> Result<Option<Cow<'a, str>>, CoerceError> {
        Ok(match raw {
            RawValue::Null => None,
            RawValue::Utf8(s) => Some(Cow::Borrowed(s)),
            other => Some(Cow::Owned(format!("{:?}", other))),
        })
    }
}

/// Strict policy: strict numbers + strict temporal + simple text.
#[derive(Debug, Default, Clone, Copy)]
pub struct StrictCastPolicy;

impl NumericPolicy for StrictCastPolicy {
    fn as_i64(&self, raw: RawValue<'_>) -> Result<Option<i64>, CoerceError> {
        Numeric.as_i64(raw)
    }

    fn as_f64(&self, raw: RawValue<'_>) -> Result<Option<f64>, CoerceError> {
        Numeric.as_f64(raw)
    }
}

impl TemporalPolicy for StrictCastPolicy {
    fn as_timestamp_ms(&self, raw: RawValue<'_>) -> Result<Option<i64>, CoerceError> {
        StrictTemporal.as_timestamp_ms(raw)
    }

    fn as_date32(&self, raw: RawValue<'_>) -> Result<Option<i32>, CoerceError> {
        StrictTemporal.as_date32(raw)
    }
}

impl TextPolicy for StrictCastPolicy {
    fn as_str<'a>(&self, raw: RawValue<'a>) -> Result<Option<Cow<'a, str>>, CoerceError> {
        SimpleText.as_str(raw)
    }
}

impl CastPolicy for StrictCastPolicy {}

/// JSON-friendly policy: generous numbers + generous temporal + simple text.
#[derive(Debug, Default, Clone, Copy)]
pub struct JsonCastPolicy;

impl NumericPolicy for JsonCastPolicy {
    fn as_i64(&self, raw: RawValue<'_>) -> Result<Option<i64>, CoerceError> {
        Numeric.as_i64(raw)
    }

    fn as_f64(&self, raw: RawValue<'_>) -> Result<Option<f64>, CoerceError> {
        Numeric.as_f64(raw)
    }
}

impl TemporalPolicy for JsonCastPolicy {
    fn as_timestamp_ms(&self, raw: RawValue<'_>) -> Result<Option<i64>, CoerceError> {
        JsonTemporal.as_timestamp_ms(raw)
    }

    fn as_date32(&self, raw: RawValue<'_>) -> Result<Option<i32>, CoerceError> {
        JsonTemporal.as_date32(raw)
    }
}

impl TextPolicy for JsonCastPolicy {
    fn as_str<'a>(&self, raw: RawValue<'a>) -> Result<Option<Cow<'a, str>>, CoerceError> {
        SimpleText.as_str(raw)
    }
}

impl CastPolicy for JsonCastPolicy {}
