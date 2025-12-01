use std::fmt;

use super::{DurationNano, SourceValue, TemporalNano};

// Path tracking for nested value locations

#[derive(Debug, Clone)]
pub enum PathSegment {
    Field(String),
    Index(usize),
}

#[derive(Debug, Clone, Default)]
pub struct ValuePath(Vec<PathSegment>);

impl ValuePath {
    pub fn root() -> Self {
        Self(Vec::new())
    }

    pub fn push_front(&mut self, seg: PathSegment) {
        self.0.insert(0, seg);
    }
}

impl fmt::Display for ValuePath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_empty() {
            return Ok(());
        }

        write!(f, " at ")?;
        let mut first = true;
        for seg in &self.0 {
            match seg {
                PathSegment::Field(name) => {
                    if first {
                        write!(f, "{name}")?;
                    } else {
                        write!(f, ".{name}")?;
                    }
                }
                PathSegment::Index(i) => {
                    write!(f, "[{i}]")?;
                }
            }
            first = false;
        }
        Ok(())
    }
}

/// Errors during casting / coercion from `RawValue` to target types.
#[derive(Debug, thiserror::Error)]
pub enum CoerceError {
    #[error("type mismatch{path}: expected {expected}, found {found}")]
    TypeMismatch {
        expected: String,
        found: String,
        path: ValuePath,
    },
}

impl CoerceError {
    pub fn mismatch(expected: impl Into<String>, found: &SourceValue<'_>) -> Self {
        Self::TypeMismatch {
            expected: expected.into(),
            found: format!("{:?}", found),
            path: ValuePath::root(),
        }
    }

    pub fn at(self, seg: PathSegment) -> Self {
        match self {
            CoerceError::TypeMismatch {
                expected,
                found,
                mut path,
            } => {
                path.push_front(seg);
                CoerceError::TypeMismatch {
                    expected,
                    found,
                    path,
                }
            }
        }
    }
}

/// Numeric casting profile: “any number to any number” lives here.
pub trait NumericPolicy {
    fn as_i64(&self, raw: SourceValue<'_>) -> Result<Option<i64>, CoerceError>;
    fn as_f64(&self, raw: SourceValue<'_>) -> Result<Option<f64>, CoerceError>;
}

/// Temporal casting profile: timestamps / dates.
pub trait TemporalPolicy {
    /// Timestamp in milliseconds since Unix epoch.
    fn coerce_timestamp(&self, raw: SourceValue<'_>) -> Result<Option<TemporalNano>, CoerceError>;
    /// Duration in nanoseconds.
    fn coerce_duration(&self, raw: SourceValue<'_>) -> Result<Option<DurationNano>, CoerceError>;
}

/// Text casting profile.
pub trait TextPolicy {
    fn as_str<'a>(&self, raw: SourceValue<'a>) -> Result<Option<String>, CoerceError>;
    fn as_binary<'a>(&self, raw: SourceValue<'a>) -> Result<Option<Vec<u8>>, CoerceError>;
}

/// Aggregate policy trait encoders depend on.
/// Backends pick a concrete implementation (e.g. `JsonCastPolicy`).
pub trait CoercePolicy: NumericPolicy + TemporalPolicy + TextPolicy {
    fn coerce_null<'a>(&self, _: SourceValue<'a>) -> Result<Option<()>, CoerceError> {
        Ok(Some(()))
    }

    // --- basic / boolean ---

    fn coerce_bool<'a>(&self, raw: SourceValue<'a>) -> Result<Option<bool>, CoerceError> {
        match raw {
            SourceValue::Null => Ok(None),
            SourceValue::Boolean(b) => Ok(Some(b)),
            other => Err(CoerceError::mismatch("bool", &other)),
        }
    }

    // --- integer family, via `as_i64` ---

    fn coerce_i8<'a>(&self, raw: SourceValue<'a>) -> Result<Option<i8>, CoerceError> {
        let v = match self.as_i64(raw)? {
            None => return Ok(None),
            Some(v) => v,
        };
        if v < i8::MIN as i64 || v > i8::MAX as i64 {
            return Err(CoerceError::mismatch("i8 in range", &SourceValue::Int64(v)));
        }
        Ok(Some(v as i8))
    }

    fn coerce_i16<'a>(&self, raw: SourceValue<'a>) -> Result<Option<i16>, CoerceError> {
        let v = match self.as_i64(raw)? {
            None => return Ok(None),
            Some(v) => v,
        };
        if v < i16::MIN as i64 || v > i16::MAX as i64 {
            return Err(CoerceError::mismatch(
                "i16 in range",
                &SourceValue::Int64(v),
            ));
        }
        Ok(Some(v as i16))
    }

    fn coerce_i32<'a>(&self, raw: SourceValue<'a>) -> Result<Option<i32>, CoerceError> {
        let v = match self.as_i64(raw)? {
            None => return Ok(None),
            Some(v) => v,
        };
        if v < i32::MIN as i64 || v > i32::MAX as i64 {
            return Err(CoerceError::mismatch(
                "i32 in range",
                &SourceValue::Int64(v),
            ));
        }
        Ok(Some(v as i32))
    }

    fn coerce_i64<'a>(&self, raw: SourceValue<'a>) -> Result<Option<i64>, CoerceError> {
        self.as_i64(raw)
    }

    fn coerce_u8<'a>(&self, raw: SourceValue<'a>) -> Result<Option<u8>, CoerceError> {
        let v = match self.as_i64(raw)? {
            None => return Ok(None),
            Some(v) => v,
        };
        if v < u8::MIN as i64 || v > u8::MAX as i64 {
            return Err(CoerceError::mismatch("u8 in range", &SourceValue::Int64(v)));
        }
        Ok(Some(v as u8))
    }

    fn coerce_u16<'a>(&self, raw: SourceValue<'a>) -> Result<Option<u16>, CoerceError> {
        let v = match self.as_i64(raw)? {
            None => return Ok(None),
            Some(v) => v,
        };
        if v < u16::MIN as i64 || v > u16::MAX as i64 {
            return Err(CoerceError::mismatch(
                "u16 in range",
                &SourceValue::Int64(v),
            ));
        }
        Ok(Some(v as u16))
    }

    fn coerce_u32<'a>(&self, raw: SourceValue<'a>) -> Result<Option<u32>, CoerceError> {
        let v = match self.as_i64(raw)? {
            None => return Ok(None),
            Some(v) => v,
        };
        if v < u32::MIN as i64 || v > u32::MAX as i64 {
            return Err(CoerceError::mismatch(
                "u32 in range",
                &SourceValue::Int64(v),
            ));
        }
        Ok(Some(v as u32))
    }

    fn coerce_u64<'a>(&self, raw: SourceValue<'a>) -> Result<Option<u64>, CoerceError> {
        let v = match self.as_i64(raw)? {
            None => return Ok(None),
            Some(v) => v,
        };
        if v < 0 {
            return Err(CoerceError::mismatch(
                "non-negative",
                &SourceValue::Int64(v),
            ));
        }
        Ok(Some(v as u64))
    }

    // --- float family, via `as_f64` ---

    fn coerce_f32<'a>(&self, raw: SourceValue<'a>) -> Result<Option<f32>, CoerceError> {
        Ok(self.as_f64(raw)?.map(|v| v as f32))
    }

    fn coerce_f64<'a>(&self, raw: SourceValue<'a>) -> Result<Option<f64>, CoerceError> {
        self.as_f64(raw)
    }

    // --- decimal ---

    fn coerce_decimal128<'a>(&self, raw: SourceValue<'a>) -> Result<Option<i128>, CoerceError> {
        use SourceValue::*;
        Ok(match raw {
            Null => None,
            Decimal128(v) => Some(v),
            Int8(v) => Some(v as i128),
            Int16(v) => Some(v as i128),
            Int32(v) => Some(v as i128),
            Int64(v) => Some(v as i128),
            UInt8(v) => Some(v as i128),
            UInt16(v) => Some(v as i128),
            UInt32(v) => Some(v as i128),
            UInt64(v) => Some(v as i128),
            other => return Err(CoerceError::mismatch("decimal128", &other)),
        })
    }

    // --- text / temporal ---

    fn coerce_str<'a>(&self, raw: SourceValue<'a>) -> Result<Option<String>, CoerceError> {
        self.as_str(raw)
    }

    fn coerce_binary<'a>(&self, raw: SourceValue<'a>) -> Result<Option<Vec<u8>>, CoerceError> {
        self.as_binary(raw)
    }
}

// Concrete policy building blocks
//

/// Strict numeric policy: only numeric `RawValue` (no string parsing).
#[derive(Debug, Default, Clone, Copy)]
pub struct Numeric;

impl NumericPolicy for Numeric {
    fn as_i64(&self, raw: SourceValue<'_>) -> Result<Option<i64>, CoerceError> {
        use SourceValue::*;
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
            Float32(v) => Some(v as i64),
            Float64(v) => Some(v as i64),
            other => return Err(CoerceError::mismatch("numeric", &other)),
        })
    }

    fn as_f64(&self, raw: SourceValue<'_>) -> Result<Option<f64>, CoerceError> {
        use SourceValue::*;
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
    fn coerce_timestamp(&self, raw: SourceValue<'_>) -> Result<Option<TemporalNano>, CoerceError> {
        match raw {
            SourceValue::Null => Ok(None),
            SourceValue::Timestamp(v) => Ok(Some(v)),
            other => Err(CoerceError::mismatch("timestamp", &other)),
        }
    }

    fn coerce_duration(&self, raw: SourceValue<'_>) -> Result<Option<DurationNano>, CoerceError> {
        match raw {
            SourceValue::Null => Ok(None),
            SourceValue::Duration(v) => Ok(Some(v)),
            other => Err(CoerceError::mismatch("duration", &other)),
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
    fn coerce_timestamp(&self, raw: SourceValue<'_>) -> Result<Option<TemporalNano>, CoerceError> {
        use SourceValue::*;
        Ok(match raw {
            Null => None,

            // String timestamps (RFC3339, RFC2822).
            Utf8(s) => {
                let dt = chrono::DateTime::parse_from_rfc3339(s)
                    .or_else(|_| chrono::DateTime::parse_from_rfc2822(s))
                    .map_err(|_| CoerceError::mismatch("timestamp string", &raw))?;
                Some(TemporalNano::from_millis(dt.timestamp_millis()))
            }
            Binary(b) => {
                let s = String::from_utf8_lossy(b);
                let dt = chrono::DateTime::parse_from_rfc3339(&s)
                    .or_else(|_| chrono::DateTime::parse_from_rfc2822(&s))
                    .map_err(|_| CoerceError::mismatch("timestamp string", &raw))?;
                Some(TemporalNano::from_millis(dt.timestamp_millis()))
            }

            // Numeric timestamps.
            Int64(v) => {
                if v.abs() > 1_000_000_000_000 {
                    Some(TemporalNano::from_millis(v)) // looks like ms
                } else {
                    Some(TemporalNano::from_secs(v)) // looks like seconds
                }
            }
            UInt64(v) => {
                let v = v as i64;
                if v > 1_000_000_000_000 {
                    Some(TemporalNano::from_millis(v)) // looks like ms
                } else {
                    Some(TemporalNano::from_secs(v)) // looks like seconds
                }
            }
            Float64(v) => Some(TemporalNano::from_secs_f64(v)), // seconds to nanos

            other => return Err(CoerceError::mismatch("timestamp", &other)),
        })
    }

    fn coerce_duration(&self, raw: SourceValue<'_>) -> Result<Option<DurationNano>, CoerceError> {
        // For now, just delegate to StrictTemporal (or implement JSON-specific logic)
        StrictTemporal.coerce_duration(raw)
    }
}

/// Simple text policy:
/// - `Str` passes through
/// - everything else becomes `format!("{:?}", ...)`.
#[derive(Debug, Default, Clone, Copy)]
pub struct SimpleText;

impl TextPolicy for SimpleText {
    fn as_str<'a>(&self, raw: SourceValue<'a>) -> Result<Option<String>, CoerceError> {
        Ok(match raw {
            SourceValue::Null => None,
            SourceValue::Utf8(s) => Some(s.to_string()),
            SourceValue::Binary(b) => Some(String::from_utf8_lossy(b).to_string()),
            other => Some(format!("{:?}", other)),
        })
    }

    fn as_binary<'a>(&self, raw: SourceValue<'a>) -> Result<Option<Vec<u8>>, CoerceError> {
        Ok(match raw {
            SourceValue::Null => None,
            SourceValue::Binary(b) => Some(b.to_vec()),
            SourceValue::Utf8(s) => Some(s.as_bytes().to_vec()),
            other => return Err(CoerceError::mismatch("binary", &other)),
        })
    }
}

/// Strict policy: strict numbers + strict temporal + simple text.
#[derive(Debug, Default, Clone, Copy)]
pub struct StrictCoercePolicy;

impl NumericPolicy for StrictCoercePolicy {
    fn as_i64(&self, raw: SourceValue<'_>) -> Result<Option<i64>, CoerceError> {
        Numeric.as_i64(raw)
    }

    fn as_f64(&self, raw: SourceValue<'_>) -> Result<Option<f64>, CoerceError> {
        Numeric.as_f64(raw)
    }
}

impl TemporalPolicy for StrictCoercePolicy {
    fn coerce_timestamp(&self, raw: SourceValue<'_>) -> Result<Option<TemporalNano>, CoerceError> {
        StrictTemporal.coerce_timestamp(raw)
    }

    fn coerce_duration(&self, raw: SourceValue<'_>) -> Result<Option<DurationNano>, CoerceError> {
        StrictTemporal.coerce_duration(raw)
    }
}

impl TextPolicy for StrictCoercePolicy {
    fn as_str<'a>(&self, raw: SourceValue<'a>) -> Result<Option<String>, CoerceError> {
        SimpleText.as_str(raw)
    }

    fn as_binary<'a>(&self, raw: SourceValue<'a>) -> Result<Option<Vec<u8>>, CoerceError> {
        SimpleText.as_binary(raw)
    }
}

impl CoercePolicy for StrictCoercePolicy {}

/// JSON-friendly policy: generous numbers + generous temporal + simple text.
#[derive(Debug, Default, Clone, Copy)]
pub struct JsonCoercePolicy;

impl NumericPolicy for JsonCoercePolicy {
    fn as_i64(&self, raw: SourceValue<'_>) -> Result<Option<i64>, CoerceError> {
        Numeric.as_i64(raw)
    }

    fn as_f64(&self, raw: SourceValue<'_>) -> Result<Option<f64>, CoerceError> {
        Numeric.as_f64(raw)
    }
}

impl TemporalPolicy for JsonCoercePolicy {
    fn coerce_timestamp(&self, raw: SourceValue<'_>) -> Result<Option<TemporalNano>, CoerceError> {
        JsonTemporal.coerce_timestamp(raw)
    }

    fn coerce_duration(&self, raw: SourceValue<'_>) -> Result<Option<DurationNano>, CoerceError> {
        JsonTemporal.coerce_duration(raw)
    }
}

impl TextPolicy for JsonCoercePolicy {
    fn as_str<'a>(&self, raw: SourceValue<'a>) -> Result<Option<String>, CoerceError> {
        SimpleText.as_str(raw)
    }

    fn as_binary<'a>(&self, raw: SourceValue<'a>) -> Result<Option<Vec<u8>>, CoerceError> {
        SimpleText.as_binary(raw)
    }
}

impl CoercePolicy for JsonCoercePolicy {}
