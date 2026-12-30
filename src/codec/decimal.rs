//! Decimal parsing shared by the codecs, with one contract on every arrow
//! version: digits beyond the column's scale are **truncated**.
//!
//! Arrow's own `parse_decimal` disagrees with itself here: 60 rounds half away
//! from zero, and 54 to 57 mis-scale at scale 0 ("1.9" parses as 19). Dropping
//! the excess digits before calling it sidesteps both.

use std::borrow::Cow;

use crate::arrow::compute::kernels::cast_utils;
use crate::arrow::datatypes::DecimalType;
#[cfg(any(feature = "mysql-core", feature = "sqlite-core"))]
use crate::arrow::datatypes::{DataType, Field};
use crate::arrow::error::ArrowError;

pub(crate) fn parse_decimal<T: DecimalType>(
    s: &str,
    precision: u8,
    scale: i8,
) -> Result<T::Native, ArrowError> {
    cast_utils::parse_decimal::<T>(&truncate(s, scale), precision, scale)
}

/// The precision and scale of a decimal column.
#[cfg(any(feature = "mysql-core", feature = "sqlite-core"))]
pub(crate) fn precision_and_scale(field: &Field) -> (u8, i8) {
    match field.data_type() {
        #[cfg(not(any(feature = "arrow-54", feature = "arrow-55")))]
        DataType::Decimal32(p, s) | DataType::Decimal64(p, s) => (*p, *s),
        DataType::Decimal128(p, s) | DataType::Decimal256(p, s) => (*p, *s),
        _ => unreachable!(),
    }
}

/// Drops the digits of `s` that `scale` can't hold, so arrow has nothing to
/// round. Malformed input passes through for arrow to reject.
fn truncate(s: &str, scale: i8) -> Cow<'_, str> {
    let bytes = s.as_bytes();
    let exponent_at = bytes.iter().position(|b| matches!(b, b'e' | b'E'));
    let mantissa = &bytes[..exponent_at.unwrap_or(bytes.len())];
    let point = mantissa.iter().position(|&b| b == b'.');

    // Plain notation: keep a prefix, without allocating. A prefix must still
    // hold a digit (".5" at scale 0 would leave "."), else fall through.
    if exponent_at.is_none() {
        let Some(point) = point else {
            return Cow::Borrowed(s);
        };
        let end = point + 1 + scale.max(0) as usize;
        if end >= bytes.len() {
            return Cow::Borrowed(s);
        }
        if bytes[end..].iter().all(u8::is_ascii_digit)
            && bytes[..end].iter().any(u8::is_ascii_digit)
        {
            return Cow::Borrowed(&s[..end]);
        }
    }

    // The exponent moves the cut-off, possibly into the integer digits, so
    // zero the excess digits in place instead of removing them.
    let exponent = match exponent_at {
        None => 0,
        Some(at) => match s[at + 1..].trim_ascii_end().parse::<i64>() {
            Ok(exponent) => exponent,
            Err(_) => return Cow::Borrowed(s),
        },
    };
    let count = |b: &[u8]| b.iter().filter(|b| b.is_ascii_digit()).count() as i64;
    let int_digits = count(&mantissa[..point.unwrap_or(mantissa.len())]);
    let keep = exponent.saturating_add(int_digits + scale as i64);
    if count(mantissa) <= keep {
        return Cow::Borrowed(s);
    }
    let mut seen = 0;
    s.char_indices()
        .map(|(i, c)| {
            if i >= mantissa.len() || !c.is_ascii_digit() {
                return c;
            }
            seen += 1;
            if seen > keep { '0' } else { c }
        })
        .collect::<String>()
        .into()
}

#[cfg(test)]
mod tests {
    use super::parse_decimal;
    use crate::arrow::datatypes::Decimal128Type;

    /// Expectations hold on every supported arrow version.
    #[test]
    fn excess_digits_truncate() {
        for (s, precision, scale, expected) in [
            ("1.009", 10, 2, 100),
            ("-1.009", 10, 2, -100),
            ("1.23", 10, 2, 123),
            ("1.5", 10, 2, 150),
            ("1.9", 10, 0, 1),
            (".5", 10, 0, 0),
            ("-.5", 10, 0, 0),
            ("67890", 10, 0, 67890),
            // Rounding up would overflow the precision.
            ("9.999", 3, 2, 999),
            ("1.5e2", 10, 2, 15000),
            ("1.00999e2", 10, 2, 10099),
            ("1.5e-2", 10, 2, 1),
            ("1009e-3", 10, 2, 100),
            ("-1009E-3", 10, 2, -100),
        ] {
            let got = parse_decimal::<Decimal128Type>(s, precision, scale);
            assert_eq!(got.unwrap(), expected, "{s} at scale {scale}");
        }
    }

    #[test]
    fn malformed_input_errors() {
        for s in ["", ".", "1.00x", "1.009é", "1e", "1.009ex", "abc"] {
            assert!(parse_decimal::<Decimal128Type>(s, 10, 2).is_err(), "{s:?}");
        }
    }
}
