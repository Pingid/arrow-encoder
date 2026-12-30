//! The isolated wire layer: pure functions from PostgreSQL *binary-format*
//! wire bytes to Rust values or text, with their own [`WireError`]. Nothing
//! here knows about Arrow, staging, or type mapping — and everything
//! `postgres_protocol` is confined to this module.

use std::fmt::Write as _;
use std::io::Cursor;

use byteorder::{BigEndian, NetworkEndian, ReadBytesExt};
use chrono::{Duration, NaiveDate};
use fallible_iterator::FallibleIterator;
use postgres_protocol::types as wire;
use postgres_protocol::types::{Range, RangeBound};

/// Errors from decoding wire bytes.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum WireError {
    #[error("wrong value size: expected {expected} bytes, got {actual}")]
    WrongSize { expected: usize, actual: usize },
    #[error("truncated value: {0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Invalid(String),
}

/// Stringifies a `postgres_protocol` error.
#[inline]
fn boxed(e: Box<dyn std::error::Error + Sync + Send>) -> WireError {
    WireError::Invalid(e.to_string())
}

/// Days between 1970-01-01 and 2000-01-01 (the PG date epoch).
pub(crate) const PG_EPOCH_DAYS: i32 = 10_957;
/// Microseconds between 1970-01-01 and 2000-01-01 (the PG timestamp epoch).
pub(crate) const PG_EPOCH_MICROS: i64 = 946_684_800_000_000;

/* ------------------------------ scalar readers ----------------------------- */

/// Deserializes a `BOOL` value.
#[inline]
pub fn bool_from_sql(b: &[u8]) -> Result<bool, WireError> {
    wire::bool_from_sql(b).map_err(boxed)
}

/// Deserializes an `INT2` value.
#[inline]
pub fn int2_from_sql(b: &[u8]) -> Result<i16, WireError> {
    wire::int2_from_sql(b).map_err(boxed)
}

/// Deserializes an `INT4` value.
#[inline]
pub fn int4_from_sql(b: &[u8]) -> Result<i32, WireError> {
    wire::int4_from_sql(b).map_err(boxed)
}

/// Deserializes an `INT8` value.
#[inline]
pub fn int8_from_sql(b: &[u8]) -> Result<i64, WireError> {
    wire::int8_from_sql(b).map_err(boxed)
}

/// Deserializes an `OID` value (also XID, CID and the `reg*` aliases).
#[inline]
pub fn oid_from_sql(b: &[u8]) -> Result<u32, WireError> {
    wire::oid_from_sql(b).map_err(boxed)
}

/// Deserializes a `PG_LSN` value.
#[inline]
pub fn lsn_from_sql(b: &[u8]) -> Result<u64, WireError> {
    wire::lsn_from_sql(b).map_err(boxed)
}

/// Deserializes a `FLOAT4` value.
#[inline]
pub fn float4_from_sql(b: &[u8]) -> Result<f32, WireError> {
    wire::float4_from_sql(b).map_err(boxed)
}

/// Deserializes a `FLOAT8` value.
#[inline]
pub fn float8_from_sql(b: &[u8]) -> Result<f64, WireError> {
    wire::float8_from_sql(b).map_err(boxed)
}

/// Deserializes a `TIME` value as microseconds since midnight.
#[inline]
pub fn time_from_sql(b: &[u8]) -> Result<i64, WireError> {
    wire::time_from_sql(b).map_err(boxed)
}

/// Deserializes a `DATE` value as days since the UNIX epoch (the PG epoch
/// shift is applied here).
#[inline]
pub fn read_date32(b: &[u8]) -> Result<i32, WireError> {
    let days = wire::date_from_sql(b).map_err(boxed)?;
    days.checked_add(PG_EPOCH_DAYS)
        .ok_or_else(|| WireError::Invalid("date out of range".into()))
}

/// Deserializes a `TIMESTAMP`/`TIMESTAMPTZ` value as microseconds since the
/// UNIX epoch (the PG epoch shift is applied here).
#[inline]
pub fn read_timestamp_micros(b: &[u8]) -> Result<i64, WireError> {
    let micros = wire::timestamp_from_sql(b).map_err(boxed)?;
    micros
        .checked_add(PG_EPOCH_MICROS)
        .ok_or_else(|| WireError::Invalid("timestamp out of range".into()))
}

/// Deserializes an `INTERVAL` value as `(months, days, nanoseconds)`.
#[inline]
pub fn interval_from_sql(bytes: &[u8]) -> Result<(i32, i32, i64), WireError> {
    let mut rdr = Cursor::new(bytes);
    let microseconds = rdr.read_i64::<NetworkEndian>()?;
    let days = rdr.read_i32::<NetworkEndian>()?;
    let months = rdr.read_i32::<NetworkEndian>()?;
    let nanoseconds = microseconds
        .checked_mul(1_000)
        .ok_or_else(|| WireError::Invalid("interval microseconds out of range".into()))?;
    Ok((months, days, nanoseconds))
}

/// Reads a big-endian `i32` from the front of `bytes`.
#[inline]
pub fn i32_from_slice(bytes: &[u8]) -> Result<i32, WireError> {
    let array: [u8; 4] = bytes
        .get(0..4)
        .and_then(|s| s.try_into().ok())
        .ok_or(WireError::WrongSize {
            expected: 4,
            actual: bytes.len(),
        })?;
    Ok(i32::from_be_bytes(array))
}

/// Reads a big-endian `i64` from the front of `bytes`.
#[inline]
pub fn i64_from_slice(bytes: &[u8]) -> Result<i64, WireError> {
    let array: [u8; 8] = bytes
        .get(0..8)
        .and_then(|s| s.try_into().ok())
        .ok_or(WireError::WrongSize {
            expected: 8,
            actual: bytes.len(),
        })?;
    Ok(i64::from_be_bytes(array))
}

/* -------------------------------- arrays ---------------------------------- */

/// Walks a PG array's elements in flattened order, calling `f` with `None`
/// for NULL elements and `Some(bytes)` for values. Dimensions are ignored —
/// multidimensional arrays flatten in storage order.
pub fn for_each_array_element<E: From<WireError>>(
    b: &[u8],
    mut f: impl FnMut(Option<&[u8]>) -> Result<(), E>,
) -> Result<(), E> {
    let arr = wire::array_from_sql(b).map_err(boxed)?;
    let mut values = arr.values();
    while let Some(item) = values.next().map_err(boxed)? {
        f(item)?;
    }
    Ok(())
}

/* ------------------------------ text writers ------------------------------ */

/// Appends a plain text value (`text`, `varchar`, `name`, `json`, ...).
pub fn write_text(b: &[u8], out: &mut String) -> Result<(), WireError> {
    let s = wire::text_from_sql(b).map_err(boxed)?;
    out.push_str(s);
    Ok(())
}

/// Appends a `jsonb` value: a 1-byte version prefix, then the JSON text.
pub fn write_jsonb(b: &[u8], out: &mut String) -> Result<(), WireError> {
    match b.split_first() {
        Some((1, rest)) => write_text(rest, out),
        Some((v, _)) => Err(WireError::Invalid(format!("unsupported JSONB version {}", v))),
        None => Err(WireError::Invalid("empty JSONB value".into())),
    }
}

/// Appends the 1-byte `"char"` type; only ASCII bytes have a faithful UTF-8
/// form.
pub fn write_char(b: &[u8], out: &mut String) -> Result<(), WireError> {
    let c = wire::char_from_sql(b).map_err(boxed)? as u8;
    if c.is_ascii() {
        out.push(c as char);
        Ok(())
    } else {
        Err(WireError::Invalid(format!(
            "non-ASCII \"char\" value 0x{:02x} has no UTF-8 representation",
            c
        )))
    }
}

/// Appends a `uuid` value in canonical hyphenated form.
pub fn write_uuid(b: &[u8], out: &mut String) -> Result<(), WireError> {
    let u = wire::uuid_from_sql(b).map_err(boxed)?;
    write!(
        out,
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13],
        u[14], u[15]
    )
    .unwrap();
    Ok(())
}

/// Appends an `inet` / `cidr` value as `addr/netmask`.
pub fn write_inet(b: &[u8], out: &mut String) -> Result<(), WireError> {
    let inet = wire::inet_from_sql(b).map_err(boxed)?;
    write!(out, "{}/{}", inet.addr(), inet.netmask()).unwrap();
    Ok(())
}

/// Appends a `macaddr` (6 bytes) or `macaddr8` (8 bytes) value as
/// colon-separated hex.
pub fn write_mac(b: &[u8], out: &mut String) -> Result<(), WireError> {
    // postgres-protocol only reads the 6-byte form; macaddr8 is 8 raw bytes.
    let mac6;
    let bytes: &[u8] = match b.len() {
        6 => {
            mac6 = wire::macaddr_from_sql(b).map_err(boxed)?;
            &mac6
        }
        8 => b,
        n => {
            return Err(WireError::Invalid(format!(
                "expected 6 or 8 bytes for a MAC address, got {}",
                n
            )));
        }
    };
    for (i, byte) in bytes.iter().enumerate() {
        if i > 0 {
            out.push(':');
        }
        write!(out, "{:02x}", byte).unwrap();
    }
    Ok(())
}

/// PG numeric sign field values.
const NUMERIC_NEG: i16 = 0x4000;
const NUMERIC_NAN: i16 = -0x4000; // 0xC000 as i16
const NUMERIC_PINF: i16 = -0x3000; // 0xD000 as i16
const NUMERIC_NINF: i16 = -0x1000; // 0xF000 as i16

/// Appends a `numeric` value in plain decimal text (or `NaN`/`±Infinity`).
pub fn write_numeric(bytes: &[u8], out: &mut String) -> Result<(), WireError> {
    let mut rdr = Cursor::new(bytes);
    let num_digits = rdr.read_i16::<BigEndian>()?;
    let weight = rdr.read_i16::<BigEndian>()?;
    let sign = rdr.read_i16::<BigEndian>()?;
    let _dscale = rdr.read_i16::<BigEndian>()?;

    // Specials first: NaN/±Infinity also have num_digits == 0 and previously
    // decoded as "0".
    match sign {
        NUMERIC_NAN => {
            out.push_str("NaN");
            return Ok(());
        }
        NUMERIC_PINF => {
            out.push_str("Infinity");
            return Ok(());
        }
        NUMERIC_NINF => {
            out.push_str("-Infinity");
            return Ok(());
        }
        _ => {}
    }

    if num_digits == 0 {
        out.push('0');
        return Ok(());
    }

    // Read all base-10000 digit groups
    let mut digits = Vec::with_capacity(num_digits as usize);
    for _ in 0..num_digits {
        digits.push(rdr.read_i16::<BigEndian>()?);
    }

    if sign == NUMERIC_NEG {
        out.push('-');
    }

    // Position of the decimal point within the digit string
    let decimal_pos = (weight + 1) * 4;

    let mut all_digits = String::new();
    for (i, &digit) in digits.iter().enumerate() {
        if i == 0 {
            all_digits.push_str(&digit.to_string());
        } else {
            write!(all_digits, "{:04}", digit).unwrap();
        }
    }

    let all_digits = all_digits.trim_end_matches('0');
    if all_digits.is_empty() {
        // sign may already be written; "-0" is not meaningful
        out.truncate(out.len() - usize::from(sign == NUMERIC_NEG));
        out.push('0');
        return Ok(());
    }

    if decimal_pos <= 0 {
        out.push_str("0.");
        for _ in 0..(-decimal_pos) {
            out.push('0');
        }
        out.push_str(all_digits);
    } else if decimal_pos as usize >= all_digits.len() {
        out.push_str(all_digits);
        for _ in 0..(decimal_pos as usize - all_digits.len()) {
            out.push('0');
        }
    } else {
        let (int_part, frac_part) = all_digits.split_at(decimal_pos as usize);
        out.push_str(int_part);
        if !frac_part.is_empty() {
            out.push('.');
            out.push_str(frac_part);
        }
    }

    Ok(())
}

/// Appends a `money` value as a plain decimal with two fraction digits.
pub fn write_money(b: &[u8], out: &mut String) -> Result<(), WireError> {
    let cents = wire::int8_from_sql(b).map_err(boxed)?;
    write!(out, "{:.2}", cents as f64 / 100.0).unwrap();
    Ok(())
}

/// Appends a `bit` / `varbit` value as a string of `0`/`1`.
pub fn write_bit_string(b: &[u8], out: &mut String) -> Result<(), WireError> {
    let bits = wire::varbit_from_sql(b).map_err(boxed)?;
    let mut written = 0;
    for &byte in bits.bytes() {
        for i in (0..8).rev() {
            if written < bits.len() {
                out.push(if (byte & (1 << i)) != 0 { '1' } else { '0' });
                written += 1;
            }
        }
    }
    Ok(())
}

/// Appends a `timetz` value as `HH:MM:SS[.ffffff]` (the zone offset is
/// dropped).
pub fn write_timetz(bytes: &[u8], out: &mut String) -> Result<(), WireError> {
    let mut rdr = Cursor::new(bytes);
    let microseconds = rdr.read_i64::<NetworkEndian>()?;
    let _tz_offset_secs = rdr.read_i32::<NetworkEndian>()?;

    let total_secs = microseconds / 1_000_000;
    let hours = total_secs / 3600;
    let minutes = (total_secs % 3600) / 60;
    let seconds = total_secs % 60;
    let micros = microseconds % 1_000_000;

    if micros > 0 {
        write!(
            out,
            "{:02}:{:02}:{:02}.{:06}",
            hours, minutes, seconds, micros
        )
        .unwrap();
    } else {
        write!(out, "{:02}:{:02}:{:02}", hours, minutes, seconds).unwrap();
    }
    Ok(())
}

/* ------------------------------ geometry text ------------------------------ */

/// Appends a `point` value as `(x,y)`.
pub fn write_point(bytes: &[u8], out: &mut String) -> Result<(), WireError> {
    let p = wire::point_from_sql(bytes).map_err(boxed)?;
    write!(out, "({},{})", p.x(), p.y()).unwrap();
    Ok(())
}

/// Appends an `lseg` value as `[(x1, y1), (x2, y2)]`.
pub fn write_lseg(bytes: &[u8], out: &mut String) -> Result<(), WireError> {
    let mut rdr = Cursor::new(bytes);
    let a = rdr.read_f64::<BigEndian>()?;
    let b = rdr.read_f64::<BigEndian>()?;
    let c = rdr.read_f64::<BigEndian>()?;
    let d = rdr.read_f64::<BigEndian>()?;
    write!(out, "[({}, {}), ({}, {})]", a, b, c, d).unwrap();
    Ok(())
}

/// Appends a `path` value as `((x1,y1),...)` (closed) or `[(x1,y1),...]`
/// (open).
pub fn write_path(bytes: &[u8], out: &mut String) -> Result<(), WireError> {
    let path = wire::path_from_sql(bytes).map_err(boxed)?;
    let closed = path.closed();
    out.push(if closed { '(' } else { '[' });
    let mut points = path.points();
    let mut first = true;
    while let Some(p) = points.next().map_err(boxed)? {
        if !first {
            out.push(',');
        }
        write!(out, "({},{})", p.x(), p.y()).unwrap();
        first = false;
    }
    out.push(if closed { ')' } else { ']' });
    Ok(())
}

/// Appends a `box` value as `((low x,low y),(high x,high y))`.
pub fn write_box(bytes: &[u8], out: &mut String) -> Result<(), WireError> {
    // The wire sends the upper-right point first; the text form here prints
    // lower-left first (preserved from the original hand-rolled decoder).
    let b = wire::box_from_sql(bytes).map_err(boxed)?;
    let (ll, ur) = (b.lower_left(), b.upper_right());
    write!(out, "(({},{}),({},{}))", ll.x(), ll.y(), ur.x(), ur.y()).unwrap();
    Ok(())
}

/// Appends a `polygon` value as `((x1, y1), (x2, y2), ...)`.
pub fn write_polygon(bytes: &[u8], out: &mut String) -> Result<(), WireError> {
    let mut rdr = Cursor::new(bytes);
    let num_points = rdr.read_i32::<BigEndian>()?;
    out.push('(');
    for i in 0..num_points {
        let x = rdr.read_f64::<BigEndian>()?;
        let y = rdr.read_f64::<BigEndian>()?;
        if i > 0 {
            out.push_str(", ");
        }
        write!(out, "({}, {})", x, y).unwrap();
    }
    out.push(')');
    Ok(())
}

/// Appends a `line` value as `{a, b, c}`.
pub fn write_line(bytes: &[u8], out: &mut String) -> Result<(), WireError> {
    let mut rdr = Cursor::new(bytes);
    let a = rdr.read_f64::<BigEndian>()?;
    let b = rdr.read_f64::<BigEndian>()?;
    let c = rdr.read_f64::<BigEndian>()?;
    write!(out, "{{{}, {}, {}}}", a, b, c).unwrap();
    Ok(())
}

/// Appends a `circle` value as `<(x, y), radius>`.
pub fn write_circle(bytes: &[u8], out: &mut String) -> Result<(), WireError> {
    let mut rdr = Cursor::new(bytes);
    let x = rdr.read_f64::<BigEndian>()?;
    let y = rdr.read_f64::<BigEndian>()?;
    let radius = rdr.read_f64::<BigEndian>()?;
    write!(out, "<({}, {}), {}>", x, y, radius).unwrap();
    Ok(())
}

/* ------------------------------- range text -------------------------------- */

fn format_range_timestamp(bytes: &[u8], with_zone: bool) -> Result<String, WireError> {
    // Microseconds since 2000-01-01 (UTC for tstzrange)
    let mut rdr = Cursor::new(bytes);
    let micros = rdr.read_i64::<NetworkEndian>()?;
    let pg_epoch = NaiveDate::from_ymd_opt(2000, 1, 1)
        .unwrap()
        .and_hms_opt(0, 0, 0)
        .unwrap();
    let timestamp = pg_epoch + Duration::microseconds(micros);
    Ok(if with_zone {
        timestamp.format("%Y-%m-%d %H:%M:%S%.f+00").to_string()
    } else {
        timestamp.format("%Y-%m-%d %H:%M:%S%.f").to_string()
    })
}

/// Appends an `int4range` value.
pub fn write_int4_range(b: &[u8], out: &mut String) -> Result<(), WireError> {
    write_range(b, out, |byts| i32_from_slice(byts).map(|v| v.to_string()))
}

/// Appends an `int8range` value.
pub fn write_int8_range(b: &[u8], out: &mut String) -> Result<(), WireError> {
    write_range(b, out, |byts| i64_from_slice(byts).map(|v| v.to_string()))
}

/// Appends a `numrange` value.
pub fn write_num_range(b: &[u8], out: &mut String) -> Result<(), WireError> {
    write_range(b, out, |byts| {
        let mut s = String::new();
        write_numeric(byts, &mut s)?;
        Ok(s)
    })
}

/// Appends a `tsrange` value.
pub fn write_ts_range(b: &[u8], out: &mut String) -> Result<(), WireError> {
    write_range(b, out, |byts| format_range_timestamp(byts, false))
}

/// Appends a `tstzrange` value.
pub fn write_tstz_range(b: &[u8], out: &mut String) -> Result<(), WireError> {
    write_range(b, out, |byts| format_range_timestamp(byts, true))
}

/// Appends a `daterange` value.
pub fn write_date_range(b: &[u8], out: &mut String) -> Result<(), WireError> {
    write_range(b, out, |byts| {
        i32_from_slice(byts).map(|days| {
            let base = NaiveDate::from_ymd_opt(2000, 1, 1).unwrap();
            base.checked_add_signed(Duration::days(days as i64))
                .map(|d| d.to_string())
                .unwrap_or_else(|| "out-of-range".to_string())
        })
    })
}

fn write_range(
    buf: &[u8],
    out: &mut String,
    f: impl Fn(&[u8]) -> Result<String, WireError>,
) -> Result<(), WireError> {
    let range = wire::range_from_sql(buf).map_err(boxed)?;
    match range {
        Range::Empty => out.push_str("empty"),
        Range::Nonempty(lower, upper) => {
            match lower {
                RangeBound::Inclusive(Some(x)) => {
                    out.push('[');
                    out.push_str(&f(x)?);
                }
                RangeBound::Inclusive(None) => out.push_str("[-inf"),
                RangeBound::Exclusive(Some(x)) => {
                    out.push('(');
                    out.push_str(&f(x)?);
                }
                RangeBound::Exclusive(None) | RangeBound::Unbounded => out.push_str("(-inf"),
            }
            match upper {
                RangeBound::Inclusive(Some(x)) => {
                    out.push_str(", ");
                    out.push_str(&f(x)?);
                    out.push(']');
                }
                RangeBound::Inclusive(None) => out.push_str(", inf]"),
                RangeBound::Exclusive(Some(x)) => {
                    out.push_str(", ");
                    out.push_str(&f(x)?);
                    out.push(')');
                }
                RangeBound::Exclusive(None) | RangeBound::Unbounded => out.push_str(", inf)"),
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_specials() {
        // header: num_digits=0, weight=0, sign, dscale=0
        fn numeric_bytes(sign: u16) -> Vec<u8> {
            let mut v = Vec::new();
            v.extend_from_slice(&0i16.to_be_bytes());
            v.extend_from_slice(&0i16.to_be_bytes());
            v.extend_from_slice(&(sign as i16).to_be_bytes());
            v.extend_from_slice(&0i16.to_be_bytes());
            v
        }
        for (sign, expect) in [
            (0xC000u16, "NaN"),
            (0xD000, "Infinity"),
            (0xF000, "-Infinity"),
            (0x0000, "0"),
        ] {
            let mut out = String::new();
            write_numeric(&numeric_bytes(sign), &mut out).unwrap();
            assert_eq!(out, expect, "sign {:#06x}", sign);
        }
    }
}
