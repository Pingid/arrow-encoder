//! Dates and times shared by the SQL codecs: ISO-8601 text, calendar fields,
//! Unix timestamps and Julian day numbers.

use chrono::{Datelike, NaiveDate};

use crate::arrow::datatypes::{DataType, Field, TimeUnit};

const SECS_PER_DAY: i64 = 86_400;

/// `NaiveDate::num_days_from_ce` of 1970-01-01.
const EPOCH_FROM_CE: i32 = 719_163;

/// A point in time, UTC: whole seconds since the epoch plus the fraction. Not a
/// nanosecond count, which couldn't hold dates past 2262.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Instant {
    secs: i64,
    nanos: u32,
}

impl Instant {
    /// `YYYY-MM-DD`, optionally followed by a space or `T`, a time, and `Z` or
    /// an offset (`+HH:MM`). Without an offset the time is UTC, as in SQLite.
    pub(crate) fn from_text(text: &str) -> Option<Self> {
        let text = text.as_bytes();
        let (date, rest) = text.split_at_checked(10)?;
        let midnight = parse_date(date)? as i64 * SECS_PER_DAY;
        let Some((b' ' | b'T' | b't', time)) = rest.split_first() else {
            return rest.is_empty().then_some(Self { secs: midnight, nanos: 0 });
        };
        let (time, offset) = split_offset(time)?;
        let (secs, nanos) = parse_time(time)?;
        Some(Self { secs: midnight + secs - offset, nanos })
    }

    /// A count of `unit`s since the Unix epoch.
    pub(crate) fn from_unix(value: i64, unit: TimeUnit) -> Self {
        let per_sec = per_second(unit);
        Self {
            secs: value.div_euclid(per_sec),
            nanos: (value.rem_euclid(per_sec) * (1_000_000_000 / per_sec)) as u32,
        }
    }

    /// Calendar fields, UTC. `None` if there is no such date or time.
    #[cfg(feature = "mysql-core")]
    pub(crate) fn from_fields(
        (year, month, day): (u16, u8, u8),
        (hour, minute, second): (u8, u8, u8),
        nanos: u32,
    ) -> Option<Self> {
        if hour > 23 || minute > 59 || second > 59 {
            return None;
        }
        let days = days_from_epoch(year.into(), month.into(), day.into())?;
        let secs = hour as i64 * 3600 + minute as i64 * 60 + second as i64;
        Some(Self { secs: days as i64 * SECS_PER_DAY + secs, nanos })
    }

    /// A Julian day number, to the millisecond (all a double can hold). SQLite
    /// accepts years 0 to 9999.
    #[cfg(feature = "sqlite-core")]
    pub(crate) fn from_julian_day(day: f64) -> Option<Self> {
        if !(1_721_059.5..5_373_484.5).contains(&day) {
            return None;
        }
        let millis = ((day - 2_440_587.5) * 86_400_000.0).round() as i64;
        Some(Self::from_unix(millis, TimeUnit::Millisecond))
    }

    /// Units since the epoch, rounding towards the past. `None` on overflow.
    pub(crate) fn to_unix(self, unit: TimeUnit) -> Option<i64> {
        let per_sec = per_second(unit);
        let fraction = self.nanos as i64 / (1_000_000_000 / per_sec);
        self.secs.checked_mul(per_sec)?.checked_add(fraction)
    }

    /// Days since the epoch, or `None` if there is a time of day to lose.
    pub(crate) fn to_days(self) -> Option<i32> {
        if self.nanos != 0 || self.secs % SECS_PER_DAY != 0 {
            return None;
        }
        (self.secs / SECS_PER_DAY).try_into().ok()
    }
}

/// The unit of a time, timestamp or duration column.
pub(crate) fn unit(field: &Field) -> TimeUnit {
    match field.data_type() {
        DataType::Timestamp(u, _)
        | DataType::Time32(u)
        | DataType::Time64(u)
        | DataType::Duration(u) => *u,
        _ => unreachable!(),
    }
}

fn per_second(unit: TimeUnit) -> i64 {
    match unit {
        TimeUnit::Second => 1,
        TimeUnit::Millisecond => 1_000,
        TimeUnit::Microsecond => 1_000_000,
        TimeUnit::Nanosecond => 1_000_000_000,
    }
}

/// A time of day, in `unit`s since midnight.
#[cfg(feature = "sqlite-core")]
pub(crate) fn time_of_day(text: &str, unit: TimeUnit) -> Option<i64> {
    let (secs, nanos) = parse_time(text.as_bytes())?;
    Instant { secs, nanos }.to_unix(unit)
}

/// `YYYY-MM-DD` → days since the epoch.
fn parse_date(text: &[u8]) -> Option<i32> {
    let [y1, y2, y3, y4, b'-', m1, m2, b'-', d1, d2] = *text else {
        return None;
    };
    let year = two_digits(y1, y2)? * 100 + two_digits(y3, y4)?;
    days_from_epoch(year, two_digits(m1, m2)?, two_digits(d1, d2)?)
}

fn days_from_epoch(year: u32, month: u32, day: u32) -> Option<i32> {
    let date = NaiveDate::from_ymd_opt(year as i32, month, day)?;
    Some(date.num_days_from_ce() - EPOCH_FROM_CE)
}

/// `HH:MM`, `HH:MM:SS` or `HH:MM:SS.fff…` → seconds since midnight and nanos.
/// Digits past the ninth are dropped.
fn parse_time(text: &[u8]) -> Option<(i64, u32)> {
    let [h1, h2, b':', m1, m2, ref rest @ ..] = *text else {
        return None;
    };
    let (hour, minute) = (two_digits(h1, h2)?, two_digits(m1, m2)?);
    let (second, fraction) = match *rest {
        [] => (0, None),
        [b':', s1, s2] => (two_digits(s1, s2)?, None),
        [b':', s1, s2, b'.', ref fraction @ ..] => (two_digits(s1, s2)?, Some(fraction)),
        _ => return None,
    };
    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let mut nanos = 0;
    if let Some(fraction) = fraction {
        if fraction.is_empty() || !fraction.iter().all(u8::is_ascii_digit) {
            return None;
        }
        for i in 0..9 {
            nanos = nanos * 10 + fraction.get(i).map_or(0, |d| (d - b'0') as u32);
        }
    }
    Some(((hour * 3600 + minute * 60 + second) as i64, nanos))
}

/// Splits a trailing `Z` or `±HH:MM` off a time; the offset is in seconds.
fn split_offset(text: &[u8]) -> Option<(&[u8], i64)> {
    if let [time @ .., b'Z' | b'z'] = text {
        return Some((time.trim_ascii_end(), 0));
    }
    let [time @ .., sign @ (b'+' | b'-'), h1, h2, b':', m1, m2] = text else {
        return Some((text, 0));
    };
    let (hours, minutes) = (two_digits(*h1, *h2)?, two_digits(*m1, *m2)?);
    if hours > 23 || minutes > 59 {
        return None;
    }
    let offset = (hours * 3600 + minutes * 60) as i64;
    Some((time.trim_ascii_end(), if *sign == b'-' { -offset } else { offset }))
}

fn two_digits(tens: u8, ones: u8) -> Option<u32> {
    (tens.is_ascii_digit() && ones.is_ascii_digit())
        .then(|| ((tens - b'0') * 10 + (ones - b'0')) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn micros(text: &str) -> Option<i64> {
        Instant::from_text(text)?.to_unix(TimeUnit::Microsecond)
    }

    #[test]
    fn text_forms() {
        for (text, expected) in [
            ("1970-01-01", 0),
            ("1970-01-02 00:00", 86_400_000_000),
            ("1970-01-01 00:00:01", 1_000_000),
            ("1970-01-01T00:00:01.5", 1_500_000),
            ("1970-01-01 00:00:01.123456789", 1_123_456),
            ("1970-01-01T00:00:01Z", 1_000_000),
            ("1970-01-01 02:00:00+02:00", 0),
            ("1970-01-01 00:00:00 -01:30", 5_400_000_000),
            // Before the epoch the fraction still counts forwards.
            ("1969-12-31 23:59:59.25", -750_000),
            // Out of reach of 64-bit nanoseconds.
            ("9999-12-31 23:59:59.999999", 253_402_300_799_999_999),
        ] {
            assert_eq!(micros(text), Some(expected), "{text}");
        }
    }

    #[test]
    fn malformed_text() {
        for text in [
            "", "1970", "1970-1-1", "1970-02-30", "1970-01-01 ", "1970-01-01x00:00",
            "1970-01-01 24:00", "1970-01-01 00:60", "1970-01-01 00:00:60", "1970-01-01 00:00:00.",
            "1970-01-01 00:00:00.1x", "1970-01-01 00:00+25:00", "1970-01-01 Z", "é970-01-01",
        ] {
            assert_eq!(micros(text), None, "{text:?}");
        }
        assert_eq!(Instant::from_text("9999-12-31").unwrap().to_unix(TimeUnit::Nanosecond), None);
    }

    #[test]
    fn unix_forms() {
        let before = Instant::from_unix(-1, TimeUnit::Millisecond);
        assert_eq!(before, Instant { secs: -1, nanos: 999_000_000 });
        assert_eq!(before.to_unix(TimeUnit::Millisecond), Some(-1));
        assert_eq!(before.to_days(), None);
    }

    #[cfg(feature = "mysql-core")]
    #[test]
    fn calendar_fields() {
        let instant = Instant::from_fields((2024, 2, 29), (1, 2, 3), 500_000_000);
        assert_eq!(instant, Instant::from_text("2024-02-29 01:02:03.5"));
        assert_eq!(Instant::from_fields((0, 0, 0), (0, 0, 0), 0), None);
        assert_eq!(Instant::from_fields((2024, 1, 1), (24, 0, 0), 0), None);
    }

    #[cfg(feature = "sqlite-core")]
    #[test]
    fn julian_days() {
        assert_eq!(Instant::from_julian_day(2_440_587.5).unwrap().to_days(), Some(0));
        assert_eq!(Instant::from_julian_day(2_440_588.0).unwrap().secs, 43_200);
        assert_eq!(Instant::from_julian_day(1_721_059.5).unwrap().to_days(), Some(-719_528));
        assert_eq!(Instant::from_julian_day(f64::NAN), None);
        assert_eq!(Instant::from_julian_day(1.7e9), None); // a Unix timestamp
    }
}
