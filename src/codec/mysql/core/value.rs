//! MySQL values, as either protocol delivers them.

use std::fmt;

/// A value borrowed from a row.
pub type MysqlValueRef<'r> = MysqlValue<&'r [u8]>;

/// One value; `B` holds its bytes, if it has any.
///
/// Prepared statements deliver typed values. Plain queries deliver everything as
/// text, in [`Bytes`](Self::Bytes); [`MysqlCodec`](super::MysqlCodec) reads both.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MysqlValue<B = Vec<u8>> {
    Null,
    Int(i64),
    /// Also for `BIT`, which MySQL sends as big-endian bytes in both protocols.
    UInt(u64),
    Float(f32),
    Double(f64),
    /// Text and binary strings, `DECIMAL`, `JSON`, and any value in text form.
    Bytes(B),
    Date(MysqlDate),
    DateTime(MysqlDateTime),
    Time(MysqlTime),
}

impl MysqlValue {
    pub(super) fn as_ref(&self) -> MysqlValueRef<'_> {
        match self {
            Self::Null => MysqlValue::Null,
            Self::Int(v) => MysqlValue::Int(*v),
            Self::UInt(v) => MysqlValue::UInt(*v),
            Self::Float(v) => MysqlValue::Float(*v),
            Self::Double(v) => MysqlValue::Double(*v),
            Self::Bytes(v) => MysqlValue::Bytes(v),
            Self::Date(v) => MysqlValue::Date(*v),
            Self::DateTime(v) => MysqlValue::DateTime(*v),
            Self::Time(v) => MysqlValue::Time(*v),
        }
    }
}

/// A `DATE`. Depending on its settings, MySQL allows zeros in it (`2024-00-00`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MysqlDate {
    pub year: u16,
    pub month: u8,
    pub day: u8,
}

/// A `DATETIME` or `TIMESTAMP`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MysqlDateTime {
    pub date: MysqlDate,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub micros: u32,
}

/// A `TIME`: a time of day or an interval, from -838:59:59 to 838:59:59.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MysqlTime {
    pub negative: bool,
    pub hours: u32,
    pub minutes: u8,
    pub seconds: u8,
    pub micros: u32,
}

impl MysqlTime {
    pub(super) fn total_micros(self) -> i64 {
        let secs = self.hours as i64 * 3600 + self.minutes as i64 * 60 + self.seconds as i64;
        let micros = secs * 1_000_000 + self.micros as i64;
        if self.negative { -micros } else { micros }
    }

    /// `[-]HH:MM:SS[.ffffff]`, with two or three digits for the hours.
    pub(super) fn from_text(text: &str) -> Option<Self> {
        fn digits(text: &str) -> Option<u32> {
            // `parse` alone would take a sign.
            text.bytes().all(|b| b.is_ascii_digit()).then(|| text.parse().ok())?
        }

        let (negative, text) = match text.strip_prefix('-') {
            Some(text) => (true, text),
            None => (false, text),
        };
        let (hours, rest) = text.split_once(':')?;
        let (minutes, seconds) = rest.split_once(':')?;
        let (seconds, micros) = match seconds.split_once('.') {
            None => (seconds, 0),
            Some((seconds, fraction)) if fraction.len() <= 6 => {
                (seconds, digits(fraction)? * 10u32.pow(6 - fraction.len() as u32))
            }
            Some(_) => return None,
        };
        if !matches!(hours.len(), 2 | 3) || minutes.len() != 2 || seconds.len() != 2 {
            return None;
        }
        let (hours, minutes, seconds) = (digits(hours)?, digits(minutes)?, digits(seconds)?);
        (minutes < 60 && seconds < 60).then_some(Self {
            negative,
            hours,
            minutes: minutes as u8,
            seconds: seconds as u8,
            micros,
        })
    }
}

impl fmt::Display for MysqlDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

impl fmt::Display for MysqlDateTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {:02}:{:02}:{:02}", self.date, self.hour, self.minute, self.second)?;
        fraction(self.micros, f)
    }
}

impl fmt::Display for MysqlTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sign = if self.negative { "-" } else { "" };
        write!(f, "{sign}{:02}:{:02}:{:02}", self.hours, self.minutes, self.seconds)?;
        fraction(self.micros, f)
    }
}

fn fraction(micros: u32, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    if micros == 0 { Ok(()) } else { write!(f, ".{micros:06}") }
}

/// An owned row: the way in for MySQL libraries without an adapter here.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct MysqlRow {
    pub(super) columns: Vec<(String, MysqlValue)>,
}

impl MysqlRow {
    /// A row from its column names and values, in the query's order.
    pub fn new<N: Into<String>>(columns: impl IntoIterator<Item = (N, MysqlValue)>) -> Self {
        let columns = columns.into_iter().map(|(name, value)| (name.into(), value));
        Self { columns: columns.collect() }
    }
}

#[cfg(test)]
mod tests {
    use super::MysqlTime;

    #[test]
    fn time_text() {
        for (text, micros) in [
            ("00:00:00", 0),
            ("01:02:03", 3_723_000_000),
            ("01:02:03.5", 3_723_500_000),
            ("-00:00:00.000001", -1),
            ("838:59:59.000000", 3_020_399_000_000),
        ] {
            assert_eq!(MysqlTime::from_text(text).map(MysqlTime::total_micros), Some(micros));
        }
        for text in ["", "1:00:00", "01:00", "01:60:00", "01:00:60", "+1:00:00", "01:00:00.",
            "01:00:00.1234567", "01:00:00:00", "--1:00:00", "é1:00:00"]
        {
            assert_eq!(MysqlTime::from_text(text), None, "{text:?}");
        }
        let time = MysqlTime::from_text("-100:02:03.04").unwrap();
        assert_eq!(time.to_string(), "-100:02:03.040000");
    }
}
