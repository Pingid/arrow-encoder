const MILLIS_PER_DAY: i64 = 86_400_000;
const NANOS_PER_DAY: i64 = 86_400_000_000_000;

const NANOS_PER_SEC: i64 = 1_000_000_000;
const NANOS_PER_MILLI: i64 = 1_000_000;
const NANOS_PER_MICRO: i64 = 1_000;

/// Timestamp in nanoseconds since Unix epoch.
#[derive(Debug, Clone)]
pub struct TimestampNano(pub i64);

impl From<i64> for TimestampNano {
    fn from(nanos: i64) -> Self {
        TimestampNano(nanos)
    }
}

impl TimestampNano {
    pub fn as_secs(&self) -> i64 {
        self.0 / NANOS_PER_SEC
    }

    pub fn as_millis(&self) -> i64 {
        self.0 / NANOS_PER_MILLI
    }

    pub fn as_micros(&self) -> i64 {
        self.0 / NANOS_PER_MICRO
    }

    pub fn as_nanos(&self) -> i64 {
        self.0
    }

    pub fn to_date32(&self) -> i32 {
        let nanos = self.0;
        let mut days = nanos / NANOS_PER_DAY;
        if nanos < 0 && nanos % NANOS_PER_DAY != 0 {
            days -= 1;
        }
        days as i32
    }

    pub fn to_date64(&self) -> i64 {
        let nanos = self.0;
        let mut days = nanos / NANOS_PER_DAY;
        if nanos < 0 && nanos % NANOS_PER_DAY != 0 {
            days -= 1;
        }
        days * MILLIS_PER_DAY
    }

    pub fn to_time32_s(&self) -> i32 {
        (self.nanos_since_midnight() / NANOS_PER_SEC) as i32
    }

    pub fn to_time32_ms(&self) -> i32 {
        (self.nanos_since_midnight() / NANOS_PER_MILLI) as i32
    }

    pub fn to_time64_ms(&self) -> i64 {
        self.nanos_since_midnight() / NANOS_PER_MICRO
    }

    pub fn to_time64_ns(&self) -> i64 {
        self.nanos_since_midnight()
    }

    fn nanos_since_midnight(&self) -> i64 {
        let nanos = self.0;
        let mut rem = nanos % NANOS_PER_DAY;
        if rem < 0 {
            rem += NANOS_PER_DAY;
        }
        rem
    }
}

/// Duration in nanoseconds.
#[derive(Debug, Clone)]
pub struct DurationNano(pub i64);

impl From<i64> for DurationNano {
    fn from(nanos: i64) -> Self {
        DurationNano(nanos)
    }
}

impl DurationNano {
    pub fn as_secs(&self) -> i64 {
        self.0 / NANOS_PER_SEC
    }

    pub fn as_millis(&self) -> i64 {
        self.0 / NANOS_PER_MILLI
    }

    pub fn as_micros(&self) -> i64 {
        self.0 / NANOS_PER_MICRO
    }

    pub fn as_nanos(&self) -> i64 {
        self.0
    }
}
