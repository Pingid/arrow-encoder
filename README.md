# arrow-encoder

Turn rows — JSON values, PostgreSQL, MySQL and SQLite query results — into Apache
Arrow `RecordBatch`es.

- **Strict by default.** Ambiguous or lossy input is an error; every loosening
  is an explicit opt-in.
- **Bad rows can't corrupt a batch.** A row is encoded in full before any of it
  is stored, so you can skip it and carry on.
- **Fast.** Each column's type is resolved once, up front, never per value.

## JSON → Arrow

```rust
use arrow_encoder::arrow::datatypes::{DataType, Field, Schema};
use arrow_encoder::{Encoder, JsonCodec};
use serde_json::json;

let schema = Schema::new(vec![
    Field::new("name", DataType::Utf8, false),
    Field::new("age", DataType::Int32, true),
]);

let encoder = Encoder::new(JsonCodec::default(), &schema)?;

let rows = [
    json!({"name": "Alice", "age": 30}),
    json!({"name": "Bob", "age": null}),
];

for batch in encoder.encode(&rows) {
    let batch = batch?;
    assert_eq!(batch.num_rows(), 2);
}
Ok::<(), Box<dyn std::error::Error>>(())
```

Rows can be owned or borrowed, from any iterator.

## PostgreSQL → Arrow

With [sqlx](https://docs.rs/sqlx), the schema comes from the prepared statement:

```rust,no_run
use arrow_encoder::Encoder;
use futures::TryStreamExt;
use sqlx::{Executor, PgPool, Statement};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pool = PgPool::connect("postgres://...").await?;
    let stmt = pool.prepare("SELECT * FROM users WHERE age > $1").await?;

    let mut batches = Encoder::from_stmt(&stmt)?.encode_rows(stmt.query().bind(18).fetch(&pool));
    while let Some(batch) = batches.try_next().await? {
        println!("{} rows", batch.num_rows());
    }
    Ok(())
}
```

Timestamps become `Timestamp(Microsecond, _)`, arrays become `List`, and types
with a text form (`numeric`, `uuid`, `json`, ranges, geometry, network
addresses) become `Utf8`. A type with no faithful mapping, such as `tsvector` or
a custom enum, is an error from `from_stmt`; nothing is written as a
placeholder.

### Changing column types

Implement `PgTypeMapping` to map a type everywhere, handing the rest to the
default:

```rust
use arrow_encoder::arrow::datatypes::DataType;
use arrow_encoder::codec::postgres::{DefaultPgTypeMapping, PgTypeMapping};
use postgres_types::Type;

struct MyMapping;

impl PgTypeMapping for MyMapping {
    fn resolve(&self, tp: &Type) -> Option<DataType> {
        match tp.name() {
            "mood" => Some(DataType::Utf8), // a custom enum: its label
            _ => DefaultPgTypeMapping.resolve(tp),
        }
    }
}
```

Then use `Encoder::from_stmt_with(&MyMapping, &stmt)`. To choose the type of
individual columns, pass your own schema:

```rust,no_run
use arrow_encoder::arrow::datatypes::{DataType, Field, Schema};
use arrow_encoder::{Encoder, PgCodec};
use sqlx::{Executor, PgPool, Statement};
async fn run(pool: PgPool) -> Result<(), Box<dyn std::error::Error>> {
    let stmt = pool.prepare("SELECT id, price FROM products").await?;
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("price", DataType::Decimal128(10, 2), true),
    ]);
    let batches = Encoder::new(PgCodec, &schema)?.encode_rows(stmt.query().fetch(&pool));
    Ok(())
}

```

A value whose column has an arrow type that `PgCodec` can't produce, such as
`Int8`, is a row error.

Columns are matched by name. If a query repeats a name (`SELECT a.id, b.id`),
keep the schema in the query's column order.

## MySQL → Arrow

There are three adapters, all opt-in features. With the
[mysql](https://docs.rs/mysql) crate (`mysql-sync`):

```rust,ignore
use arrow_encoder::Encoder;

let stmt = db.prep("SELECT * FROM users WHERE age > ?")?;
let encoder = Encoder::from_stmt(&stmt)?;

for batch in encoder.encode_mysql(db.exec_iter(&stmt, (18,))?) {
    println!("{} rows", batch?.num_rows());
}
```

With [mysql_async](https://docs.rs/mysql_async) (`mysql-async`):

```rust,ignore
let stmt = db.prep("SELECT * FROM users WHERE age > ?").await?;
let encoder = Encoder::from_stmt(&stmt)?;
let mut batches = encoder.encode_mysql_async(db.exec_stream(&stmt, (18,)).await?);
```

With sqlx (`mysql-sqlx`), it's the same code as for Postgres:

```rust,ignore
let stmt = pool.prepare("SELECT * FROM users WHERE age > ?").await?;
let mut batches = Encoder::from_stmt(&stmt)?.encode_rows(stmt.query().bind(18).fetch(&pool));
```

Results of plain queries, such as `query_iter`, work too. For other libraries,
turn on `mysql-core` and build a `MysqlRow` per row.

### MySQL column types

| MySQL type                              | arrow type                                   |
| --------------------------------------- | -------------------------------------------- |
| integers                                | the same size, `Int8` … `UInt64`             |
| `TINYINT(1)`, `BOOLEAN`                 | `Boolean`                                    |
| `BIT`                                   | `UInt64`                                     |
| `FLOAT`, `DOUBLE`                       | `Float32`, `Float64`                         |
| `DECIMAL(p, s)`                         | `Decimal128(p, s)`, `Decimal256` over 38 digits; `Utf8` with sqlx |
| `CHAR`, `VARCHAR`, `TEXT`               | `Utf8`                                       |
| `ENUM`, `SET`, `JSON`                   | `Utf8`                                       |
| `BINARY`, `VARBINARY`, `BLOB`           | `Binary`                                     |
| `DATE`                                  | `Date32`                                     |
| `DATETIME`, `TIMESTAMP`                 | `Timestamp(Microsecond, None)`               |
| `TIME`                                  | `Time64(Microsecond)`                        |
| `YEAR`                                  | `UInt16`                                     |

Other types, such as `GEOMETRY`, are an error from `from_stmt` until you choose
one, with a `MysqlTypeMapping` and `from_stmt_with` or with your own schema.

A value that doesn't fit is a row error. The ones to watch for:

- **`TINYINT(1)`** can hold more than 0 and 1. If yours does, map it to `Int8`.
- **`TIME`** can be negative or longer than a day. Map it to
  `Duration(Microsecond)` if you store intervals.
- **Zero dates** (`0000-00-00`) become null with
  `MysqlCodec::default().with_zero_dates_as_null(true)`.

MySQL sends a `TIMESTAMP` in the session's time zone without naming it, so the
column has none. To get UTC, run `SET time_zone = '+00:00'` (sqlx does this by
default) and map the type to `Timestamp(Microsecond, Some("UTC".into()))`.

sqlx doesn't report the size of a `DECIMAL`, and takes text with a binary
collation, such as `utf8mb4_bin`, for `Binary`. Choose the types of such columns
yourself.

### MySQL driver versions

The adapters work with `mysql` 26 to 28 and `mysql_async` 0.35 to 0.37. If yours
isn't the newest of these, Cargo builds both versions, and the compiler reports
mismatched types. Make them one, for example:

```sh
cargo update -p mysql@28 --precise 27.0.0
```

## SQLite → Arrow

Both adapters are opt-in features. With [rusqlite](https://docs.rs/rusqlite)
(`sqlite-rusqlite`):

```rust,ignore
use arrow_encoder::Encoder;

let mut stmt = db.prepare("SELECT * FROM users WHERE age > ?1")?;
let encoder = Encoder::from_stmt(&stmt)?;

for batch in encoder.encode_rusqlite(stmt.query([18])?) {
    println!("{} rows", batch?.num_rows());
}
```

With sqlx (`sqlite-sqlx`), it's the same code as for Postgres:

```rust,ignore
let stmt = db.prepare("SELECT * FROM users WHERE age > ?1").await?;
let mut batches = Encoder::from_stmt(&stmt)?.encode_rows(stmt.query().bind(18).fetch(&mut db));
```

For other libraries, turn on `sqlite-core` and build a `SqliteRow` per row:

```rust,ignore
use arrow_encoder::codec::sqlite::{SqliteCodec, SqliteRow, SqliteValue};

let row = SqliteRow::new([("id", SqliteValue::Integer(1)), ("name", SqliteValue::Null)]);
let batches = Encoder::new(SqliteCodec::default(), &schema)?.encode([row]);
```

### Column types

`from_stmt` goes by the types in `CREATE TABLE`:

| declared type                           | arrow type                     |
| --------------------------------------- | ------------------------------ |
| `INTEGER`, `BIGINT`, anything with `INT` | `Int64`                        |
| `REAL`, `DOUBLE`, `FLOAT`               | `Float64`                      |
| `NUMERIC`, `DECIMAL` (rusqlite only)    | `Float64`                      |
| `TEXT`, `VARCHAR`, `CLOB`               | `Utf8`                         |
| `JSON` (rusqlite only)                  | `Utf8`                         |
| `BLOB`                                  | `Binary`                       |
| `BOOLEAN`                               | `Boolean`                      |
| `DATE`                                  | `Date32`                       |
| `TIME`                                  | `Time64(Microsecond)`          |
| `DATETIME`, `TIMESTAMP`                 | `Timestamp(Microsecond, None)` |

Expressions such as `count(*)` have no declared type, so they are an error until
you choose one. Do that by name with a `SqliteTypeMapping` and
`from_stmt_with`, or pass your own schema:

```rust,ignore
struct MyMapping;

impl SqliteTypeMapping for MyMapping {
    fn resolve(&self, column: &str, decl_type: Option<&str>) -> Option<DataType> {
        match column {
            "total" => Some(DataType::Int64),
            _ => DefaultSqliteTypeMapping.resolve(column, decl_type),
        }
    }
}
```

SQLite lets any column hold any value. One that doesn't fit the arrow type, such
as text in an `INTEGER` column, is a row error.

Dates and timestamps are read as SQLite's own functions do: ISO-8601 text,
integer Unix seconds, or real Julian days, in UTC. If you store milliseconds, use
`SqliteCodec::default().with_integer_timestamps(TimeUnit::Millisecond)`.

### SQLite versions

A program can link SQLite only once. The rusqlite adapter works with rusqlite
0.32 to 0.44, but with sqlx 0.8 in the same build it has to be 0.32. This crate
doesn't bundle SQLite for rusqlite: turn on `bundled` in your own rusqlite
dependency if you need it.

## Renaming columns

By default a column reads the source field of the same name. To read another:

```rust
use arrow_encoder::{Encoder, JsonCodec};
use arrow_encoder::arrow::datatypes::{DataType, Field, Schema};
use serde_json::json;
let schema = Schema::new(vec![Field::new("user_id", DataType::Int32, false)]);

let encoder = Encoder::new(JsonCodec::default(), &schema)?.rename("user_id", "userId")?;
let batch = encoder.encode([json!({"userId": 1})]).next().unwrap()?;
assert_eq!(batch.schema().field(0).name(), "user_id");
Ok::<(), Box<dyn std::error::Error>>(())
```

`rename_all` takes a closure from column name to source name, for a map or a
naming convention. Both are resolved up front, so they cost nothing per row.

## Batches and errors

```rust,ignore
use arrow_encoder::{Encoder, JsonCodec, OnRowError};
use arrow_encoder::arrow::datatypes::{DataType, Field, Schema};
use serde_json::json;
let schema = Schema::new(vec![Field::new("n", DataType::Int32, false)]);
let rows = [json!({"n": 1}), json!({"n": "oops"}), json!({"n": 3})];

let mut batches = Encoder::new(JsonCodec::default(), &schema)?
    .with_batch_size(1024) // default: 8192
    .with_on_row_error(OnRowError::Skip) // default: Fail
    .encode(&rows);

for batch in batches.by_ref() {
    assert_eq!(batch?.num_rows(), 2);
}
assert_eq!(batches.skipped(), 1);
Ok::<(), Box<dyn std::error::Error>>(())
```

With `OnRowError::Fail`, a bad row is returned as `BatchError::Row`, naming the
column and the row's position in the input. It doesn't end the iterator: keep
going to continue with the next row, or stop with `?`.

Other errors do end it. If the encoder's own state may be damaged, every later
call returns `BatchError::Poisoned`.

### Pushing rows yourself

```rust
use arrow_encoder::arrow::datatypes::{DataType, Field, Schema};
use arrow_encoder::{Encoder, JsonCodec};
use serde_json::json;
let schema = Schema::new(vec![Field::new("n", DataType::Int32, false)]);
let mut encoder = Encoder::new(JsonCodec::default(), &schema)?.with_batch_size(2);

assert!(encoder.push(&json!({"n": 1}))?.is_none());
let full = encoder.push(&json!({"n": 2}))?; // this row filled the batch
assert_eq!(full.unwrap().num_rows(), 2);

encoder.push(&json!({"n": 3}))?;
let rest = encoder.flush()?; // whatever is left
assert_eq!(rest.unwrap().num_rows(), 1);
Ok::<(), Box<dyn std::error::Error>>(())
```

`encode_ref` does the same for a whole iterator, and `encode_stream` /
`encode_stream_ref` accept an async stream of `Result<Row, _>`.

### Writing files

`into_reader()` gives you arrow's `RecordBatchReader`:

```rust
use arrow_encoder::arrow::ipc::writer::FileWriter;
use arrow_encoder::arrow::record_batch::RecordBatchReader;
use arrow_encoder::arrow::datatypes::{DataType, Field, Schema};
use arrow_encoder::{Encoder, JsonCodec};
use serde_json::json;
let schema = Schema::new(vec![Field::new("n", DataType::Int32, false)]);
let rows = [json!({"n": 1})];
let file = Vec::new();

let reader = Encoder::new(JsonCodec::default(), &schema)?.encode(&rows).into_reader();
let mut writer = FileWriter::try_new(file, &reader.schema())?;
for batch in reader {
    writer.write(&batch?)?;
}
writer.finish()?;
Ok::<(), Box<dyn std::error::Error>>(())
```

Parquet's `ArrowWriter` works the same way.

## JSON options

```rust
use arrow_encoder::JsonCodec;
use arrow_encoder::codec::json::BinaryStrings;

let codec = JsonCodec::default().with_binary_strings(BinaryStrings::Hex);
```

| setter                       | default                                       | alternatives                            |
| ---------------------------- | --------------------------------------------- | --------------------------------------- |
| `with_binary_strings`        | `Base64`                                      | `Utf8Bytes`, `Hex`                      |
| `with_numeric_timestamps`    | `ColumnUnit`: numbers use the column's unit   | `Unit(TimeUnit)`, `Reject`              |
| `with_date_format`           | `Iso8601`: `%Y-%m-%d`                         | `Custom(vec![...])` with chrono formats |
| `with_stringify_fallback`    | `false`: a non-string in a text column errors | `true` stores it as JSON text           |
| `with_lenient_interval_keys` | `false`: unknown interval keys error          | `true` ignores them                     |

Decimal digits beyond the column's scale are truncated, not rounded. (Binary
floats from SQLite and MySQL are the exception: they round.)

## Custom sources

Implement `Codec` to encode your own row type: `locate` finds a column's value
in the row, and one `coerce_<type>` method per arrow type you support converts
it.

```rust
use arrow_encoder::arrow::{datatypes::Field, error::ArrowError};
use arrow_encoder::{Codec, Coerced, Ctx, types};

struct User {
    name: String,
    age: i32,
}

enum Value<'a> {
    Text(&'a str),
    Int(i32),
}

struct UserCodec;

impl Codec for UserCodec {
    type Row = User;
    type Error = ArrowError;
    type Source<'r> = Value<'r>;

    fn locate<'r>(&self, field: &Field, user: &'r User) -> Option<Value<'r>> {
        match field.name().as_str() {
            "name" => Some(Value::Text(&user.name)),
            "age" => Some(Value::Int(user.age)),
            _ => None,
        }
    }

    fn coerce_utf8(&self, value: Value, ctx: &mut Ctx<types::Utf8>) -> Coerced<ArrowError> {
        Ok(match value {
            Value::Text(text) => ctx.set(text.into()),
            Value::Int(int) => ctx.set(int.to_string().into()),
        })
    }

    fn coerce_int32(&self, value: Value, ctx: &mut Ctx<types::Int32>) -> Coerced<ArrowError> {
        Ok(match value {
            Value::Int(int) => ctx.set(int),
            Value::Text(_) => ctx.defer(), // not handled here
        })
    }
}
use arrow_encoder::arrow::datatypes::{DataType, Schema};
let schema = Schema::new(vec![
     Field::new("name", DataType::Utf8, false),
     Field::new("age", DataType::Int32, false),
 ]);
let users = [User { name: "Alice".into(), age: 30 }];
let batch = arrow_encoder::Encoder::new(UserCodec, &schema)?.encode(&users).next().unwrap()?;
assert_eq!(batch.num_rows(), 1);
Ok::<(), Box<dyn std::error::Error>>(())
```

A deferred value becomes null, or an error if the column isn't nullable. To try
a second codec first, combine two with `encode::Fallback`.

## Features

**Exactly one** `arrow-NN` feature must be enabled. To use another version than
the default, turn default features off:

```toml
[dependencies]
arrow-encoder = { version = "0.0.1", default-features = false, features = ["arrow-57", "json"] }
```

| feature                 | default    | contents                                            |
| ----------------------- | ---------- | --------------------------------------------------- |
| `arrow-54` … `arrow-60` | `arrow-60` | the Arrow major version                             |
| `json`                  | yes        | `JsonCodec`, for `serde_json::Value` rows           |
| `postgres-sqlx`         | yes        | sqlx queries; includes `postgres-core` and `async`  |
| `postgres-core`         |            | `PgCodec` for raw Postgres values, without a client |
| `mysql-sync`            |            | mysql queries; includes `mysql-core`                |
| `mysql-async`           |            | mysql_async queries; includes `mysql-core` and `async` |
| `mysql-sqlx`            |            | sqlx queries; includes `mysql-core` and `async`     |
| `mysql-core`            |            | `MysqlCodec` for `MysqlRow`s, without a client      |
| `sqlite-rusqlite`       |            | rusqlite queries; includes `sqlite-core`            |
| `sqlite-sqlx`           |            | sqlx queries; includes `sqlite-core` and `async`    |
| `sqlite-core`           |            | `SqliteCodec` for `SqliteRow`s, without a client    |
| `async`                 |            | `encode_stream`                                     |

The matching arrow crate is re-exported as `arrow_encoder::arrow`.

## Development

```sh
just            # list the available recipes
just test       # unit tests and the examples in this file
just test-all   # the same, on every arrow version
just test-pg    # integration tests against Postgres in Docker
just test-mysql # the same, against MySQL
just lint
```
