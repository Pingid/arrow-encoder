# Arrow majors with a matching `arrow-NN` feature. The features are mutually
# exclusive, so `--all-features` never builds; recipes take a version instead.
arrow_versions := "54 55 56 57 58 59 60"
arrow := "60"

# Everything besides arrow
features := "json,postgres-sqlx,sqlite-rusqlite,sqlite-sqlx,mysql-sync,mysql-async,mysql-sqlx"

compose := "docker compose -f databases/compose.yaml"
export DATABASE_URL := env("DATABASE_URL", "postgres://test:test@localhost/test")
export MYSQL_URL := env("MYSQL_URL", "mysql://test:test@127.0.0.1:3306/test")

[default]
[private]
help:
    @'{{ just_executable() }}' --justfile '{{ justfile() }}' --list --unsorted

# Type-check everything, benches included
[group('build')]
check version=arrow:
    cargo check --all-targets --no-default-features --features arrow-{{ version }},{{ features }}

# Type-check each source on its own, and none
[group('build')]
check-features version=arrow:
    #!/usr/bin/env bash
    set -euo pipefail
    for extra in "" ,json ,json,async ,postgres-core ,postgres-sqlx ,sqlite-core ,sqlite-rusqlite ,sqlite-sqlx ,mysql-core ,mysql-sync ,mysql-async ,mysql-sqlx; do
        echo "==> arrow-{{ version }}$extra"
        cargo check --quiet --lib --no-default-features --features "arrow-{{ version }}$extra"
    done

# Run clippy, failing on any warning
[group('build')]
lint version=arrow:
    cargo clippy --all-targets --no-default-features --features arrow-{{ version }},{{ features }} -- -D warnings

# Format the code
[group('build')]
fmt:
    cargo fmt

# Build the API docs; pass --open to view them
[group('build')]
doc *args:
    cargo doc --no-deps --lib {{ args }}

# Run unit tests (SQLite included), e.g. `just test 57 decimal`
[group('test')]
test version=arrow *args:
    cargo test --no-default-features --features arrow-{{ version }},{{ features }} {{ args }}

# Run unit tests on every arrow version
[group('test')]
test-all:
    #!/usr/bin/env bash
    set -euo pipefail
    for version in {{ arrow_versions }}; do
        echo "==> arrow-$version"
        '{{ just_executable() }}' --justfile '{{ justfile() }}' test "$version" --quiet
    done

# Run the Postgres integration tests (starts the database and leaves it up)
[group('test')]
test-pg version=arrow: db-up
    cargo test --no-default-features --features arrow-{{ version }},postgres-sqlx --lib codec::postgres::sqlx -- --ignored

# Run the MySQL integration tests (starts the database and leaves it up)
[group('test')]
test-mysql version=arrow: (db-up "mysql")
    cargo test --no-default-features --features arrow-{{ version }},mysql-sync,mysql-async,mysql-sqlx --lib codec::mysql -- --ignored

# Run the benchmarks
[group('test')]
bench *args:
    cargo bench --bench standalone {{ args }}

# Start a database (postgres or mysql) and wait until it is healthy
[group('database')]
db-up service="postgres":
    {{ compose }} up -d --wait {{ service }}

# Stop the databases and discard their data
[group('database')]
db-down:
    {{ compose }} down

# Open psql in the running Postgres
[group('database')]
db-shell:
    {{ compose }} exec postgres psql -U test -d test
