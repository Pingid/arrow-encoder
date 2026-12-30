#!/bin/bash
set -euo pipefail

echo "Starting PostgreSQL database..."
docker compose -f databases/compose.yaml up -d --wait postgres

echo "Running PostgreSQL Arrow encoder tests..."
DATABASE_URL=postgres://test:test@localhost/test cargo test --features postgres-sqlx -- --nocapture --ignored

echo "Stopping database..."
docker compose -f databases/compose.yaml down
