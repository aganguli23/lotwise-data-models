#!/usr/bin/env bash
# Load the exported tables into a local Postgres database: schema first, then every data/tables/*.csv.gz.
#   ./load_tables.sh lotwise_simple
set -euo pipefail
DB="${1:-lotwise_simple}"
HERE="$(cd "$(dirname "$0")" && pwd)"
createdb "$DB" 2>/dev/null || true
psql -q "$DB" -f "$HERE/db/schema.sql" >/dev/null
for f in "$HERE"/data/tables/*.csv.gz; do
  t="$(basename "$f" .csv.gz)"
  psql -q "$DB" -c "TRUNCATE $t CASCADE" >/dev/null
  gunzip -c "$f" | psql -q "$DB" -c "\copy $t FROM STDIN WITH (FORMAT csv, HEADER)"
  echo "loaded $t"
done
