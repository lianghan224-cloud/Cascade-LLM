#!/usr/bin/env bash
set -euo pipefail

OUTPUT="${TMPDIR:-/tmp}/cascade-healthcheck.json"
exec /usr/local/bin/cascade-entrypoint doctor --mode quick --require-cuda --output "${OUTPUT}" >/dev/null
