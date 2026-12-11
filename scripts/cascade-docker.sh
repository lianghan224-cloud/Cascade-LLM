#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
action=${1:-doctor}; if (($#)); then shift; fi
case "$action" in
 build) exec "$root/deployment/docker/build.sh" "$@" ;;
 deploy) exec "$root/deployment/docker/deploy.sh" "$@" ;;
 *) cd "$root"; exec docker compose --env-file .env -f deployment/docker/docker-compose.yml run --rm cascade "$action" "$@" ;;
esac
