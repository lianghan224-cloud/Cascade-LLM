#!/bin/bash
set -euo pipefail
file=${1:?Usage: export_image.sh /absolute/path/image.tar}
[[ ! -e "$file" ]] || { echo "Refusing overwrite" >&2; exit 2; }
docker image inspect "${CASCADE_IMAGE:-cascade-llm:cleaned}" > "$file.inspect.json"
docker save -o "$file" "${CASCADE_IMAGE:-cascade-llm:cleaned}"
(cd "$(dirname "$file")" && sha256sum "$(basename "$file")" > "$(basename "$file").sha256")
