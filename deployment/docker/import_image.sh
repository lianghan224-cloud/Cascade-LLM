#!/bin/bash
set -euo pipefail
file=${1:?Usage: import_image.sh /absolute/path/image.tar}
(cd "$(dirname "$file")" && sha256sum -c "$(basename "$file").sha256")
docker load -i "$file"
