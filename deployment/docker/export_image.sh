#!/bin/bash
set -euo pipefail
[[ $# == 1 ]] || { echo "Usage: export_image.sh /existing/bundle-directory/image.tar" >&2; exit 2; }
directory=$(cd -- "$(dirname -- "$1")" && pwd)
file=$(basename -- "$1")
[[ $file =~ ^[A-Za-z0-9_.-]+\.tar$ ]] || { echo "Expected a simple .tar filename." >&2; exit 2; }
tag=${CASCADE_IMAGE:-cascade-llm:cleaned}
files=("$file" "$file.inspect.json" cascade_quick.py import_image.sh "$file.sha256")
for name in "${files[@]}"; do
    [[ ! -e $directory/$name && ! -L $directory/$name ]] ||
        { echo "Refusing to overwrite $directory/$name" >&2; exit 2; }
done
stage=$(mktemp -d "$directory/.cascade-image.XXXXXX")
committed=0
cleanup() {
    if (( ! committed )); then
        for name in "${files[@]}"; do
            if [[ ! -L $directory/$name && $stage/$name -ef $directory/$name ]]; then
                rm -- "$directory/$name"
            fi
        done
    fi
    rm -rf -- "$stage"
}
trap cleanup EXIT
image_id=$(docker image inspect --format '{{.Id}}' "$tag")
# Compare the manifest produced by the actual runtime to its OCI revision label.
revision=$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$image_id")
[[ $revision =~ ^[0-9a-f]{40}$ ]] || { echo "Image lacks committed build provenance." >&2; exit 2; }
# Verify before each read, even when using an explicit entrypoint to keep the
# launcher bytes on stdout separate from the verifier's diagnostic output.
runtime_read() {
    docker run --pull=never --rm --network none --read-only --no-healthcheck --cap-drop ALL \
        --security-opt no-new-privileges:true --entrypoint /bin/bash \
        "$image_id" -ec '
            python3 -I /usr/local/libexec/cascade-source-integrity.py verify \
              --root /opt/cascade --strict runtime \
              --stamp /usr/local/share/cascade/source-attestation.json >&2
            exec "$@"
        ' cascade-export "$@"
}
runtime_read /opt/cascade/venv/bin/python -I -c 'import json, sys; m=json.load(open("/opt/cascade/image-manifest.json")); sys.exit(0 if m["git_commit"]==sys.argv[1] and m["image_type"]=="runtime" else "runtime revision mismatch")' "$revision"
# Bundle the launcher and importer from the same immutable image ID as the tar.
for name in cascade_quick.py import_image.sh; do
    runtime_read /bin/cat "/opt/cascade/deployment/docker/$name" > "$stage/$name"
    [[ -s $stage/$name ]] || { echo "Missing image launcher component: $name" >&2; exit 2; }
    chmod 0555 "$stage/$name"
done
docker image inspect "$tag" | python3 -I -c '
import json, sys
meta, = json.load(sys.stdin)
if meta["Id"] != sys.argv[1] or sys.argv[2] not in meta["RepoTags"]:
    raise SystemExit("Image tag changed or is not an explicit local tag")
json.dump([dict(meta, RepoTags=[sys.argv[2]])], sys.stdout, indent=2)
' "$image_id" "$tag" > "$stage/$file.inspect.json"
docker image save --output "$stage/$file" "$tag"
(cd "$stage" && sha256sum -- "$file" "$file.inspect.json" cascade_quick.py import_image.sh > "$file.sha256")
bash "$stage/import_image.sh" --verify-only "$stage/$file"
# Hard links within the destination filesystem refuse overwrite atomically.
for name in "${files[@]}"; do ln -T -- "$stage/$name" "$directory/$name"; done
committed=1
