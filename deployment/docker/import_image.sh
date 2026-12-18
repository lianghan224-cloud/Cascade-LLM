#!/bin/bash
set -euo pipefail
verify_only=0
if [[ ${1:-} == --verify-only ]]; then verify_only=1; shift; fi
[[ $# == 1 ]] || { echo "Usage: import_image.sh [--verify-only] /path/to/image.tar" >&2; exit 2; }
file=$1
# Verify locally before any Docker operation. Never extract archive members to disk.
identity=$(python3 -I - "$file" <<'PY'
import hashlib, json, os, re, sys, tarfile
from pathlib import Path

file = Path(sys.argv[1])
def fail(message):
    sys.exit("Offline bundle rejected: " + message)

def require(condition, detail):
    if not condition:
        fail(detail)

try:
    expected = (file.name, file.name + ".inspect.json", "cascade_quick.py", "import_image.sh")
    checks = {}
    for line in Path(str(file) + ".sha256").read_text(encoding="ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        require(match and match[2] in expected and match[2] not in checks, "invalid checksum inventory")
        checks[match[2]] = match[1]
    require(set(checks) == set(expected), "incomplete checksum inventory")
    for name, checksum in checks.items():
        with (file.parent / name).open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        require(digest.hexdigest() == checksum, f"checksum mismatch: {name}")

    metadata, = json.loads(Path(str(file) + ".inspect.json").read_bytes())
    ident = metadata["Id"]
    tag, = metadata["RepoTags"]
    revision = metadata["Config"]["Labels"]["org.opencontainers.image.revision"]
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", ident), "invalid image ID")
    require(re.fullmatch(r"[a-z0-9][a-z0-9._:/-]*:[A-Za-z0-9_][A-Za-z0-9_.-]*", tag), "invalid image tag")
    require(re.fullmatch(r"[0-9a-f]{40}", revision), "missing committed source revision")
    require(revision == os.environ.get("CASCADE_EXPECT_REVISION", revision), "source revision mismatch")
    with tarfile.open(file, "r:") as archive:
        def read(name):
            members = [member for member in archive.getmembers() if member.name == name]
            require(len(members) == 1, f"missing or duplicate archive metadata member: {name}")
            member = members[0]
            require(member.isfile() and member.size <= 16 * 1024 * 1024, f"invalid metadata member: {name}")
            return archive.extractfile(member).read()
        entry, = json.loads(read("manifest.json"))
        require(entry["RepoTags"] == [tag], "archive tag differs from inspect metadata")
        config = read(entry["Config"])
        require("sha256:" + hashlib.sha256(config).hexdigest() == ident, "archive ID differs from inspect metadata")
        require(json.loads(config)["config"]["Labels"]["org.opencontainers.image.revision"] == revision,
                "archive revision differs from inspect metadata")
    print(tag, ident, revision)
except (OSError, UnicodeError, ValueError, KeyError, TypeError, tarfile.TarError) as exc:
    fail(str(exc))
PY
)
read -r tag image_id revision <<< "$identity"
if (( verify_only )); then
    printf 'BUNDLE_OK %s %s %s\n' "$tag" "$image_id" "$revision"
    exit
fi
command -v docker >/dev/null || { echo "Docker CLI unavailable on this host." >&2; exit 2; }
# Do not interpret a daemon/permission failure as an absent tag.
existing=$(docker image ls --no-trunc --quiet "$tag")
[[ -z $existing || $existing == "$image_id" ]] || {
    echo "Refusing to replace existing $tag ($existing). Retag or remove it explicitly first." >&2; exit 2;
}
if [[ -z $existing ]]; then
    docker image load --input "$file"
fi
actual=$(docker image inspect --format '{{.Id}} {{index .Config.Labels "org.opencontainers.image.revision"}}' "$tag")
[[ $actual == "$image_id $revision" ]] || { echo "Imported image identity mismatch." >&2; exit 2; }
printf 'IMAGE_READY %s %s %s\n' "$tag" "$image_id" "$revision"
