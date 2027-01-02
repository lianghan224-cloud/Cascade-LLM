#!/bin/bash
set -euo pipefail
# Bootstrap trust is external. Verify both tools and the checksum file before invoking this script.
exec python3 -IB - "$0" "$@" <<'PY'
import argparse
import fcntl
import gzip
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import tarfile

REV = "org.opencontainers.image.revision"
VERSION = "org.opencontainers.image.version"
HEX = r"[0-9a-f]{64}"
LIMIT = 16 << 20


def require(ok, why):
    if not ok:
        raise ValueError(why)


def unique(items):
    mapping = {}
    for key, value in items:
        require(key not in mapping, "duplicate metadata key")
        mapping[key] = value
    return mapping


def read(data):
    return json.loads(data, object_pairs_hook=unique)


def checksum(f):
    value = hashlib.sha256()
    for block in iter(lambda: f.read(1 << 20), b""):
        value.update(block)
    return value.hexdigest()


def seal(p):
    with p.open("rb") as f:
        return checksum(f)


def stat_key(p):
    s = p.lstat()
    require(stat.S_ISREG(s.st_mode) and s.st_nlink == 1, "linked or non-regular bundle member")
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def inventory(path, script):
    require(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.tar", path.name), "expected image.tar")
    root = path.parent
    require(root.resolve(strict=True) == root, "use a physical bundle directory")
    names = (path.name, path.name+".inspect.json", "cascade_quick.py", "import_image.sh")
    listing = root/(path.name+".sha256")
    present = {p.name for p in root.iterdir()}
    require(present == set(names) | {listing.name}, "need the complete five-file bundle, no extras")
    before = {root/k:stat_key(root/k) for k in present}
    require(listing.stat().st_size <= 4096 and seal(listing) == os.getenv("CASCADE_EXPECT_SHA256"),
            "expected external checksum-file SHA256")
    hashes = {}
    for line in listing.read_text(encoding="ascii").splitlines():
        match = re.fullmatch("("+HEX+r")  (.+)", line)
        require(match and match[2] in names and match[2] not in hashes, "invalid checksum inventory")
        hashes[match[2]] = match[1]
    require(set(hashes) == set(names), "incomplete checksum inventory")
    for name in names:
        require(before[root/name][2] and seal(root/name) == hashes[name], "checksum mismatch: "+name)
    require(seal(script) == hashes["import_image.sh"], "wrong version of the importer")
    inspect = root/names[1]
    require(inspect.stat().st_size <= LIMIT, "oversize inspection record")
    data = read(inspect.read_bytes())
    require(type(data) is list and len(data) == 1, "one inspected image required")
    meta = data[0]
    ident = meta["Id"]
    require(re.fullmatch("sha256:"+HEX, ident), "invalid image ID")
    require(type(meta["RepoTags"]) is list and len(meta["RepoTags"]) == 1, "one tag required")
    tag = meta["RepoTags"][0]
    require(re.fullmatch(r"[a-z0-9][a-z0-9._:/-]*:[A-Za-z0-9_][A-Za-z0-9_.-]*",tag)
            and not tag.startswith("sha256:"), "explicit local tag required")
    labels = meta["Config"]["Labels"]
    rev = labels[REV]
    require(re.fullmatch("[0-9a-f]{40}", rev) and rev == os.getenv("CASCADE_EXPECT_REVISION"),
            "source revision mismatch or missing expected revision")
    require(meta["Os"] == "linux" and meta["Architecture"] == "amd64"
            and type(labels[VERSION]) is str and labels[VERSION], "unexpected runtime metadata")
    return before, tag, ident, rev, labels[VERSION], meta


def archive_data(archive, tag, ident, revision, version, meta):
    members = {}
    for item in archive:
        name = item.name
        path = PurePosixPath(name)
        require(name not in members, "duplicate archive metadata or layer")
        require(path.parts and path.as_posix() == name and not path.is_absolute() and ".." not in path.parts
                and "\\" not in name and (item.isfile() or item.isdir()), "unsafe archive member")
        members[name] = item

    def regular(name):
        item = members.get(name)
        require(item and item.isfile() and item.size > 0, "absent or empty archive member")
        return item

    def contents(name):
        item = regular(name)
        require(item.size <= LIMIT, "oversize archive metadata")
        with archive.extractfile(item) as f:
            return f.read()

    manifest = read(contents("manifest.json"))
    require(type(manifest) is list and len(manifest) == 1, "one archive image required")
    entry = manifest[0]
    require(entry["RepoTags"] == [tag], "archive tag differs from inspect metadata")
    if "repositories" in members:
        repo, suffix = tag.rsplit(":",1)
        names = read(contents("repositories"))
        require(type(names) is dict and set(names) == {repo} and type(names[repo]) is dict and
                set(names[repo]) == {suffix} and re.fullmatch(HEX, names[repo][suffix]),
                "conflicting legacy repository")
    config = contents(entry["Config"])
    require("sha256:"+hashlib.sha256(config).hexdigest() == ident, "archive image ID mismatch")
    parsed = read(config)
    require(parsed["os"] == "linux" and parsed["architecture"] == "amd64", "image platform mismatch")
    labels = parsed["config"]["Labels"]
    require(labels[REV] == revision and labels[VERSION] == version, "archive version mismatch")
    layer_names = entry["Layers"]
    diffids = parsed["rootfs"]["diff_ids"]
    require(parsed["rootfs"]["type"] == "layers" and type(layer_names) is list and layer_names
            and type(diffids) is list and len(layer_names) == len(diffids), "incomplete image layers")
    if "RootFS" in meta:
        require(meta["RootFS"]["Type"] == "layers" and meta["RootFS"]["Layers"] == diffids,
                "inspection layers differ from config")
    layers = []
    for name, diffid in zip(layer_names, diffids):
        layer = regular(name)
        with archive.extractfile(layer) as stream:
            magic = stream.read(2)
            stream.seek(0)
            uncompressed = gzip.GzipFile(fileobj=stream) if magic == b"\x1f\x8b" else stream
            require("sha256:"+checksum(uncompressed) == diffid, "layer content differs from image ID")
        layers.append(layer)
    # Newer Docker save archives also carry a content-addressed OCI index. Check its
    # selected descriptor rather than trusting a second, potentially different tag.
    if "index.json" in members or "oci-layout" in members:
        require(read(contents("oci-layout"))["imageLayoutVersion"] == "1.0.0", "unsupported OCI layout")
        index = read(contents("index.json"))
        require(index["schemaVersion"] == 2 and len(index["manifests"]) == 1, "ambiguous OCI index")
        ref = index["manifests"][0]
        aliases = {tag}
        if "/" not in tag:
            aliases.add("docker.io/library/"+tag)
        if "/" in tag and not any(c in tag.split("/")[0] for c in ".:"):
            aliases.add("docker.io/"+tag)
        for key in ("io.containerd.image.name","org.opencontainers.image.ref.name"):
            if key in ref.get("annotations", {}):
                allowed = aliases if key == "io.containerd.image.name" else aliases | {tag.rsplit(":",1)[1]}
                require(ref["annotations"][key] in allowed, "conflicting OCI tag")

        def blob(desc):
            require(re.fullmatch("sha256:"+HEX, desc["digest"]), "wrong OCI digest")
            name = "blobs/sha256/"+desc["digest"][7:]
            item = regular(name)
            require(type(desc["size"]) is int and desc["size"] == item.size, "wrong OCI size")
            with archive.extractfile(item) as f:
                require("sha256:"+checksum(f) == desc["digest"], "wrong OCI content")
            return name

        image = read(contents(blob(ref)))
        require(image["schemaVersion"] == 2 and blob(image["config"]) == entry["Config"]
                and [blob(d) for d in image["layers"]] == layer_names, "OCI and Docker manifest mismatch")
    return config, layers


def local_env():
    context = os.getenv("DOCKER_CONTEXT")
    host = None if context else os.getenv("DOCKER_HOST")
    if not host:
        extra = [context] if context else []
        host = subprocess.check_output(["docker","context","inspect",*extra,"--format",
                                        "{{.Endpoints.docker.Host}}"], text=True).strip()
    require(re.fullmatch(r"unix:///[^\s?#]+",host), "local Docker Unix socket required")
    env = dict(os.environ, DOCKER_HOST=host)
    env.pop("DOCKER_CONTEXT", None)
    return env


def send(archive, config, layers, ident, env):
    # Never submit RepoTags, repositories or OCI aliases to the daemon. Stream only the
    # checked config and its layers in a single anonymous Docker save manifest.
    key = ident[7:]+".json"
    names = ["layer-%d/layer.tar"%i for i in range(len(layers))]
    manifest = json.dumps([dict(Config=key,RepoTags=[],Layers=names)]).encode()
    with subprocess.Popen(["docker","image","load"],stdin=subprocess.PIPE,env=env,
                          stdout=subprocess.DEVNULL) as loader:
        with loader.stdin as stream, tarfile.open(fileobj=stream,mode="w|") as dst:
            for name, data in (("manifest.json",manifest),(key,config)):
                item = tarfile.TarInfo(name)
                item.size = len(data)
                dst.addfile(item, BytesIO(data))
            for name, src in zip(names,layers):
                item = tarfile.TarInfo(name)
                item.size = src.size
                with archive.extractfile(src) as data:
                    dst.addfile(item,data)
        require(loader.wait() == 0, "Docker load failed")


def install(archive, config, layers, tag, ident, revision, unchanged):
    env = local_env()

    def docker(*cmd):
        return subprocess.check_output(["docker", *cmd],env=env,text=True).strip()

    def current():
        value = docker("image","ls","--no-trunc","--quiet",tag)
        require(value in ("",ident), "Refusing to replace existing "+tag)
        return value

    def check(ref):
        actual = docker("image","inspect","--format",
                        '{{.Id}} {{index .Config.Labels "org.opencontainers.image.revision"}}',ref)
        require(actual == ident+" "+revision, "imported image identity mismatch")

    fd = os.open("/tmp/cascade-image-"+str(os.getuid())+".lock",
                 os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK,0o600)
    try:
        item = os.fstat(fd)
        require(stat.S_ISREG(item.st_mode) and item.st_nlink==1 and item.st_uid==os.getuid(),
                "invalid local image lock")
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not current():
            unchanged()
            send(archive,config,layers,ident,env)
            check(ident)
            unchanged()
            if not current():
                docker("image","tag",ident,tag)
        check(tag)
    finally:
        os.close(fd)


def main():
    cli = argparse.ArgumentParser(prog="import_image.sh", allow_abbrev=False)
    cli.add_argument("--verify-only", action="store_true")
    cli.add_argument("archive", type=Path)
    args = cli.parse_args(sys.argv[2:])
    path = args.archive.absolute()
    before, tag, ident, revision, version, meta = inventory(path, Path(sys.argv[1]))

    def unchanged():
        require(all(stat_key(p)==stamp for p,stamp in before.items()) and
                set(path.parent.iterdir())==set(before), "bundle changed during verification")

    with tarfile.open(path, "r:") as archive:
        config, layers = archive_data(archive,tag,ident,revision,version,meta)
        unchanged()
        if not args.verify_only:
            install(archive,config,layers,tag,ident,revision,unchanged)
    print("BUNDLE_OK" if args.verify_only else "IMAGE_READY",tag,ident,revision)


try:
    main()
except (OSError, ValueError, TypeError, IndexError, KeyError, EOFError, tarfile.TarError,
        subprocess.CalledProcessError) as exc:
    sys.exit("Offline bundle rejected: "+str(exc))
PY
