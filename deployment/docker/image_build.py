"""Build-time helper. The five-file offline transport never imports this module."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REV = "org.opencontainers.image.revision"
VERSION = "org.opencontainers.image.version"
TAG = os.environ.get("CASCADE_IMAGE", "cascade-llm:cleaned")
TOOLS = ("cascade_quick.py", "import_image.sh")
DOCKER_ENV = None


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def run(command, *, show=False, **options):
    result = subprocess.run(command, check=True, stdout=None if show else subprocess.PIPE, **options)
    return result.stdout or b""


def docker(*args, show=False):
    require(DOCKER_ENV is not None, "no local Docker endpoint")
    return run(["docker", *args], env=DOCKER_ENV, show=show)


def local_daemon():
    # Never let a context switch select a different endpoint after this check.
    global DOCKER_ENV
    context = os.getenv("DOCKER_CONTEXT")
    host = None if context else os.getenv("DOCKER_HOST")
    if not host:
        args = [context] if context else []
        host = run(["docker", "context", "inspect", *args,
                    "--format", "{{.Endpoints.docker.Host}}"]).decode().strip()
    require(re.fullmatch(r"unix:///[^\s?#]+", host), "local Docker Unix socket required")
    DOCKER_ENV = {k: v for k, v in os.environ.items() if k not in ("DOCKER_CONTEXT", "BUILDX_BUILDER",
                                                                 "BUILDKIT_HOST")}
    DOCKER_ENV["DOCKER_HOST"] = host
    docker("info", "--format", "{{.ServerVersion}}")


@contextmanager
def tag_lock():
    # Coordinate local Cascade clients. Docker itself has no atomic tag-if-absent operation.
    path = "/tmp/cascade-image-" + str(os.getuid()) + ".lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        entry = os.fstat(fd)
        require(stat.S_ISREG(entry.st_mode) and entry.st_nlink == 1 and entry.st_uid == os.getuid(),
                "invalid image lock")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def inspect(ref):
    result, = json.loads(docker("image", "inspect", ref))
    require(re.fullmatch("sha256:[0-9a-f]{64}", result["Id"]), "invalid image ID")
    labels = result["Config"]["Labels"]
    require(re.fullmatch("[0-9a-f]{40}", labels[REV]) and labels[VERSION], "uncommitted runtime")
    require(result["Os"] == "linux" and result["Architecture"] == "amd64", "expected linux/amd64")
    require(ref == result["Id"] or ref in result["RepoTags"], "image tag drift")
    return result


def runtime(ident, item):
    # Enforce the normal attestation even with an overridden entrypoint.
    return docker("run", "--pull=never", "--rm", "--network=none", "--read-only", "--no-healthcheck",
                  "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
                  "-e", "NVIDIA_VISIBLE_DEVICES=void", "-e", "CUDA_VISIBLE_DEVICES=-1",
                  "--entrypoint", "/bin/bash", ident, "-ec",
                  "python3 -IB /usr/local/libexec/cascade-source-integrity.py verify "
                  "--root /opt/cascade --strict runtime --stamp /usr/local/share/cascade/source-attestation.json >&2\n"
                  'exec /bin/cat "$1"', "read-image", "/opt/cascade/"+item)


def verify_runtime(meta, expected):
    manifest = json.loads(runtime(meta["Id"], "image-manifest.json"))
    labels = meta["Config"]["Labels"]
    require(manifest["git_commit"] == labels[REV] == expected and
            manifest["cascade_version"] == labels[VERSION] and
            manifest["image_type"] == "runtime" and manifest["provider_bundle"] == "generic",
            "runtime provenance mismatch")


def build():
    root = HERE.parents[1]

    def git(*args):
        return run(["git", "--no-optional-locks", *args], cwd=root).decode().strip()

    require(Path(git("rev-parse", "--show-toplevel")).resolve() == root, "complete Git checkout required")
    rev = git("rev-parse", "--verify", "HEAD")
    require(re.fullmatch("[0-9a-f]{40}", rev) and all(os.getenv(k, rev) == rev for k in
            ("CASCADE_EXPECT_REVISION", "GIT_COMMIT", "GITHUB_SHA")), "revision mismatch")
    require(not git("status", "--porcelain=v1", "--untracked-files=all", "--ignore-submodules=none"),
            "dirty or untracked checkout")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp)/"source.tar"
        stage = Path(tmp)/"source"
        stage.mkdir()
        # A fresh committed tree excludes ignored files, host caches and later working-copy changes.
        git("archive", "--format=tar", "--output="+str(archive), rev)
        run(["tar", "-xf", archive, "-C", stage])
        os.chdir(stage)
        run([sys.executable, "-IB", "deployment/docker/source_integrity.py", "verify", "--root", stage],
            show=True)
        versions = Path("docker/versions.env")
        require(versions.resolve(strict=True) == stage/"deployment/docker/versions.env", "version source drift")
        keys = ("CUDA_IMAGE_VERSION", "UBUNTU_VERSION", "CASCADE_VERSION", "PYTORCH_VERSION",
                "CUDA_VERSION", "PROVIDER_ABI", "EXECUTION_PLAN_SCHEMA", "RUN_REPORT_SCHEMA")
        values = {}
        for line in versions.read_text().splitlines():
            key, sep, value = line.partition("=")
            if key in keys:
                require(sep and key not in values and re.fullmatch(r"[A-Za-z0-9_.+-]+", value),
                        "invalid build variable")
                values[key] = value
        require(set(values) == set(keys), "missing image version")
        options = dict(values, GIT_COMMIT=rev, PROVIDER_BUNDLE="generic", IMAGE_TYPE="runtime")
        iid = Path(tmp)/"image.id"
        local_daemon()
        with tag_lock():
            require(not docker("image", "ls", "--no-trunc", "--quiet", TAG).strip(),
                    "build tag already exists, choose a fresh CASCADE_IMAGE")
            cmd = ["build", "--pull=false", "--iidfile", str(iid), "-f", "deployment/docker/Dockerfile",
                   "--target", "runtime"]
            for key, value in options.items():
                cmd.extend(["--build-arg", key+"="+value])
            docker(*cmd, ".", show=True)
            ident = iid.read_text().strip()
            require(re.fullmatch("sha256:[0-9a-f]{64}", ident), "invalid build ID")
            meta = inspect(ident)
            require(meta["Id"] == ident and meta["Config"]["Labels"][VERSION] == values["CASCADE_VERSION"],
                    "build image mismatch")
            verify_runtime(meta, rev)
            require(not docker("image", "ls", "--no-trunc", "--quiet", TAG).strip(), "build tag changed")
            docker("image", "tag", ident, TAG)
            tagged = inspect(TAG)
            require(tagged["Id"] == ident and tagged["Config"]["Labels"][REV] == rev, "build tag mismatch")
            print("BUILT", TAG, ident, rev)
        os.chdir(root)


def export(target):
    name = target.name
    require(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.tar", name), "expected an image.tar filename")
    destination = target.absolute().parent
    require(destination.parent.resolve(strict=True) == destination.parent and not destination.is_symlink(),
            "use a private physical destination")
    require(not destination.exists() or (destination.is_dir() and not any(destination.iterdir())),
            "bundle directory must be new or empty")
    require(all((HERE/k).is_file() and not (HERE/k).is_symlink() for k in TOOLS),
            "matching launcher and importer required")
    local_daemon()
    with tag_lock(), tempfile.TemporaryDirectory(prefix=".cascade-", dir=destination.parent) as tmp:
        stage = Path(tmp)
        original = inspect(TAG)
        ident = original["Id"]
        labels = original["Config"]["Labels"]
        revision = labels[REV]
        verify_runtime(original, os.getenv("CASCADE_EXPECT_REVISION", revision))
        for tool in TOOLS:
            data = runtime(ident, "deployment/docker/"+tool)
            require(data and data == (HERE/tool).read_bytes(), "different or missing image tool: "+tool)
            (stage/tool).write_bytes(data)
            (stage/tool).chmod(0o555)
        # Export only provenance fields. Never include general environment variables or host paths.
        subset = dict(Id=ident, RepoTags=[TAG], Config={"Labels": {REV: revision, VERSION: labels[VERSION]}},
                      Os=original["Os"], Architecture=original["Architecture"])
        (stage/(name+".inspect.json")).write_text(json.dumps([subset], indent=2))
        docker("image", "save", "--output", stage/name, TAG)
        require(inspect(TAG)["Id"] == ident, "image tag changed during export")
        checks = stage/(name+".sha256")
        checks.write_text("".join(sha(stage/k)+"  "+k+"\n" for k in (name, name+".inspect.json", *TOOLS)))
        policy = dict(os.environ, CASCADE_EXPECT_REVISION=revision, CASCADE_EXPECT_SHA256=sha(checks))
        run(["bash", HERE/"import_image.sh", "--verify-only", stage/name], env=policy, show=True)
        record = dict(tag=TAG, revision=revision, image_id=ident,
                      files={k: sha(stage/k) for k in (*TOOLS, checks.name)})
        require(not destination.is_symlink(), "destination replaced")
        # One rename on the destination volume. No incremental publication or cleanup of user files.
        stage.rename(destination)
        print("BUNDLE_RECORD", json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    try:
        require(re.fullmatch(r"[a-z0-9][a-z0-9._:/-]*:[A-Za-z0-9_][A-Za-z0-9_.-]*", TAG), "explicit tag required")
        if sys.argv[1:] == ["build"]:
            build()
        elif len(sys.argv) == 3 and sys.argv[1] == "export":
            export(Path(sys.argv[2]))
        else:
            raise ValueError("Usage: build.sh or export_image.sh new-directory/image.tar")
    except (ValueError, OSError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        sys.exit("Image operation refused: "+str(exc))
