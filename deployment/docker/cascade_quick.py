#!/usr/bin/env python3
"""Offline Cascade runtime launcher for Linux (Python 3.9+ and local Docker)."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import uuid
import signal
import tempfile

SHA = r"[0-9a-f]{64}"
COMMIT = r"[0-9a-f]{40}"
GPU = r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"


def require(condition, message):
    if not condition:
        raise ValueError(message)


_endpoint = None


def docker(*args, capture=True, timeout=60):
    env = os.environ.copy()
    if _endpoint is not None:
        env.pop("DOCKER_CONTEXT", None)
        env["DOCKER_HOST"] = _endpoint
        for key in ("DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH"):
            env.pop(key, None)
    result = subprocess.run(["docker", *args], text=True, check=True, env=env,
                            stdout=subprocess.PIPE if capture else None, timeout=timeout)
    return (result.stdout or "").strip()


def model_path(value):
    requested = Path(value).expanduser()
    require(not requested.is_symlink(), "Bind a real local directory, not a symlink.")
    path = requested.resolve(strict=True)
    require(path.is_dir() and path != Path("/") and not any(
        c in str(path) for c in ',:"\n\r'), "Choose a model directory without comma, colon, quote or newline.")
    require(os.access(path, os.R_OK | os.X_OK), f"Cannot read/traverse model directory: {path}")
    return path


def check_daemon():
    # DOCKER_CONTEXT overrides DOCKER_HOST; don't contact an unchecked daemon.
    global _endpoint
    _endpoint = None
    context = os.environ.get("DOCKER_CONTEXT")
    require(not context or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", context), "Invalid context name.")
    host = None if context else os.environ.get("DOCKER_HOST")
    if not host:
        args = [context] if context else []
        host = docker("context", "inspect", *args,
                      "--format", "{{.Endpoints.docker.Host}}")
    require(re.fullmatch(r"unix:///(?!/)[^\s?#,]+", host) and ".." not in Path(host[7:]).parts,
            "Switch to a local Docker context with a Unix socket; remote Docker is unsupported.")
    _endpoint = host
    docker("info", "--format", "{{.ServerVersion}}")


def inspect_image(ref):
    require(re.fullmatch(r"sha256:" + SHA, ref) or
            re.fullmatch(r"[a-z0-9][a-z0-9._:/-]*@sha256:" + SHA, ref),
            "--image must be a trusted local sha256 image ID or repository@sha256 digest, not a tag.")
    out = docker("image", "inspect", "--format",
                 '{{.Id}} {{index .Config.Labels "org.opencontainers.image.revision"}}', ref).split()
    require(len(out) == 2 and re.fullmatch(r"sha256:" + SHA, out[0]) and
            re.fullmatch(COMMIT, out[1]), "Image must have an exact source revision label; import the matching runtime image.")
    require(not ref.startswith("sha256:") or ref == out[0], "Docker returned a different image ID than requested.")
    return out


def command(image, action, model=None, gpu=None, checksum=None, name=None):
    # Root invocation never grants root inside the image. Other callers retain
    # numeric identity so their private read-only checkpoints can be traversed.
    uid, gid = (os.getuid(), os.getgid()) if os.getuid() else (1000, 1000)
    args = ["run", "--pull=never", "--rm", "--read-only", "--network=none", "--no-healthcheck",
            "--cap-drop=ALL", "--security-opt=no-new-privileges:true", "--user", f"{uid}:{gid}",
            "--shm-size=2g", "--tmpfs", "/tmp:rw,nosuid,nodev,mode=1777,size=1g"]
    for tmp in ("cache", "results"):
        args += ["--tmpfs", f"/{tmp}:rw,nosuid,nodev,uid={uid},gid={gid},mode=0700,size=1g"]
    for group in (os.getgroups() if os.getuid() else []):
        if group not in (0, gid):
            args += ["--group-add", str(group)]
    if name:
        args += ["--name", name]
    args += ["-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1"]
    if model:
        args += ["--mount", f"type=bind,src={model},dst=/checkpoint,readonly,bind-recursive=disabled"]
    if gpu:
        args += ["--cgroupns=host", "--gpus", f"device={gpu}", "--ulimit", "memlock=-1:-1", "-e",
                 f"AUTHORIZED_GPU_UUID={gpu}", "-e", f"NVIDIA_VISIBLE_DEVICES={gpu}",
                 "-e", "CUDA_VISIBLE_DEVICES=0", "-e", "NVIDIA_DRIVER_CAPABILITIES=compute,utility"]
    else:
        args += ["-e", "NVIDIA_VISIBLE_DEVICES=void", "-e", "CUDA_VISIBLE_DEVICES=-1"]
    if checksum:
        args += ["-e", f"CASCADE_QUICK_CHECKPOINT_SHA256={checksum}"]
    return args + [image] + (["doctor", "--mode", "quick"] if action == "doctor" else [f"quick-{action}"])


@contextmanager
def gpu_lock(gpu):
    lock_path = f"/tmp/cascade-{gpu}.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "Unexpected GPU lock file; ask its owner to inspect it.")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Selected GPU is busy (Cascade lock held); wait or coordinate with its user.") from exc
        yield
    finally:
        os.close(fd)


def check_host_gpu(gpu):
    def smi(query):
        return subprocess.check_output(["nvidia-smi", "-i", gpu, query,
                                        "--format=csv,noheader,nounits"], text=True, timeout=15).strip()
    target = smi("--query-gpu=uuid")
    require(target == gpu, "Selected physical GPU UUID was not found in local nvidia-smi.")
    require(not smi("--query-compute-apps=pid"), "Selected GPU is busy; no processes were stopped.")


def invoke(image, action, *, capture=False, timeout=120, **options):
    # A private cidfile identifies our container even if the Docker client exits
    # early. Never remove by tag, by guessed name or by a GPU owner process.
    with tempfile.TemporaryDirectory(prefix="cascade-quick-") as tmp:
        cid = Path(tmp) / "owned.cid"
        argv = command(image, action, name="cascade-quick-" + uuid.uuid4().hex, **options)
        argv[1:1] = ["--cidfile", str(cid)]
        try:
            return docker(*argv, capture=capture, timeout=timeout)
        except BaseException:
            try:
                if cid.exists() and not cid.is_symlink():
                    owned = cid.read_text(encoding="ascii").strip()
                    if re.fullmatch(SHA, owned):
                        docker("container", "rm", "--force", owned, timeout=30)
                    else:
                        print("Missing valid Docker container ID, verify " + argv[argv.index("--name")+1],
                              file=sys.stderr)
                elif not cid.exists():
                    print("No container ID returned, verify " + argv[argv.index("--name")+1], file=sys.stderr)
            except (OSError, subprocess.SubprocessError, ValueError):
                print("Removal unconfirmed, verify " + argv[argv.index("--name")+1], file=sys.stderr)
            raise


def check_doctor(image, revision):
    raw = invoke(image, "doctor", capture=True, timeout=60)
    payload = json.loads(raw.removeprefix("source integrity verify OK\n"))
    require(isinstance(payload, dict), "Malformed runtime doctor response.")
    manifest = payload.get("image_manifest") or {}
    require(isinstance(manifest, dict), "Malformed image identity.")
    require(payload.get("ok") is True and manifest.get("git_commit") == revision and
            manifest.get("image_type") == "runtime" and manifest.get("provider_bundle") == "generic",
            "Runtime doctor or image revision/bundle check failed. Import the matching runtime image.")
    return payload


def run():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("doctor", "plan", "demo", "serve", "stop"))
    parser.add_argument("--image", help="trusted, already imported image ID or immutable repository digest")
    parser.add_argument("--source-commit", help="expected 40-hex revision from the delivery record")
    parser.add_argument("--model", help="readable local Qwen3-8B BF16 safetensors checkpoint directory")
    parser.add_argument("--gpu", help="one complete physical NVIDIA GPU UUID from nvidia-smi -L")
    parser.add_argument("--checkpoint-sha256", help="optional aggregate checkpoint digest from a trusted record (demo)")
    args = parser.parse_args()
    if args.action in {"serve", "stop"}:
        parser.error("P1 NOT_RUN: persistent host-facing serving is not shipped; use the loopback demo.")
    if not args.image:
        parser.error("--image is required; no image is pulled or built implicitly.")
    if bool(args.model) != (args.action in {"plan", "demo"}):
        parser.error("--model is required for plan and demo only.")
    if bool(args.gpu) != (args.action == "demo") or (args.gpu and not re.fullmatch(GPU, args.gpu)):
        parser.error("demo requires one full physical --gpu GPU-UUID; doctor and plan never use GPUs.")
    if args.source_commit and not re.fullmatch(COMMIT, args.source_commit):
        parser.error("--source-commit must be a full 40-hex source revision.")
    if args.checkpoint_sha256 and (args.action != "demo" or not re.fullmatch(SHA, args.checkpoint_sha256)):
        parser.error("--checkpoint-sha256 needs a 64-hex digest and demo.")
    model = model_path(args.model) if args.model else None
    check_daemon()
    image, revision = inspect_image(args.image)
    require(not args.source_commit or revision == args.source_commit, "Image revision differs from the requested source commit.")
    payload = check_doctor(image, revision)
    print(json.dumps({"image_id": image, "source_commit": revision, "doctor": "PASS"}), file=sys.stderr)
    if args.action == "doctor":
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif args.action == "plan":
        invoke(image, "plan", model=model)
    else:
        gpu = "GPU-" + args.gpu[4:].lower()
        with gpu_lock(gpu):
            check_host_gpu(gpu)
            invoke(image, "demo", model=model, gpu=gpu,
                   checksum=args.checkpoint_sha256, timeout=900)


def interrupted(signum, frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    try:
        signal.signal(signal.SIGTERM, interrupted)
        run()
    except FileNotFoundError as error:
        sys.exit("Install Docker on this Linux host and import the runtime image." if error.filename == "docker"
                 else "Install the NVIDIA driver and confirm host nvidia-smi works." if error.filename == "nvidia-smi"
                 else f"Path does not exist: {error.filename}")
    except subprocess.CalledProcessError as error:
        print("Docker command failed. Check daemon/socket permission, local image availability and the error above.",
              file=sys.stderr)
        sys.exit(error.returncode if error.returncode > 0 else 128 - error.returncode)
    except subprocess.TimeoutExpired:
        print("Quickstart timed out. Check the local container state.", file=sys.stderr)
        sys.exit(124)
    except (ValueError, OSError) as error:
        sys.exit(f"Quickstart failed: {error}")
    except KeyboardInterrupt:
        sys.exit(130)
