"""Run the seven CPU methods whose boundaries differ from their sibling tests.

Each profile has a fresh interpreter and checks an explicit, frozen list of IDs.
This runner never changes the network, CUDA or collection rules in the matrix.
"""
import argparse
import ctypes
import hashlib
import importlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
from tools.run_cpu_matrix import CONFIG, load, require, sha


def profile_ids(config, profile):
    cases = config["isolated_cpu"][profile]
    require(cases["reason"].strip() and cases["methods"], "missing isolated scope")
    result = []
    for module, selectors in cases["methods"].items():
        require(module.isidentifier() and module.startswith("test_") and selectors,
                "invalid isolated module")
        for selector in selectors:
            cls, _, name = selector.partition(".")
            require(cls.isidentifier() and name.isidentifier() and name.startswith("test_"),
                    "invalid isolated method")
            result.append("tests." + module + "." + selector)
    require(len(set(result)) == len(result), "duplicate isolated ID")
    frozen = {"mixed_loopback": "1b5d15f165520667d1a335577559c66279734aac1c99676e7f054f1a7a0532c5",
              "mocked_loader": "f206c3f02efd1563aefad29fb2a872c932a3760b9833fb9df0e13e03a4f3f595"}
    require(hashlib.sha256("\n".join(result).encode()).hexdigest() == frozen[profile],
            "unreviewed isolated method")
    return result


def boundary(profile, event, args):
    if event in ("socket.bind", "socket.connect", "socket.sendto", "socket.sendmsg",
                 "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"):
        endpoint = args[0] if event.startswith("socket.get") else args[1]
        host = endpoint[0] if isinstance(endpoint, tuple) else endpoint
        if profile != "mixed_loopback" or host not in ("127.0.0.1", "::1", b"127.0.0.1", b"::1"):
            return "network " + event
    if event == "ctypes.dlopen" and any(x in str(args[0]).lower()
                                        for x in ("cuda", "nvrtc", "nvidia", "nvml", "cupti")):
        return "real CUDA library"
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0])
        if path.startswith(("/dev/nvidia", "/proc/driver/nvidia", str(Path.home() / "models") + os.sep)):
            return "device or model file"
    if event in ("subprocess.Popen", "os.system", "os.posix_spawn", "os.exec", "os.fork"):
        return "external process"
    return None


def install_guard(profile, violations):
    def deny(reason):
        violations.append(reason)
        raise RuntimeError(reason)

    def audit(event, args):
        reason = boundary(profile, event, args)
        if reason:
            deny(reason)

    # Inspect the installed distribution before importing anything from torch.
    pins = dict(line.split("=", 1) for line in (ROOT / "deployment/docker/versions.env").read_text().splitlines()
                if line and not line.startswith("#"))
    cpu = pins["PYTORCH_VERSION"] + "+cpu"
    require(metadata.version("torch") == cpu and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
            and os.environ.get("NVIDIA_VISIBLE_DEVICES") == "void"
            and os.environ.get("HF_HUB_OFFLINE") == os.environ.get("TRANSFORMERS_OFFLINE") == "1",
            "isolated CPU wheel and offline environment required")
    import torch
    require(torch.__version__ == cpu and torch.version.cuda is None, "CPU build required")
    sys.addaudithook(audit)

    def trace(frame, event, arg):
        if event == "call":
            code = frame.f_code
            if code in blocked:
                deny("torch.cuda." + code.co_name)
            if code.co_filename.endswith("/generic_cuda/nvrtc.py"):
                if code.co_name == "_load_nvrtc":
                    if profile != "mocked_loader" or not isinstance(ctypes.CDLL, Mock):
                        deny("loader requires patched CDLL")
                elif code.co_name in ("__init__", "_compile", "_load", "launch"):
                    deny("NVRTC or CUDA driver")
        if event == "c_call" and getattr(arg, "__name__", "").startswith("_cuda_"):
            if arg.__name__ != "_cuda_isInBadFork":
                deny("torch C CUDA")
        return trace

    blocked = set()
    for name in ("_lazy_init init is_available device_count current_device set_device get_device_name "
                 "get_device_properties get_device_capability current_stream default_stream stream device "
                 "Event Stream synchronize mem_get_info memory_allocated memory_reserved max_memory_allocated "
                 "max_memory_reserved get_allocator_backend is_current_stream_capturing empty_cache ipc_collect").split():
        fn = getattr(torch.cuda, name, None)
        if fn is None:
            continue
        if hasattr(fn, "__code__"):
            blocked.add(fn.__code__)
        if name in ("Event", "Stream"):
            from torch._streambase import _EventBase, _StreamBase
            base = _EventBase if name == "Event" else _StreamBase
            replacement = type("Blocked" + name, (base,), {"__new__": lambda *_a, **_kw: deny("CUDA object")})
        else:
            replacement = lambda *_a, _name=name, **_kw: deny("torch.cuda." + _name)
        setattr(torch.cuda, name, replacement)
    torch.cuda.is_available = lambda: False
    torch.cuda.device_count = lambda: 0
    sys.setprofile(trace)
    threading.setprofile(trace)
    return cpu


class Recorded(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed = []

    def addSuccess(self, test):
        self.passed.append(test.id())
        super().addSuccess(test)


def run(profile, out):
    out.mkdir(parents=True, exist_ok=False)
    config_sha = sha(CONFIG)
    ids = profile_ids(load(CONFIG), profile)
    record = dict(profile=profile, status="FAIL", profiles_sha256=config_sha,
                  expected=ids, python=sys.executable, pid=os.getpid(), guard_violations=[],
                  sources={}, passed=[])
    try:
        record["torch"] = install_guard(profile, record["guard_violations"])
        suite = unittest.TestSuite()
        for ident in ids:
            module_name, class_name, method = ident.rsplit(".", 2)
            path = ROOT / (module_name.replace(".", "/") + ".py")
            record["sources"][module_name] = sha(path)
            module = importlib.import_module(module_name)
            cls = vars(module)[class_name]
            require(Path(module.__file__).resolve() == path and issubclass(cls, unittest.TestCase)
                    and cls.__module__ == module_name and callable(vars(cls)[method]), "wrong test source")
            suite.addTest(cls(method))
        require([case.id() for case in suite] == ids, "isolated ID drift")
        result = unittest.TextTestRunner(verbosity=2, resultclass=Recorded).run(suite)
        record.update(passed=result.passed, tests_run=result.testsRun, skipped=len(result.skipped),
                      failures=len(result.failures), errors=len(result.errors))
        require(result.wasSuccessful() and result.passed == ids and result.testsRun == len(ids)
                and not (result.skipped or result.expectedFailures or result.unexpectedSuccesses
                         or record["guard_violations"]) and config_sha == sha(CONFIG)
                and all(sha(ROOT / (name.replace(".", "/") + ".py")) == digest
                        for name, digest in record["sources"].items()), "isolated CPU replay failed")
        record["status"] = "PASS"
    finally:
        sys.setprofile(None)
        threading.setprofile(None)
        (out / "result.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("mixed_loopback", "mocked_loader"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.profile, args.output)
