"""One device lease, common to monitored Native campaigns, timing and installed probes.

Site-specific decisions are made by the launcher. An ordinary inference process
does not import a scheduler client or infer permission from visible devices.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


HEARTBEAT_SECONDS = 25
COMPUTE_MODES = ("Default","Exclusive_Process","Exclusive Process")
RUNTIME_ENV = dict(PYTHONDONTWRITEBYTECODE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def uuid_ok(value):
    return bool(isinstance(value,str) and re.fullmatch(
        r"GPU-[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}",value,re.ASCII)
        and int(value[4:].replace("-",""),16))


def pci_address(value):
    match = re.fullmatch(r"([0-9a-f]{4,8}):([0-9a-f]{2}):([0-9a-f]{2})[.]([0-7])",value,re.I)
    require(match is not None, "invalid PCI address")
    return "%08X:%02X:%02X.%d" % tuple(int(x,16) for x in match.groups())


def node_name():
    return socket.gethostname().split(".")[0]


def limits(cfg):
    defaults = dict(min_free_mib=2048, min_start_free_mib=22528, max_idle_used_mib=512,
                    idle_samples=3, sample_interval_s=2)
    require(isinstance(cfg,dict) and cfg.keys() <= defaults.keys(), "unrecognized device limits")
    result = dict(defaults,**cfg)
    require(all(type(v) is int for v in result.values())
            and 2048 <= result["min_free_mib"] < result["min_start_free_mib"]
            and 0 <= result["max_idle_used_mib"] <= 512 and 3 <= result["idle_samples"]
            and 2 <= result["sample_interval_s"] <= 60, "invalid device limits or safety margin")
    return result


def reservation_evidence(env, binding):
    """Optional legacy report metadata. A site reservation never follows from visibility."""
    if env.get("SLURM_JOB_ID") and (binding is None or binding["mode"]=="slurm"):
        from tools.practical_slurm import reservation_evidence as evidence
        return evidence(env,binding)
    return {"scheduler":None}, False


def rental_masks(env, uuid):
    # CUDA ordinals are local. Only the driver check can connect one to the leased UUID.
    for key in ("NVIDIA_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES"):
        mask=env.get(key)
        require(mask is None or mask==uuid or (key=="NVIDIA_VISIBLE_DEVICES" and mask=="all")
                or re.fullmatch(r"0|[1-9][0-9]*",mask), "invalid or foreign rental device mask")


def active(env):
    """Require a live, unchanged launcher record even if legacy authorization flags exist."""
    file = env.get("CASCADE_DEVICE_BINDING","")
    require(file and Path(file).is_absolute(), "missing device authorization")
    path = Path(file)
    require(path.is_file() and not path.is_symlink(), "invalid device authorization file")
    info = path.stat()
    require(info.st_uid == os.getuid() and info.st_mode & 0o077 == 0, "private authorization record required")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == env.get("CASCADE_DEVICE_SHA256"), "device record changed")
    record = json.loads(raw)
    uid = record["uuid"]
    visible = record["visible"]
    require(record["schema"] == "cascade.native.device.v1" and record["node"] == node_name()
            and record["uid"] == os.getuid() and record["mode"] in ("direct","rental","slurm")
            and re.fullmatch("[0-9a-f]{32}",record["session_id"])
            and re.fullmatch("[0-9a-f]{64}",record["policy_sha256"])
            and record["authorization"]["basis"].strip() and uuid_ok(uid)
            and record["minor"].isdecimal() and record["name"].strip()
            and re.fullmatch(r"sm[0-9]{2,3}",record["sm"]) and pci_address(record["pci"])
            and record["limits"] == limits(record["limits"]), "invalid authorization or device")
    require(env.get("CUDA_VISIBLE_DEVICES") == visible and (visible == uid or visible.isdecimal())
            and env.get("NVIDIA_VISIBLE_DEVICES") not in ("none","void","","-1")
            and env.get("CASCADE_GPU_AUTHORIZED") == "yes" and env.get("ALLOCATED_GPU_UUID") == uid,
            "unauthorized or changed visible device")
    now = time.time()
    expiry = record["authorization"].get("expires_at")
    require(record["authorization"].get("starts_at",0) <= record["issued_at"] <= now
            and (expiry is None or now < expiry), "expired authorization")
    if record["mode"] == "slurm":
        grant = record.get("scheduler")
        require(grant and all(grant[k] == record[k] for k in ("node","uuid","minor","pci","name")),
                "allocation differs from binding")
    else:
        auth = record["authorization"]
        require(auth["allow_direct"] is True and re.fullmatch(r"[0-9a-f]{64}",auth["evidence_sha256"])
                and (auth.get("uuids") == "unallocated" or
                     (isinstance(auth.get("uuids"),list) and uid in auth["uuids"]))
                and (record["mode"] != "rental" or expiry is not None), "explicit direct-use authorization required")
    if record["mode"]=="rental":
        require(auth["uuids"]==[uid], "lease does not cover exactly this physical card")
        rental_masks(env,uid)
        if record["sm"]=="sm89" or record["name"]=="NVIDIA L40S" or auth.get("target")=="l40s":
            require(record["sm"]=="sm89" and record["name"]=="NVIDIA L40S"
                    and record["limits"]["min_start_free_mib"]>=43008
                    and type(auth.get("starts_at")) is int and type(auth.get("host_memory_mib")) is int
                    and auth["host_memory_mib"]>=49152,"invalid L40S lease")
    pulse = path.with_suffix(".live")
    require(pulse.is_file() and -1 <= now-pulse.stat().st_mtime < HEARTBEAT_SECONDS, "launcher stopped or heartbeat lost")
    return record


def cards(xml, processes=None):
    devices = {}
    for gpu in ET.fromstring(xml).findall("gpu"):
        uuid = gpu.findtext("uuid","")
        minor = gpu.findtext("minor_number","")
        bus = pci_address(gpu.findtext("pci/pci_bus_id",""))
        name = gpu.findtext("product_name","")
        require(uuid_ok(uuid) and minor.isdecimal() and minor not in devices and name
                and all(v["uuid"] != uuid and v["pci"] != bus for v in devices.values()),
                "ambiguous device metadata")
        devices[minor] = dict(uuid=uuid, minor=minor, pci=bus, name=name)
        if processes is not None:
            # Include graphics/display contexts that --query-compute-apps omits.
            processes[minor] = {int(proc.findtext("pid",""))
                                for proc in gpu.findall("processes/process_info")}
    require(devices,"no physical device metadata")
    return devices


def inventory(uuid=None, *, processes=None):
    args = ["nvidia-smi","-q","-x"]
    if uuid is not None:
        require(uuid_ok(uuid),"full physical UUID required")
        args.extend(["-i",uuid])
    return cards(subprocess.check_output(args,timeout=6), processes)


def verify_driver(binding, device, sm, name):
    require(device["gpu_uuid"].lower() == binding["uuid"][4:].replace("-","").lower()
            and pci_address(binding["pci"]) == pci_address(device["pci"])
            and binding["sm"] == sm and binding["name"] == name, "CUDA device does not match authorization")


def visible_identity(binding):
    """Check the effective driver mask before Torch creates any CUDA context."""
    import ctypes
    from tools.qualify_generic_decode import gpu_driver_id
    driver = ctypes.CDLL("libcuda.so.1")
    count = ctypes.c_int()
    require(driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0
            and count.value == 1, "expected one visible CUDA device")
    card = gpu_driver_id()
    require(card["gpu_uuid"] == binding["uuid"][4:].replace("-","").lower()
            and pci_address(card["pci"]) == pci_address(binding["pci"]),
            "driver selector differs from authorized physical card")


def smoke():
    binding = active(os.environ)
    visible_identity(binding)
    import torch
    from layer_streaming.attention_target import AttentionTarget
    from tools.research_old_model_replay import research_hw
    require(torch.cuda.device_count()==1,"exactly one visible device required")
    torch.cuda.init()
    card = research_hw(torch, AttentionTarget(binding["sm"]))
    props = torch.cuda.get_device_properties(0)
    sm = "sm%d%d" % (props.major,props.minor)
    verify_driver(binding,card,sm,props.name)
    require(torch.cuda.is_bf16_supported(), "BF16 not supported")
    x = torch.ones((32,32),device="cuda",dtype=torch.bfloat16)
    require(((x@x) == 32).all().item(), "BF16 smoke failed")
    print(json.dumps(dict(card=card,sm=sm,name=props.name,bf16=True,
                          session_id=binding["session_id"],torch=str(torch.__version__))))


@contextmanager
def frozen_admission(enabled, root):
    """Adapt only the frozen launcher’s decimal-ordinal precondition to an exact UUID.

    No device-mask change. Retain the C8 torch/build/SM checks, additionally
    verify the actual CUDA driver UUID and PCI address before loading weights.
    """
    if not enabled or os.environ.get("CUDA_VISIBLE_DEVICES","").isdecimal():
        yield
        return
    binding = active(os.environ)
    require(binding["visible"] == binding["uuid"], "C8 requires one physical UUID")
    from tools import qualify_generic_decode as frozen
    root = Path(root).resolve()
    require(Path(frozen.__file__).resolve() == root/"tools/qualify_generic_decode.py"
            and subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
                == "f277da2637e8ab55e582ae5691781c31ff32a25d"
            and not subprocess.check_output(["git","-C",str(root),"status","--porcelain"]),
            "UUID compatibility is restricted to pristine C8")

    def gpu(torch, target=None):
        require(target is not None and target.sm == binding["sm"] and binding == active(os.environ),
                "wrong C8 target or authorization")
        require(str(torch.__version__) == "2.4.1+cu121" and torch.version.cuda == "12.1",
                "baseline requires Torch 2.4.1+cu121")
        require(torch.cuda.device_count() == 1 and target.matches(torch.cuda.get_device_capability(0)),
                "C8 visible width or capability")
        torch.cuda.set_device(0)
        verify_driver(binding, frozen.gpu_driver_id(), target.sm, torch.cuda.get_device_name(0))
        print("C8_EXTERNAL_UUID_ADMISSION",binding["uuid"],flush=True)
        return torch.device("cuda:0")

    # The old entry helper rejects every non-decimal selector. Scope the
    # replacement to this child. All loaded identities and operators stay C8.
    prior = frozen.gpu
    try:
        frozen.gpu = gpu
        yield
    finally:
        frozen.gpu = prior


def frozen_capture():
    import runpy
    root = Path.cwd().resolve()
    sys.path.insert(0,str(root))
    if not hasattr(hashlib,"file_digest"):
        def file_digest(f,name):
            h = hashlib.new(name)
            for block in iter(lambda:f.read(1<<20),b""):
                h.update(block)
            return h
        hashlib.file_digest = file_digest
        print("C8_PY310_SHA256_STREAM",flush=True)
    with frozen_admission(True,root):
        runpy.run_module("tools.native_sdpa_capture",run_name="__main__",alter_sys=True)


if __name__ == "__main__":
    require(sys.flags.isolated and sys.argv[1:2] == ["frozen-capture"], "use the isolated C8 launcher")
    del sys.argv[1]
    frozen_capture()
