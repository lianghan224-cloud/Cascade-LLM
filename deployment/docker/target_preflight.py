import os,json,ctypes,uuid,subprocess,resource,sys
from pathlib import Path

if not __debug__:
    raise SystemExit("optimized Python disables required GPU preflight checks")
subprocess.run([
    "/usr/bin/python3", "-I", "/usr/local/libexec/cascade-source-integrity.py",
    "verify", "--root", "/opt/cascade", "--strict", "runtime",
    "--stamp", "/usr/local/share/cascade/source-attestation.json",
], check=True)
sys.path.insert(0, "/opt/cascade")
from preflight_manifest import verify_deployment_input, expected_uuid, preflight_reserves, preflight_entry, locked_torch_version
expected=expected_uuid(os.environ["AUTHORIZED_GPU_UUID"])
assert os.environ.get("CUDA_VISIBLE_DEVICES")=="0"
args=sys.argv[1:]
if args[:1]==["--entry"]:
    deployment=preflight_entry(args[1:], model_root=os.environ.get("CASCADE_MODEL_ROOT","/models"), source_root=Path("/opt/cascade"), legacy_policy=os.environ.get("CASCADE_LEGACY_PREFLIGHT_MANIFEST"))
else:
    deployment=verify_deployment_input(args, model_root=os.environ.get("CASCADE_MODEL_ROOT","/models"), source_root=Path("/opt/cascade"))
torch_pin=locked_torch_version(Path("/opt/cascade/requirements.lock"))
import torch,layer_streaming
if Path(layer_streaming.__file__).resolve() != Path('/opt/cascade/layer_streaming/__init__.py'):
    raise SystemExit('unexpected Cascade import origin')
assert torch.__version__==torch_pin,(torch.__version__,torch_pin)
inventory=subprocess.run(['nvidia-smi','-i',expected,'--query-gpu=uuid,name,memory.free,driver_version','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
apps=subprocess.run(['nvidia-smi','-i',expected,'--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
assert not apps.stdout.strip(),'Foreign GPU process: '+apps.stdout
assert torch.cuda.device_count()==1
assert torch.cuda.memory.get_allocator_backend()=='native'
torch.cuda.init()
# Driver logical device 0 is checked directly; torch 2.4 properties has no portable uuid field.
cuda=ctypes.CDLL('libcuda.so.1'); dev=ctypes.c_int()
cuda.cuDeviceGet.argtypes=[ctypes.POINTER(ctypes.c_int),ctypes.c_int];cuda.cuDeviceGet.restype=ctypes.c_int
assert cuda.cuDeviceGet(ctypes.byref(dev),0)==0
raw=(ctypes.c_ubyte*16)(); f=getattr(cuda,'cuDeviceGetUuid_v2',cuda.cuDeviceGetUuid)
f.argtypes=[ctypes.c_void_p,ctypes.c_int];f.restype=ctypes.c_int
assert f(ctypes.byref(raw),dev)==0
actual='GPU-'+str(uuid.UUID(bytes=bytes(raw)))
assert actual.lower()==expected.lower(),(actual,expected)
cap=torch.cuda.get_device_capability(0)
from layer_streaming.attention_target import AttentionTarget
target=deployment.get("target") or ("sm%d%d" % cap)
assert AttentionTarget(target).matches(cap), (target,cap)
assert torch.cuda.current_stream(0)==torch.cuda.default_stream(0)
assert not torch.cuda.is_current_stream_capturing()
gpu_min,pin_min,host_min=preflight_reserves(deployment)
free,total=torch.cuda.mem_get_info(0)
if gpu_min is not None: assert free>=gpu_min,(free,gpu_min)
limit=resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
if pin_min is not None: assert limit==resource.RLIM_INFINITY or limit>=pin_min,(limit,pin_min)
available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
if host_min is not None: assert available>=host_min,(available,host_min)
print(json.dumps(dict(status='ENVIRONMENT_ONLY_PASS',torch_pin=torch_pin,observed_torch=str(torch.__version__),reservation_check=('NOT_EVALUATED' if gpu_min is None else 'checked_declared_minima_only'),model_inference='NOT_RUN',source=layer_streaming.__file__,deployment=deployment,expected_uuid=expected,actual_uuid=actual,capability=cap,free_bytes=free,total_bytes=total,available_host_bytes=available,inventory=inventory.stdout,foreign_processes=apps.stdout),indent=2))
