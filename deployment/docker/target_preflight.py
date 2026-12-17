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
expected=os.environ['AUTHORIZED_GPU_UUID']
assert expected.startswith('GPU-') and 'REPLACE' not in expected
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
# Verify transferred full model payload before CUDA initialization.
r=subprocess.run(['sha256sum','-c','/opt/cascade/deployment/docker/MODEL_SHA256SUMS'],cwd='/models/Llama-3.1-8B-Instruct',capture_output=True,text=True)
assert r.returncode==0,r.stdout+r.stderr
inventory=subprocess.run(['nvidia-smi','-i',expected,'--query-gpu=uuid,name,memory.free,driver_version','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
apps=subprocess.run(['nvidia-smi','-i',expected,'--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
assert not apps.stdout.strip(),'Foreign GPU process: '+apps.stdout
import torch,layer_streaming
if Path(layer_streaming.__file__).resolve() != Path('/opt/cascade/layer_streaming/__init__.py'):
    raise SystemExit('unexpected Cascade import origin')
assert torch.__version__=='2.4.1+cu121'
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
cap=torch.cuda.get_device_capability(0); assert cap in [(8,0),(8,6),(8,9),(9,0)],cap
assert torch.cuda.current_stream(0)==torch.cuda.default_stream(0)
assert not torch.cuda.is_current_stream_capturing()
free,total=torch.cuda.mem_get_info(0);assert free>=8*1024**3,free
limit=resource.getrlimit(resource.RLIMIT_MEMLOCK)[0];assert limit==resource.RLIM_INFINITY or limit>=600*1024**2,limit
available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
assert available>=24*1024**3,available
print(json.dumps(dict(status='ENVIRONMENT_ONLY_PASS',model_inference='NOT_RUN',source=layer_streaming.__file__,expected_uuid=expected,actual_uuid=actual,capability=cap,free_bytes=free,total_bytes=total,available_host_bytes=available,inventory=inventory.stdout,foreign_processes=apps.stdout),indent=2))
