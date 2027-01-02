"""D3 real loaded tensor/copy/device observations. CUDA is touched only by explicit CUDA runs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import threading

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def loaded_weights(views):
    import torch
    seen,spans,bindings,dtypes={},{},[],Counter();unique=[]
    for name,t in sorted(views,key=lambda pair:pair[0]):
        if not isinstance(name,str) or t.device.type!="cpu" or not t.is_contiguous() or not t.numel():
            raise ValueError("noncontiguous/missing/non-host execution weight")
        base=t.untyped_storage().data_ptr()
        lo=t.data_ptr()-base
        n=t.numel()*t.element_size()
        key=base,lo,n
        if key not in seen:
            raw=t.detach().reshape(-1).view(torch.uint8).numpy()
            seen[key]=(name,hashlib.sha256(memoryview(raw)).hexdigest())
            unique.append([seen[key][1],str(t.dtype),list(t.shape)])
            spans.setdefault(base,[]).append((lo,lo+n))
            dtypes[str(t.dtype)]+=n
        canonical,sha=seen[key]
        bindings.append([name,canonical,sha,str(t.dtype),list(t.shape)])
    for regions in spans.values():
        end=-1
        for lo,hi in sorted(regions):
            if lo<end:raise ValueError("nonidentical overlapping weight views: unique size unknown")
            end=hi
    if not bindings:raise ValueError("empty loaded weight inventory")
    return {"unique_weight_bytes":sum(dtypes.values()),"dtype_bytes":dict(dtypes),"binding_content_sha256":digest(bindings),
            "unique_payload_multiset_sha256":digest(sorted(unique)),
            "logical_content_sha256":digest([[n,sha,dt,shape] for n,canonical,sha,dt,shape in bindings]),
            "logical_tensors":len(bindings),"unique_tensors":len(seen),"method":"actual_loaded_cpu_tensors_sha256"}

def runtime_weights(rt):
    store=getattr(rt,"store",None)
    if store is not None and hasattr(store,"view"):return loaded_weights((n,store.view(n)) for n in store.plan.weights)
    if isinstance(getattr(rt,"weights",None),dict):return loaded_weights(rt.weights.items())
    return {"unique_weight_bytes":None,"reason":"unsupported actual store; disk/plan bytes forbidden"}

def nvml_whole_bytes(uuid):
    import ctypes as C
    lib=C.CDLL("libnvidia-ml.so.1")
    def ok(rc):
        if rc!=0:raise RuntimeError("NVML error "+str(rc))
    class Mem(C.Structure):
        _fields_=[("total",C.c_ulonglong),("free",C.c_ulonglong),("used",C.c_ulonglong)]
    ok(lib.nvmlInit_v2())
    try:
        handle=C.c_void_p();ok(lib.nvmlDeviceGetHandleByUUID(uuid.encode(),C.byref(handle)))
        if hasattr(lib,"nvmlDeviceGetMigMode"):
            current=C.c_uint();pending=C.c_uint();rc=lib.nvmlDeviceGetMigMode(handle,C.byref(current),C.byref(pending))
            if rc not in (0,3) or (rc==0 and current.value):raise RuntimeError("MIG/non-whole device or unsupported identity")
        m=Mem();ok(lib.nvmlDeviceGetMemoryInfo(handle,C.byref(m)))
        if m.total<=0:raise RuntimeError("missing physical VRAM bytes")
        return int(m.total)
    finally:ok(lib.nvmlShutdown())

def card_identity(device):
    import torch
    card=None
    if device.type=="cuda":
        i=device.index if device.index is not None else torch.cuda.current_device()
        p=torch.cuda.get_device_properties(i)
        if getattr(p,"uuid",None) is None:
            # Older Torch builds: ask the already initialized CUDA runtime for the logical device's PCI ID.
            import ctypes as C
            major=torch.version.cuda.split(".")[0];cudart=C.CDLL("libcudart.so."+major);pci=C.create_string_buffer(64)
            if cudart.cudaDeviceGetPCIBusId(pci,64,i)!=0:raise RuntimeError("cannot identify CUDA PCI device")
            uid=subprocess.check_output(["nvidia-smi","-i",pci.value.decode(),"--query-gpu=uuid","--format=csv,noheader"],
                                        text=True,timeout=10).strip()
        else:uid=str(p.uuid)
        if uid.startswith("MIG-"):raise ValueError("MIG device is not an entire physical card")
        if not uid.startswith("GPU-"):uid="GPU-"+uid
        q=subprocess.check_output(["nvidia-smi","-i",uid,"--query-gpu=uuid,driver_version,memory.total",
            "--format=csv,noheader,nounits"],text=True,timeout=10).strip().split(", ")
        if len(q)!=3 or q[0].lower()!=uid.lower():raise ValueError("UUID mismatch or non-whole card")
        card={"uuid":uid,"name":p.name,"sm":[p.major,p.minor],"physical_vram_bytes":nvml_whole_bytes(uid),"nvidia_smi_mib":int(q[2]),
              "cuda_visible_bytes":int(p.total_memory),"driver":q[1],"physical_source":"NVML whole device total bytes; UUID cross-checked with nvidia-smi"}
    return card

def runtime_id(svc):
    import torch
    s=svc.scheduler;rt=s.model_runtime;c=s.executor.config
    raw=c.to_dict() if hasattr(c,"to_dict") else vars(c)
    device=torch.device(rt.device);card=None
    card=card_identity(device)
    import importlib.metadata
    import platform
    return {"python":platform.python_version(),"transformers":importlib.metadata.version("transformers"),
        "host_machine_fingerprint":hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest(),
        "torch_build_sha256":digest(torch.__config__.show()),"device_type":device.type,"card":card,"torch":str(torch.__version__),"cuda_build":torch.version.cuda,
        "config_sha256":digest(raw),"weights":runtime_weights(rt),"runtime":type(rt).__qualname__,
        "executor":type(s.executor).__qualname__,"actual_scheduler_controls":list(s._schedule.control_limits)}

def rss():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):return int(line.split()[1])*1024
    raise RuntimeError("no VmRSS")

class Peaks:
    def __init__(self,rt,card):
        self.device=rt.device;self.card=card;self.stop=threading.Event();self.samples=[];self.errors=[]
    def __enter__(self):
        self.peak=rss();self.count=1
        def sample():
            while not self.stop.wait(.025):
                self.peak=max(self.peak,rss());self.count+=1
        self.thread=threading.Thread(target=sample,daemon=True);self.thread.start()
        if self.card:
            import torch
            torch.cuda.synchronize(self.device);torch.cuda.reset_peak_memory_stats(self.device)
            self.proc=subprocess.Popen(["nvidia-smi","-i",self.card["uuid"],"--query-gpu=memory.used",
                "--format=csv,noheader,nounits","-lms","100"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
            def read():
                try:
                    for line in self.proc.stdout:self.samples.append(int(line.strip())*2**20)
                except ValueError as e:self.errors.append(str(e))
            self.reader=threading.Thread(target=read,daemon=True);self.reader.start()
        return self
    def __exit__(self,*exc):
        self.stop.set();self.thread.join()
        self.result={"host_rss_sampled_peak_bytes":max(self.peak,rss()),"host_rss_samples":self.count+1,
              "process_lifetime_peak_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
              "whole_card_sampled_peak_bytes":None,"torch_process_allocated_peak_bytes":None,"torch_process_reserved_peak_bytes":None}
        if self.card:
            import torch
            try:
                torch.cuda.synchronize(self.device)
                self.result.update(torch_process_allocated_peak_bytes=torch.cuda.max_memory_allocated(self.device),
                                  torch_process_reserved_peak_bytes=torch.cuda.max_memory_reserved(self.device))
            finally:
                self.proc.terminate();self.proc.wait(timeout=10);self.reader.join(10);self.proc.stdout.close()
            self.result.update(whole_card_sampled_peak_bytes=max(self.samples,default=None),
                whole_card_samples=len(self.samples),whole_card_period_ms=100,whole_card_sampling_errors=self.errors)

def software_snapshot(rt):
    f=getattr(rt,"transfer_stats",None)
    return f() if callable(f) else None

def h2d(start,end,vocab,n,*,steps=None):
    total=None
    if start is not None and end is not None and not(start["failed_or_quarantined"] or end["failed_or_quarantined"]):
        total=end["cumulative_completed_copy_payload_bytes"]-start["cumulative_completed_copy_payload_bytes"]
        if total<0:raise ValueError("counter reset")
    weight=None if total is None else total+sum(vocab.values())
    return {"software_transformer_payload_bytes":total,"software_vocab_payload_bytes":dict(vocab),
            "software_weight_h2d_bytes":weight,"software_weight_h2d_bytes_per_output_token":weight/n if n and weight is not None else None,
            "scope":"streamed transformer weight units + observed embedding/head copies only; excludes KV/control/separate experts",
            "software_weight_h2d_bytes_per_step":(weight/steps if type(steps) is int and steps>0 and weight is not None else None),
            "physical_pcie_bytes":None}

class LinkRates:
    """Optional diagnostic-only whole-device RX/TX samples; not transfer payloads or byte integrals."""
    def __init__(self, card, *, diagnostic, period=.05):
        self.card,self.period=card,period
        self.enabled=bool(card) and diagnostic
        self.stop=threading.Event();self.samples=[];self.count=0;self.error=None
        self.result={"source":"nvmlDeviceGetPcieThroughput","device_scope":"whole UUID, not process",
            "unit":"NVML KB/s","counter_window_ms":20,"sample_period_ms":period*1000,
            "status":"NOT_RUN","integrated_physical_pcie_bytes":None,"samples":[]}
    def __enter__(self):
        if not self.enabled:return self
        import time
        def collect():
            import ctypes as C
            lib=None;active=False
            def ok(code):
                if code:raise RuntimeError("NVML status "+str(code))
            try:
                lib=C.CDLL("libnvidia-ml.so.1");ok(lib.nvmlInit_v2());active=True
                h=C.c_void_p()
                ok(lib.nvmlDeviceGetHandleByUUID(self.card["uuid"].encode("ascii"),C.byref(h)))
                while not self.stop.is_set():
                    stamp=time.monotonic_ns();tx,rx=C.c_uint(),C.c_uint()
                    ok(lib.nvmlDeviceGetPcieThroughput(h,0,C.byref(tx)))
                    ok(lib.nvmlDeviceGetPcieThroughput(h,1,C.byref(rx)))
                    self.count+=1
                    if len(self.samples)<2048:self.samples.append([stamp,tx.value,rx.value])
                    self.stop.wait(self.period)
            except (KeyError,TypeError,ValueError,OSError,RuntimeError,AttributeError) as exc:
                self.error=str(exc)
            finally:
                if active:
                    rc=lib.nvmlShutdown()
                    if rc:self.error="NVML shutdown status "+str(rc)
        self.thread=threading.Thread(target=collect,daemon=True);self.thread.start();return self
    def __exit__(self,*exc):
        if not self.enabled:return
        self.stop.set();self.thread.join(5)
        self.result.update(uuid=self.card["uuid"],status=("UNAVAILABLE" if self.error or self.thread.is_alive()
             or not self.samples else "SAMPLED_WHOLE_DEVICE_ONLY"),samples=list(self.samples),count=self.count,
             discarded_after_limit=max(0,self.count-2048),columns=["monotonic_ns","tx_nvml_kBps","rx_nvml_kBps"],
             error=self.error or ("sampling thread did not stop" if self.thread.is_alive() else None))
