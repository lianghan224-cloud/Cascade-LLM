"""Isolated payload differential, using fresh pools only. Never changes a service registry."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path

import torch

from layer_streaming.attention.paged.abi import PagedKVAppendInput
from layer_streaming.kv.kernel_backend import TorchPagedKVKernelBackend
from layer_streaming.kv.slot_mapping import SlotMapping, bound_append, validate_slot_range


def trial(writer, size, heads, device, stream=None):
    """Replay a known dense history in scrambled page order, preserve prefix and padding."""
    dim = 128
    count = size + 1
    physical = [3, 0]
    slots = [(physical[j//size],j%size) for j in range(1,count+1)]
    pages, offsets = zip(*slots)
    validate_slot_range(pages, offsets, 5, size)
    gen = torch.Generator().manual_seed(917 + heads + size)
    inputs = [torch.randn(count,heads,dim*2,generator=gen).bfloat16()[:,:,::2] for _ in range(2)]
    initial = [torch.full((5,heads,size,dim),v,dtype=torch.bfloat16) for v in (-13,17)]
    expected = [p.clone() for p in initial]
    for data, pool in zip(inputs, expected):
        for i in range(count):
            logical, offset = divmod(i+1,size)
            pool[physical[logical],:,offset,:].copy_(data[i])
    ctx = torch.cuda.stream(stream) if stream is not None else nullcontext()
    with ctx:
        pools = [p.clone().to(device) for p in initial]
        mapping = SlotMapping(*(torch.tensor(x,device=device,dtype=torch.int32) for x in (pages,offsets)))
        req = PagedKVAppendInput(*(x.to(device) for x in inputs), *pools, mapping, size, heads, dim)
        with bound_append(req, writer):
            writer.append_kv(req)
        # Enqueue the read on the submitting stream; the CPU copy waits only afterwards.
        values = [pool[physical].permute(0,2,1,3).reshape(-1,heads,dim)[1:count+1] for pool in pools]
        packed = torch.stack(values).contiguous().cpu()
        actual = torch.stack(pools).cpu()
    if not torch.equal(actual.view(torch.int16), torch.stack(expected).view(torch.int16)):
        raise ValueError("unexpected write or padding corruption")
    if not torch.equal(packed.view(torch.int16), torch.stack(inputs).view(torch.int16)):
        raise ValueError("independent logical readback mismatch")
    return dict(writer=writer.name,heads=heads,page_size=size,rows=count,
                sha256=hashlib.sha256(actual.view(torch.uint8).numpy().tobytes()).hexdigest())


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--compare-cuda-writers",action="store_true")
    a=parser.parse_args(argv)
    if a.compare_cuda_writers:
        from tools.practical_device import active, visible_identity
        from tools.qualification_common import verify_bound_device
        try:
            binding = active(os.environ)
        except ValueError as exc:
            parser.error("GPU_NOT_RUN: "+str(exc))
        # Preserve the historical three-writer SM89 comparison. Never widen the
        # frozen Generic provider to an unqualified target.
        if torch.__version__!="2.4.1+cu121" or binding["sm"]!="sm89":
            parser.error("this differential is pinned to SM89 and torch 2.4.1+cu121")
        visible_identity(binding)
        verify_bound_device(binding, torch)
        from layer_streaming.kv.cuda_writer import NativeCUDAKVWriter
        from layer_streaming.providers.generic_cuda.paged_attention import GenericCUDAPagedKVKernelBackend
        writers=[NativeCUDAKVWriter(0,binding["sm"]),GenericCUDAPagedKVKernelBackend(),TorchPagedKVKernelBackend()]
        device=torch.device("cuda:0")
        stream=torch.cuda.Stream(device=device)
    else:
        if torch.version.cuda is not None or torch.version.hip is not None:
            parser.error("use CPU-only torch for the host control")
        writers=[TorchPagedKVKernelBackend()]
        device=torch.device("cpu")
        stream=None
    with a.output.open("x") as f:
        for size in (16,32):
            for heads in (1,2,4,8):
                hashes=set()
                for writer in writers:
                    result=trial(writer,size,heads,device,stream)
                    hashes.add(result["sha256"])
                    print(json.dumps(dict(scope="PAYLOAD_ONLY",device=str(device),**result)),file=f,flush=True)
                if len(hashes)!=1:
                    raise ValueError("writer payloads differ")
    if stream is not None:
        stream.synchronize()
        for writer in writers[:2]:
            writer.close_current_modules(device)
        if active(os.environ) != binding:
            raise ValueError("writer probe device authorization changed")


if __name__=="__main__":
    main()
