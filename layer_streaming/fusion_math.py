"""Native SM89 BF16 row kernels. The CPU path is a separate mathematical reference."""
import ctypes
import hashlib
import math

import torch

from . import dense_fusion as control
from .rms_layout import REDUCE as _MEAN, Order
from .providers.generic_cuda.nvrtc import CUDAKernelModule, compile_only, compile_options

SYMBOLS = ("cascade_residual_rms_bf16", "cascade_silu_mul_bf16", "cascade_gather_rms_bf16")
SOURCE = r"""
typedef unsigned short B;
typedef long long I;
__device__ __forceinline__ float f(B x) { return __uint_as_float(((unsigned)x)<<16); }
__device__ __forceinline__ B b(float x) {
    unsigned u = __float_as_uint(x);
    return ((u&0x7fffffffu) > 0x7f800000u) ? (B)0x7fc0 :
           (B)((u + 0x7fffu + ((u>>16)&1u))>>16);
}
__device__ __forceinline__ float inverse_rms(float sum, int cols, float eps, float* sm) {
    int t=threadIdx.x;
    sm[t]=sum;
    __syncthreads();
    for(int s=blockDim.x/2;s>0;s>>=1) {
        if(t<s) sm[t]=__fadd_rn(sm[t],sm[t+s]);
        __syncthreads();
    }
    return rsqrtf(__fadd_rn(__fdiv_rn(sm[0],(float)cols),eps));
}
__device__ __forceinline__ B norm(B x,B w,float r) {
    // Transformers multiplies the learned scale after restoring the input dtype.
    return b(__fmul_rn(f(w),f(b(__fmul_rn(f(x),r)))));
}
extern "C" __global__ void cascade_residual_rms_bf16(
    const B* x,const B* dx,const B* w,B* hidden,B* y,int cols,float eps) {
    __shared__ float sm[256];
    I start=(I)blockIdx.x*cols;
    float sum=0.f;
    for(int i=threadIdx.x;i<cols;i+=blockDim.x) {
        I k=start+i;
        B r=b(__fadd_rn(f(x[k]),f(dx[k])));
        hidden[k]=r;
        sum=__fadd_rn(sum,__fmul_rn(f(r),f(r)));
    }
    float inv=inverse_rms(sum,cols,eps,sm);
    for(int i=threadIdx.x;i<cols;i+=blockDim.x)
        y[start+i]=norm(hidden[start+i],w[i],inv);
}
extern "C" __global__ void cascade_gather_rms_bf16(
    const B* x,const B* w,const I* positions,B* y,int rows,int cols,float eps) {
    __shared__ float sm[256];
    I row=positions ? positions[blockIdx.x] : blockIdx.x;
    if (row < 0 || row >= rows) { asm volatile("trap;"); return; }
    I src=row*cols, dst=(I)blockIdx.x*cols;
    float sum=0.f;
    for(int i=threadIdx.x;i<cols;i+=blockDim.x) {
        float v=f(x[src+i]);
        sum=__fadd_rn(sum,__fmul_rn(v,v));
    }
    float inv=inverse_rms(sum,cols,eps,sm);
    for(int i=threadIdx.x;i<cols;i+=blockDim.x)
        y[dst+i]=norm(x[src+i],w[i],inv);
}
extern "C" __global__ void cascade_silu_mul_bf16(
    const B* gate,const B* up,B* y,I count,int cols,I gate_stride,I up_stride) {
    I k=(I)blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=count) return;
    I row=k/cols,col=k%cols;
    float g=f(gate[row*gate_stride+col]);
    B a=b(g/(1.f+expf(-g)));
    y[k]=b(__fmul_rn(f(a),f(up[row*up_stride+col])));
}
"""


# Preserve the literal source and identity read by old manifests. The
# additional program is only needed on a live, explicitly bound rank.
_ORDERED_SYMBOLS = ("logical_residual_rms_bf16",)
_ORDERED_SOURCE = SOURCE.partition('extern "C" __global__')[0] + _MEAN + r"""
extern "C" __global__ void logical_residual_rms_bf16(
    const B* x,const B* dx,const B* w,B* hidden,B* y,int cols,float eps,
    int packs, int sx, int active) {
    __shared__ float sm[256];
    const I start=I(blockIdx.x)*cols;
    for(I i=threadIdx.x;i<cols;i+=blockDim.x) {
        I p=start+i;
        hidden[p]=b(__fadd_rn(f(x[p]),f(dx[p])));
    }
    __syncthreads();
    float mean=replay_mean(hidden+start,cols,blockIdx.x,packs,sx,active,sm);
    float inv=rsqrtf(__fadd_rn(mean,eps));
    for(I i=threadIdx.x;i<cols;i+=blockDim.x)
        y[start+i]=norm(hidden[start+i],w[i],inv);
}
"""


def _program(ordered):
    if type(ordered) is not bool:
        raise ValueError("invalid residual program")
    return (_ORDERED_SOURCE, _ORDERED_SYMBOLS) if ordered else (SOURCE, SYMBOLS)


def identity(*, ordered=False):
    source, symbols = _program(ordered)
    return dict(architecture="sm89", symbols=list(symbols),
                source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                options_sha256=hashlib.sha256(b"\0".join(compile_options("sm89"))).hexdigest())


_ORDERED_SEAL = identity(ordered=True)


def compile_ptx(source, architecture="sm89", *, options=()):
    if architecture != "sm89":
        raise ValueError("unreviewed R6 architecture")
    return compile_only(source, architecture, options=options)


def _matrix(name, x, *others, contiguous=True):
    if (not control.enabled(name) or x.ndim != 3 or x.size(0)!=1 or not 0<x.size(1)<2**31
            or not 0<x.size(2)<2**30 or x.device.type not in ("cpu","cuda")
            or any(z.dtype!=torch.bfloat16 or z.device!=x.device or z.shape!=x.shape
                   or z.layout!=torch.strided or z.stride(2)!=1 or z.stride(1)<z.size(2)
                   or z.is_neg() or z.requires_grad or (contiguous and not z.is_contiguous()) for z in (x,*others))):
        raise ValueError("fusion requires packed BF16 inference operands")
    return x.size(1),x.size(2)


def _norm_args(x, weight, epsilon):
    if (weight.shape!=(x.shape[-1],) or not weight.is_contiguous() or weight.dtype!=x.dtype
            or weight.is_neg() or weight.device!=x.device or weight.requires_grad or type(epsilon) not in (int,float)
            or not 0 < epsilon < math.inf or not 0 < ctypes.c_float(epsilon).value < math.inf):
        raise ValueError("invalid RMSNorm scale or epsilon")


def _launch(index, blocks, tensors, scalars, *, ordered=False):
    device = tensors[0].device
    if (device.index != 0 or torch.cuda.get_device_capability(device)!=(8,9)
            or torch.cuda.current_device()!=device.index or not 0<blocks<2**31):
        raise ValueError("R6 requires a bound SM89 stream and bounded grid")
    scope = control.current()
    source, symbols = _program(ordered)
    if ordered and (index != 0 or identity(ordered=True) != _ORDERED_SEAL):
        raise ValueError("changed residual RMS program")
    module = scope.modules.get(device.index, ("r6", identity(ordered=ordered)["source_sha256"]),
            lambda owner: CUDAKernelModule(source, "sm89", symbols, owner))
    scope.devices.add(device.index)
    stream = torch.cuda.current_stream(device)
    for t in tensors:
        if t is not None:
            t.record_stream(stream)
    ptr = tuple((ctypes.c_void_p,0 if t is None else t.data_ptr()) for t in tensors)
    module.launch(symbols[index], (blocks,1,1), (256,1,1), stream.cuda_stream, ptr+scalars)
    return dict(stream=int(stream.cuda_stream), blocks=blocks, threads=256, status=0)


def _observe(name, operation, index, inputs, outputs, layer, *, ordered=False, **extra):
    cuda = inputs[0].is_cuda
    control.record(name,operation,inputs,outputs,layer=layer,precision="fp32_bf16_round",
        kernel=_program(ordered)[1][index] if cuda else "cpu_reference",
        workspace_bytes=sum(x.numel()*x.element_size() for x in outputs),
        shared_bytes=1024 if cuda and index!=1 else 0, **extra)


def _cpu_norm(x,w,eps):
    a=x.float()
    return (a*torch.rsqrt(a.square().mean(-1,keepdim=True)+eps)).to(x.dtype)*w


def residual_rms(residual, delta, weight, epsilon, *, layer, site, order=None):
    rows,cols = _matrix("residual_rms",residual,delta)
    _norm_args(residual,weight,epsilon)
    if site not in ("post_attention","next_input") or type(layer) is not int or layer<0:
        raise ValueError("unbound residual consumer")
    detail = {}
    if order is not None and (type(order) is not Order or not residual.is_cuda
                              or (order.rows, order.cols) != (rows, cols)):
        raise ValueError("unbound RMS kernel geometry")
    ordered = order is not None and order.eligible
    with control.region("residual_rms",layer):
        if residual.is_cuda:
            hidden,y = torch.empty_like(residual),torch.empty_like(residual)
            args = ((ctypes.c_int,cols),(ctypes.c_float,epsilon))
            if ordered:
                args += tuple((ctypes.c_int, n) for n in order.arguments(rows, cols))
            call = _launch(0, rows, (residual,delta,weight,hidden,y), args, ordered=ordered)
            if order is not None:
                detail.update(rms_plan=order.fields(), identity=identity(ordered=ordered), launch=call)
        else:
            hidden=residual+delta
            y=_cpu_norm(hidden,weight,epsilon)
    _observe("residual_rms","residual_rms",0,(residual,delta,weight),(hidden,y),layer,
             site=site,epsilon=epsilon,ordered=ordered,**detail)
    return hidden,y


def silu_mul(gate, up, *, layer):
    rows,cols = _matrix("silu_mul",gate,up,contiguous=False)
    if type(layer) is not int or layer<0:
        raise ValueError("missing activation owner")
    with control.region("silu_mul",layer):
        if gate.is_cuda:
            y=gate.new_empty(gate.shape)
            _launch(1,(rows*cols+255)//256,(gate,up,y),((ctypes.c_longlong,rows*cols),
                    (ctypes.c_int,cols),(ctypes.c_longlong,gate.stride(1)),(ctypes.c_longlong,up.stride(1))))
        else:
            y=torch.nn.functional.silu(gate.float()).to(gate.dtype)*up
    _observe("silu_mul","silu_mul",1,(gate,up),(y,),layer)
    return y


def selected_rms(hidden, positions, weight, epsilon, *, layer=None):
    rows,cols = _matrix("final_head",hidden)
    _norm_args(hidden,weight,epsilon)
    if layer is not None or (positions is not None and
            (positions.ndim!=1 or positions.dtype!=torch.int64 or positions.device!=hidden.device
             or positions.is_neg() or not positions.is_contiguous() or not 0<positions.numel()<=rows)):
        raise ValueError("invalid selected rows")
    inputs=(hidden,weight) if positions is None else (hidden,weight,positions)
    with control.region("final_head",None):
        if hidden.is_cuda:
            count=rows if positions is None else positions.numel()
            y=hidden.new_empty(1,count,cols)
            _launch(2,count,(hidden,weight,positions,y),
                    ((ctypes.c_int,rows),(ctypes.c_int,cols),(ctypes.c_float,epsilon)))
        else:
            x=hidden if positions is None else hidden.index_select(1,positions)
            y=_cpu_norm(x,weight,epsilon)
    _observe("final_head","gather_rms",2,inputs,(y,),None,epsilon=epsilon)
    return y
