"""Independent CPU paged attention oracle. Diagnostic only, never a provider."""
import numpy as np


def _ints(name,x):
    x=np.asarray(x)
    if x.ndim!=1 or x.dtype.kind not in "iu" or not len(x):
        raise ValueError(name+": expected nonempty integer vector")
    return list(map(int,x))


def paged_reference(q,k,v,*,positions,logical_positions,pages,valid_tokens,scale,precision,origin=0):
    """Q [Hq,Q,D], K/V [P,Hkv,slots,D]. Query positions are the appended suffix.
    Standard contiguous GQA and causal full attention only. No production code or SDPA.
    """
    if precision not in ("fp32","fp64"):
        raise ValueError("precision")
    q,k,v=map(np.asarray,(q,k,v))
    if any(x.dtype.kind!="f" for x in (q,k,v)) or len({x.dtype for x in (q,k,v)})!=1:
        raise ValueError("Q/K/V dtype")
    if q.ndim!=3 or k.ndim!=4 or v.shape!=k.shape or min(q.shape+k.shape)<1:
        raise ValueError("Q/K/V layout")
    hq,rows,d=q.shape
    pool,hk,width,dk=k.shape
    if d!=dk or hq%hk or hq<hk:
        raise ValueError("GQA geometry")
    if isinstance(scale,(bool,np.bool_)) or not np.isfinite(scale) or scale<=0:
        raise ValueError("attention scale")
    if type(origin) is not int or origin<0:
        raise ValueError("logical origin")
    idx=_ints("pages",pages)
    counts=_ints("valid_tokens",valid_tokens)
    logical=_ints("logical positions",logical_positions)
    pos=_ints("positions",positions)
    if len(idx)!=len(counts) or len(set(idx))!=len(idx) or not all(0<=p<pool for p in idx):
        raise ValueError("page index or length")
    if counts[:-1]!=[width]*(len(counts)-1) or not 0<counts[-1]<=width:
        raise ValueError("page occupancy")
    if logical!=list(range(origin,origin+sum(counts))):
        raise ValueError("logical positions do not match occupancy")
    if rows>len(logical) or len(pos)!=rows or pos!=logical[-rows:]:
        raise ValueError("positions are not the appended suffix")
    dt=np.float64 if precision=="fp64" else np.float32
    K=np.concatenate([k[p,:,:n,:] for p,n in zip(idx,counts)],axis=1).astype(dt)
    V=np.concatenate([v[p,:,:n,:] for p,n in zip(idx,counts)],axis=1).astype(dt)
    Q=q.astype(dt)
    if not all(np.isfinite(x).all() for x in (Q,K,V)):
        raise ValueError("nonfinite Q or visible K/V")
    out=np.empty((hq,rows,d),dtype=dt)
    for h in range(hq):
        kh=h//(hq//hk)
        for r,abspos in enumerate(pos):
            n=abspos-origin+1
            scores=np.sum(K[kh,:n]*Q[h,r],axis=-1,dtype=dt)*dt(scale)
            e=np.exp(scores-np.max(scores))
            prob=e/np.sum(e,dtype=dt)
            out[h,r]=np.sum(prob[:,None]*V[kh,:n],axis=0,dtype=dt)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite output")
    return out


def compact_reference(q,k,v,positions,scale,precision):
    """Captured logical K/V: makes NO inference about original physical pages."""
    if k.ndim!=3:
        raise ValueError("compact K layout")
    n=k.shape[1]
    return paged_reference(q,k[None],v[None],positions=positions,logical_positions=np.arange(n),
                           pages=[0],valid_tokens=[n],scale=scale,precision=precision)


def close_stats(a,b):
    """Asymmetric frozen .05/.05, b is reference."""
    a,b=map(np.asarray,(a,b))
    if a.shape!=b.shape or not a.size or not all(np.isfinite(x).all() for x in (a,b)):
        raise ValueError("empty/nonfinite/shape mismatch")
    delta=np.abs(a.astype(np.float64)-b.astype(np.float64))
    neq=delta!=0
    bad=delta>.05+.05*np.abs(b.astype(np.float64))
    return dict(elements=a.size,unequal=int(neq.sum()),max_abs=float(delta.max()),
                outside_frozen_element_gate=int(bad.sum()),
                first_unequal=np.argwhere(neq)[0].tolist() if neq.any() else None,
                first_outside=np.argwhere(bad)[0].tolist() if bad.any() else None)


def logits_gate(a,b,*,vocab):
    """CPU full-vocab only: verify both native and deterministic tie order and greedy."""
    if any(x.device.type!="cpu" for x in (a,b)):
        raise ValueError("CPU logits required")
    import torch
    dtypes=(torch.bfloat16,torch.float16,torch.float32)
    ad,bd=str(a.dtype),str(b.dtype)
    if a.shape!=b.shape or a.dtype not in dtypes or b.dtype not in dtypes or a.ndim<2 or a.shape[-1]!=vocab or vocab<10:
        raise ValueError("incomplete vocabulary, shape or dtype mismatch")
    a,b=[x.reshape(-1,vocab).float().contiguous() for x in (a,b)]
    stats=close_stats(a.numpy(),b.numpy())
    native=(a.topk(10).indices!=b.topk(10).indices).any(-1)
    stable=(a.argsort(dim=-1,descending=True,stable=True)[:,:10]!=
            b.argsort(dim=-1,descending=True,stable=True)[:,:10]).any(-1)
    greedy=a.argmax(-1)!=b.argmax(-1)
    stats.update(candidate_storage_dtype=ad,reference_storage_dtype=bd,rows=len(a),native_top10_failed_rows=int(native.sum()),
                 stable_top10_failed_rows=int(stable.sum()),greedy_failed_rows=int(greedy.sum()),
                 passed=not(stats["outside_frozen_element_gate"] or native.any().item()
                            or stable.any().item() or greedy.any().item()))
    return stats
