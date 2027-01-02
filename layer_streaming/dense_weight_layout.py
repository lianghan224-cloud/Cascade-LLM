"""Lower separately stored Q/K/V and gated MLP weights without parsing checkpoint names."""
from dataclasses import replace
from types import MappingProxyType
from .model_inspection import WeightBinding
from .model_contracts import StandardAttentionLayer,validate_layer
from .plan import Granularity

# Numerical order of this existing executor's operators, not a checkpoint naming rule.
PROJECTIONS=(("self_attn.q_proj.weight","attention_q","q_proj"),
             ("self_attn.k_proj.weight","attention_k","k_proj"),
             ("self_attn.v_proj.weight","attention_v","v_proj"),
             ("self_attn.o_proj.weight","attention_o","o_proj"),
             ("mlp.gate_proj.weight","mlp_gate","gate_proj"),
             ("mlp.up_proj.weight","mlp_up","up_proj"),
             ("mlp.down_proj.weight","mlp_down","down_proj"))
OPS=tuple(o for _,_,o in PROJECTIONS)
GROUPS={Granularity.MATRIX:tuple((o,(o,)) for o in OPS),
        Granularity.MATRIX_GROUP:(("qkv",OPS[:3]),("o_proj",OPS[3:4]),("gate_up",OPS[4:6]),("down_proj",OPS[6:])),
        Granularity.LAYER:(("layer",OPS),)}

def canonical(layer,target):
    """Stable executor ABI identifiers, not necessarily physical tensor names."""
    if layer is not None: return f"model.layers.{layer}.{target}"
    return target if target=="lm_head.weight" else "model."+target

def projection_slots(g):
    h,i,q,kv,d=g.hidden_size,g.intermediate_size,g.num_attention_heads,g.num_key_value_heads,g.head_dim
    shapes=((q*d,h),(kv*d,h),(kv*d,h),(h,q*d),(i,h),(i,h),(h,i))
    return tuple((*decl,shape) for decl,shape in zip(PROJECTIONS,shapes))

def slots(g,semantics):
    if type(semantics) is not tuple or len(semantics)!=g.num_hidden_layers:
        raise ValueError("unsupported dense transformer block/activation")
    h,i,q,kv,d=g.hidden_size,g.intermediate_size,g.num_attention_heads,g.num_key_value_heads,g.head_dim
    # The transfer ordering is activation-independent, but undeclared computation cannot
    # borrow a standard executor. Preserve other activations implemented by that executor.
    if g.hidden_act not in ("silu","gelu","relu"):
        from transformers.activations import ACT2FN
        if g.hidden_act not in ACT2FN: raise ValueError("unknown dense gated activation")
    entries={(None,"embed_tokens.weight"):("embedding",(g.vocab_size,h),None),
             (None,"lm_head.weight"):("lm_head",(g.vocab_size,h),None),
             (None,"norm.weight"):("norm",(h,),None)}
    for layer,s in enumerate(semantics):
        validate_layer(s,layer)
        if ((s.attention,s.ffn,s.rope,s.residual,s.state_kinds) !=
            ("mha" if q==kv else "gqa","dense","rotary","residual_add",("paged_kv",))
            or s.qk_norm not in ("none","per_head")
            or any(x is not None for x in (s.heads.index_heads,s.heads.index_kv_heads,s.heads.index_dim))
            or s.heads.value_heads not in (None,kv) or s.heads.value_dim not in (None,d)
            or (s.heads.query_heads,s.heads.key_value_heads,s.heads.head_dim)!=(q,kv,d)):
            raise ValueError("unsupported dense layer semantics/geometry")
        for target,role,op,shape in projection_slots(g):
            entries[layer,target]=(role,shape,op)
        for target in ("input_layernorm.weight","post_attention_layernorm.weight"):
            entries[layer,target]=("norm",(h,),None)
        if s.qk_norm=="per_head":
            for target in ("self_attn.q_norm.weight","self_attn.k_norm.weight"):
                entries[layer,target]=("norm",(d,),None)
    return entries

def _legacy_layers(g):
    from .model_registry import registered_family
    f=registered_family(g.model_type)
    if f is None or not isinstance(f.layer_semantics,StandardAttentionLayer):
        raise ValueError("explicit adapter layer semantics and weight bindings required")
    return tuple(f.layer_semantics(g.as_dict(),i,None) for i in range(g.num_hidden_layers))

def conventional_bindings(g,weights,layers):
    """Declared HF-v1 spelling dictionary, never infer roles from arbitrary paths."""
    shape_table=slots(g,layers)
    declared={canonical(i,t):(i,t) for i,t in shape_table}
    for i,t in shape_table:
        if shape_table[i,t][2] is not None:
            for suffix in ("_scale","_zero_point"):
                declared[canonical(i,t)+suffix]=(i,t+suffix)
    for w in weights:
        if w.name not in declared:raise ValueError("unbound physical tensor: "+w.name)
        i,t=declared[w.name]
        yield WeightBinding(w.name,t,i,None,w.logical_shape,w.storage_dtype,w.role,
                            axis_order=tuple(range(len(w.logical_shape))),alias_of=w.alias_of,
                            quantization=w.quantization)

def lower_dense_layout(g,weights,bindings=None,layers=None):
    if (bindings is None)!=(layers is None):
        raise ValueError("explicit dense bindings and layer semantics must be supplied together")
    if layers is None:
        layers=_legacy_layers(g)
        bindings=conventional_bindings(g,weights,layers)
    keys=slots(g,layers)
    physical={w.name:w for w in weights}
    if len(physical)!=len(weights): raise ValueError("duplicate physical weight")
    src_to_key={};targets={}
    for b in bindings:
        if (type(b) is not WeightBinding or type(b.source) is not str or b.source not in physical
                or type(b.target) is not str or b.layer is not None and (type(b.layer) is not int or not 0<=b.layer<g.num_hidden_layers)
                or b.expert is not None or b.source_slice!=()):
            raise ValueError("unbound, sliced, routed or out-of-range dense weight binding")
        w=physical[b.source]
        if (not isinstance(b.shape,tuple) or any(type(x) is not int for x in b.shape)
                or type(b.axis_order) is not tuple or any(type(x) is not int for x in b.axis_order)
                or b.shape!=w.logical_shape or b.role!=w.role or b.dtype!=w.storage_dtype
                or b.axis_order!=tuple(range(len(w.logical_shape))) or b.quantization!=w.quantization or b.alias_of!=w.alias_of):
            raise ValueError("weight declaration differs from physical spec: "+b.source)
        semantic=(b.layer,b.target)
        if b.source in src_to_key or semantic in targets:
            raise ValueError("duplicate physical source or logical target: "+b.source)
        src_to_key[b.source]=canonical(*semantic);targets[semantic]=w
    if set(src_to_key)!=set(physical): raise ValueError("incomplete weight bindings")
    needed=set(keys);matrix={}
    for (i,t),(role,shape,op) in keys.items():
        w=targets.get((i,t))
        if w is None or w.role!=role or w.logical_shape!=shape: raise ValueError(f"missing or incompatible {i}:{t}")
        if op is not None: matrix.setdefault(i,{})[op]=canonical(i,t)
        if w.quantization is not None:
            if op is None:raise ValueError("quantized non-projection unsupported")
            for suffix,role,dtype in (("_scale","scale",w.quantization.scale_dtype),("_zero_point","zero_point",w.quantization.zero_point_dtype)):
                if role=="zero_point" and not w.quantization.zero_point:continue
                aux=targets.get((i,t+suffix))
                if (aux is None or aux.role!=role or aux.storage_dtype!=dtype or aux.quantization is not None
                        or aux.logical_shape!=w.quantization.scale_shape(w.logical_shape)):
                    raise ValueError("missing or invalid quantization companion: "+t+suffix)
                needed.add((i,t+suffix))
    if set(targets)!=needed: raise ValueError("unknown or unused logical weight target")
    embed=targets[None,"embed_tokens.weight"];head=targets[None,"lm_head.weight"]
    if head.alias_of!=(embed.name if g.tie_word_embeddings else None):
        raise ValueError("embedding/head tie disagrees with geometry")
    if head.alias_of and (head.storage_dtype,head.compute_dtype)!=(embed.storage_dtype,embed.compute_dtype):
        raise ValueError("tied weight dtype mismatch")
    if any(w.alias_of is not None and w is not head for w in weights): raise ValueError("unsupported dense weight alias")
    logical=tuple(replace(w,name=src_to_key[w.name],alias_of=(src_to_key[w.alias_of] if w.alias_of else None)) for w in weights)
    sources={src_to_key[w.name]:w.name for w in weights if src_to_key[w.name]!=w.name}
    return logical,matrix,MappingProxyType(sources)
