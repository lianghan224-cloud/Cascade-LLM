"""Header-only sidecar for compatibility decisions; never a GPU qualification."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Optional
from .model_registry import resolve_model, value
from .qualification_status import QualificationStatus

_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.(.*)$")
_EXPERT = re.compile(r"(?:^|\.)experts\.(\d+)\.")
@dataclass(frozen=True)
class WeightBinding:
    source: str
    target: str
    layer: Optional[int]
    expert: Optional[int]
    shape: tuple
    dtype: str
    role: str
    source_slice: tuple = ()
    axis_order: tuple = ()
    alias_of: Optional[str] = None
    quantization: object = None

def _bind(key, shape, dtype, role, alias=None, quantization=None):
    layer = _LAYER.search(key)
    expert = _EXPERT.search(key)
    i = int(layer[1]) if layer else None
    target = layer[2] if layer else key.removeprefix("model.language_model.").removeprefix("model.")
    if target in ("mlp.experts.gate_up_proj", "mlp.experts.down_proj"):
        if len(shape) != 3 or min(shape) < 1:
            raise ValueError("invalid fused expert tensor: "+key)
        experts, rows, cols = shape
        pairs = (("down",0,rows),)
        if target.endswith("gate_up_proj"):
            if rows % 2: raise ValueError("odd fused gate/up width: "+key)
            pairs = (("gate",0,rows//2),("up",rows//2,rows))
        for e in range(experts):
            for role_name, start, end in pairs:
                yield WeightBinding(key,"expert."+role_name,i,e,(end-start,cols),dtype,"linear",
                                    ((e,e+1),(start,end),(0,cols)),(1,2))
        return
    yield WeightBinding(key,target,i,int(expert[1]) if expert else None,tuple(shape),dtype,role,
                        axis_order=tuple(range(len(shape))),alias_of=alias,quantization=quantization)

def _inspection(spec):
    from .model_inspection_hooks import InspectionHook
    hook = spec.family.inspection
    if hook is None:
        return InspectionHook()
    if not isinstance(hook, InspectionHook):
        raise TypeError("invalid registered metadata inspection declaration")
    return hook

def weight_bindings(spec, policy=None):
    hook = _inspection(spec)
    if hook.weight_bindings is not None:
        yield from hook.weight_bindings(spec, policy)
        return
    adapter = spec.adapter()
    physical=tuple(adapter.enumerate_weights(spec.config,policy=policy))
    declare=getattr(adapter,"dense_weight_bindings",None)
    if callable(declare):
        # An adapter owns its actual physical names; inspection and execution use the same declaration.
        yield from declare(spec.config,policy,adapter.build_geometry(spec.config),physical,spec.layers)
        return
    for w in physical:
        yield from _bind(w.key,w.logical_shape,w.storage_dtype,w.role,w.alias_of,w.quantization)


def _linear(binding):
    k = binding.source
    return len(binding.shape)==2 and (binding.role in {"linear","lm_head","attention_q","attention_k","attention_v","attention_o","mlp_gate","mlp_up","mlp_down"} or
        (not k.endswith((".scale",".scales")) and
         (k=="lm_head.weight" or any(t in k for t in ("_proj.weight",".gate.weight",".w1.weight",".w2.weight",".w3.weight")))))

def matrix_specs(spec,policy=None):
    # Keep distinct projection roles, layouts and shapes; identical expert/layer
    # instances need only one capability query. Non-square Q/O must stay distinct.
    result = {}
    for b in weight_bindings(spec,policy):
        if _linear(b):
            role = re.sub(r"\.experts\.\d+\.",".experts.*.",b.target)
            quant = b.quantization.as_dict() if b.quantization else None
            key = (role,b.shape,b.dtype,json.dumps(quant,sort_keys=True))
            if key not in result:
                result[key] = {"matrix":role,"n":b.shape[0],"k":b.shape[1],"dtype":b.dtype,"example_key":b.source,"quantization":quant,"count":0}
            result[key]["count"] += 1
    return list(result.values())

def _tokenizer_form(root, relative_dir, names):
    """Inspect only allow-listed local files. Never import tokenizer code or render a template."""
    from .checkpoint import _unique_json_object
    root = root.resolve(strict=True)
    directory = root / relative_dir
    errors, files = [], []
    config, safe_config = {}, None
    for name in names:
        entry = directory / name
        try:
            # Validate the directory and filename before opening/stat'ing the target.
            resolved = entry.resolve(strict=False)
            resolved.relative_to(root)
            if not resolved.is_file():
                continue
            files.append((Path(relative_dir) / name).as_posix())
            if name == "tokenizer_config.json":
                safe_config = resolved
        except (OSError, ValueError, RuntimeError):
            errors.append("invalid or unconfined tokenizer file: " + (Path(relative_dir)/name).as_posix())
    if safe_config is not None:
        try:
            with safe_config.open("rb") as stream:
                data = stream.read((4 << 20) + 1)
            if len(data) > 4 << 20:
                raise ValueError("tokenizer config exceeds metadata budget")
            config = json.loads(data,object_pairs_hook=_unique_json_object)
            if not isinstance(config, dict):
                raise ValueError("tokenizer config must be an object")
        except (ValueError,OSError,UnicodeError) as exc:
            errors.append("invalid local tokenizer config: " + type(exc).__name__)
            config = {}
    basenames = {Path(f).name for f in files}
    present = bool(basenames.intersection({"tokenizer.json","tokenizer.model","tiktoken.model"}))
    return {"files":files,"tokenizer_class":config.get("tokenizer_class"),
            "chat_template_present":bool(config.get("chat_template") or "chat_template.jinja" in basenames),
            "has_template_file":"chat_template.jinja" in basenames,
            "has_inline_template":bool(config.get("chat_template")),
            "status":"invalid" if errors else "metadata_present" if present else "missing",
            "errors":errors}

def tokenizer_metadata(root,spec):
    t = spec.text_config
    names = ("tokenizer.json","tokenizer.model","tiktoken.model","tokenizer_config.json",
             "special_tokens_map.json","chat_template.jinja")
    primary = _tokenizer_form(root, "", names)
    ids = {n:value(t,n) for n in ("bos_token_id","eos_token_id","pad_token_id")}
    vocab = value(t,"vocab_size")
    issues = list(primary["errors"])
    for key, field in ids.items():
        items = field if isinstance(field,list) else (() if field is None else (field,))
        if items and (not isinstance(vocab,int) or any(type(x) is not int or x<0 or x>=vocab for x in items)):
            issues.append("invalid special token: "+key)
    forms = {"checkpoint_root":primary}
    status = primary["status"]
    if status == "metadata_present" and issues:
        status = "invalid"
    for form_name, relative_dir, extras in _inspection(spec).extra_tokenizer_forms:
        form = _tokenizer_form(root, relative_dir, names + extras)
        forms[form_name] = form
        if form["status"] == "invalid":
            status = "invalid"
            issues.extend(form["errors"])
    return {**primary, "status":status,"errors":issues,"token_ids":ids,"forms":forms,
            "scope":"declared tokenizer metadata only; tokenizer code not executed",
            "selected_form":None,"selection_qualified":False,"token_equivalence":"not_tested"}


def inspect_checkpoint(checkpoint, *, page_size=16, token_capacity=None):
    from .entry_binding import entry_capabilities
    root = Path(checkpoint)
    spec = resolve_model(root)
    t = spec.text_config
    hook = _inspection(spec)
    layers = spec.layers
    geom = {k:value(t,k) for k in ("hidden_size","num_attention_heads","num_key_value_heads","head_dim",
            "num_hidden_layers","vocab_size","max_position_embeddings","num_experts","num_experts_per_tok")}
    model = {"model_type":spec.model_type,"architectures":list(spec.architectures),
             "text_model_type":value(t,"model_type"),"task":spec.task,"origin":spec.origin,
             "dtype":str(value(t,"dtype",value(t,"torch_dtype",value(spec.config,"dtype",value(spec.config,"torch_dtype","unspecified"))))),
             "transformers_version":value(spec.config,"transformers_version"),"executor_kind":spec.executor_kind}
    record = {"model":model,"geometry":geom,"layers":[asdict(layer) for layer in layers],
              "entry_routes":{"scope":"assembly_only", "commands":entry_capabilities(spec),
                              "device_verified":False, "production_admitted":False},
              "position_encoding":{k:value(t,k) for k in ("rope_theta","rope_scaling","rope_parameters","partial_rotary_factor","sliding_window")},
              "missing_runtime_capabilities":list(spec.missing),"operators":{"status":"not_tested"},
              "runtime":{"status":"not_tested"},"numerical":{"status":"not_tested"},"production_admitted":False,
              "qualification":QualificationStatus.DECLARED.value,"content_identity":"not_hashed",
              "tokenizer":tokenizer_metadata(root,spec),"structural":{"status":"config_only"}}
    if spec.family.metadata_only_serve:
        record["runtime"]={"status":"unsupported","scope":"default_streaming_service",
                           "reason":"integrated streaming provider and profile not qualified"}
    if hook.research_entry:
        record["runtime"]["research_entry"] = hook.research_entry
    if not (spec.family.factory or hook.weight_bindings):
        record["matrices"]=[]
        record["structural"]["reason"]="no verified checkpoint layout for this config"
        return record
    if hook.adapter_geometry and spec.executor_kind!="external":
        g=spec.adapter().build_geometry(spec.config)
        geom.update({k:getattr(g,k) for k in tuple(geom) if hasattr(g,k)})
    from .attention.paged.native_flash_sdpa import NATIVE_FLASH_CAPABILITY_PROFILES
    geometry = tuple(geom[k] for k in ("num_attention_heads","num_key_value_heads","head_dim"))
    # A zero-layer or partially declared model cannot prove a geometry match.
    # Check actual per-layer declarations, not just the top-level config.
    def compatible_layer(layer):
        heads = layer.heads
        return (layer.attention in ("mha", "gqa")
                and (heads.query_heads, heads.key_value_heads, heads.head_dim) == geometry
                and heads.value_heads in (None, heads.key_value_heads)
                and heads.value_dim in (None, heads.head_dim)
                and heads.index_heads is None and heads.index_kv_heads is None
                and heads.index_dim is None)
    dense_attention = bool(layers) and all(compatible_layer(layer) for layer in layers)
    # Compare only the static signature; matching shapes do not authorize this
    # provider, workload, or model. Full phase/ABI/device binding is unchanged.
    matches = [asdict(profile) for profile in NATIVE_FLASH_CAPABILITY_PROFILES.values()
               if dense_attention and geometry == profile.geometry]
    record["native_decode_static"] = {
        "requested_geometry":geometry, "matching_profile_declarations":matches,
        "status":"shape_match_only" if matches else "unsupported_geometry_or_attention_semantics",
        "prefill_bound":False,"device_verified":False,"production_admitted":False}
    if hook.state_budget is not None:
        record["state_budget"] = hook.state_budget(spec, model["dtype"], page_size, token_capacity)
    if hook.weight_dtypes and model["dtype"] not in hook.weight_dtypes:
        record["matrices"] = []
        record["structural"] = {"status":"invalid","reason":hook.invalid_dtype_prefix + model["dtype"]}
        return record
    record["matrices"] = matrix_specs(spec)
    if not any(root.glob("*.safetensors")) and not (root/"model.safetensors.index.json").exists():
        record["structural"]["reason"]="no checkpoint shards or index"
        return record
    try:
        if hook.validate_headers is not None:
            valid, validation = hook.validate_headers(root, spec)
        else:
            result=spec.adapter().validate_checkpoint(root,spec.config)
            valid=result.ok
            validation=result.as_dict()
        record["structural"]={"status":"headers_valid" if valid else "invalid","validation":validation}
    except (ValueError, OSError, KeyError) as err:
        record["structural"]={"status":"invalid","reason":str(err)}
    return record
