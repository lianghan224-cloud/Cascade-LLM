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

def weight_bindings(spec, policy=None):
    if spec.model_type=="qwen4_moe":
        from .qwen4_text_weights import qwen4_text_weight_specs
        for key,(shape,dtype) in qwen4_text_weight_specs(spec.config).items():
            role = ("linear" if len(shape)==2 and ("proj" in key or ".gate.weight" in key
                    or ".shared_expert_gate.weight" in key or "mix_weight_" in key
                    or "block_inject_weight" in key or key=="lm_head.weight") else "parameter")
            yield from _bind(key,shape,dtype,role)
    else:
        adapter = spec.adapter()
        for w in adapter.enumerate_weights(spec.config,policy=policy):
            yield from _bind(w.key,w.logical_shape,w.storage_dtype,w.role,w.alias_of,w.quantization)

def _linear(binding):
    k = binding.source
    return len(binding.shape)==2 and (binding.role=="linear" or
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
    if spec.model_type == "qwen4_moe":
        compat = _tokenizer_form(root,"tokenizer-compat",names+("vocab.json","merges.txt"))
        forms["tokenizer_compat"] = compat
        if compat["status"] == "invalid":
            status = "invalid"
            issues.extend(compat["errors"])
    return {**primary, "status":status,"errors":issues,"token_ids":ids,"forms":forms,
            "scope":"declared tokenizer metadata only; tokenizer code not executed",
            "selected_form":None,"selection_qualified":False,"token_equivalence":"not_tested"}


def inspect_checkpoint(checkpoint, *, page_size=16, token_capacity=None):
    root = Path(checkpoint)
    spec = resolve_model(root)
    t = spec.text_config
    q4 = spec.model_type=="qwen4_moe"
    geom = {k:value(t,k) for k in ("hidden_size","num_attention_heads","num_key_value_heads","head_dim",
            "num_hidden_layers","vocab_size","max_position_embeddings","num_experts","num_experts_per_tok")}
    model = {"model_type":spec.model_type,"architectures":list(spec.architectures),
             "text_model_type":value(t,"model_type"),"task":spec.task,"origin":spec.origin,
             "dtype":str(value(t,"dtype",value(t,"torch_dtype",value(spec.config,"dtype",value(spec.config,"torch_dtype","unspecified"))))),
             "transformers_version":value(spec.config,"transformers_version"),"executor_kind":spec.executor_kind}
    record = {"model":model,"geometry":geom,"layers":[asdict(layer) for layer in spec.layers],
              "position_encoding":{k:value(t,k) for k in ("rope_theta","rope_scaling","rope_parameters","partial_rotary_factor","sliding_window")},
              "missing_runtime_capabilities":list(spec.missing),"operators":{"status":"not_tested"},
              "runtime":{"status":"not_tested"},"numerical":{"status":"not_tested"},"production_admitted":False,
              "qualification":QualificationStatus.DECLARED.value,"content_identity":"not_hashed",
              "tokenizer":tokenizer_metadata(root,spec),"structural":{"status":"config_only"}}
    if spec.executor_kind in ("moe_research","hybrid_cpu_reference","unsupported"):
        record["runtime"]={"status":"unsupported","scope":"default_streaming_service",
                           "reason":"integrated streaming provider and profile not qualified"}
    if spec.model_type == "qwen3_moe":
        record["runtime"]["research_entry"] = "python -m layer_streaming.moe.research --checkpoint TINY_DIR --tokens 1 2 --decode 3 4"
    if spec.model_type=="qwen4_moe_text" or not (spec.family.factory or q4):
        record["matrices"]=[]
        record["structural"]["reason"]="no verified checkpoint layout for this config"
        return record
    if not q4 and spec.executor_kind!="external":
        g=spec.adapter().build_geometry(spec.config)
        geom.update({k:getattr(g,k) for k in tuple(geom) if hasattr(g,k)})
    from .attention.paged.native_flash_sdpa import NATIVE_FLASH_CAPABILITY_PROFILES
    geometry = tuple(geom[k] for k in ("num_attention_heads","num_key_value_heads","head_dim"))
    dense_attention = all(layer.attention in ("mha","gqa") for layer in spec.layers)
    # Compare only the static signature; matching shapes do not authorize this
    # provider, workload, or model. Full phase/ABI/device binding is unchanged.
    matches = [asdict(profile) for profile in NATIVE_FLASH_CAPABILITY_PROFILES.values()
               if dense_attention and geometry == profile.geometry]
    record["native_decode_static"] = {
        "requested_geometry":geometry, "matching_profile_declarations":matches,
        "status":"shape_match_only" if matches else "unsupported_geometry_or_attention_semantics",
        "prefill_bound":False,"device_verified":False,"production_admitted":False}
    if q4:
        import torch
        from .qwen4_state_adapter import qwen4_cpu_persistent_specs
        from .state_resources import resource_demand
        try:
            dtype = {"bfloat16":torch.bfloat16,"float32":torch.float32}.get(model["dtype"])
            if dtype is None:
                raise ValueError("unsupported Qwen4 CPU state dtype: " + model["dtype"])
            state_specs = qwen4_cpu_persistent_specs(spec.config,dtype=dtype,page_size=page_size)
            record["state_budget"]={
                "scope":"CPU B1 reference; retained and staged request states only",
                "page_size":page_size,"token_capacity":token_capacity,"workspace_bytes":None,
                "resources":[dict(asdict(s),unit="logical_layer_pages" if s.kind=="paged_kv" else "bytes")
                             for s in state_specs],
                "at_capacity":None if token_capacity is None else resource_demand(state_specs,token_capacity),
                "device_fit":"not_proven","peak_rss":"not_measured"}

        except (ValueError, KeyError, TypeError) as err:
            # Header schema and dimensional coverage do not imply CPU execution eligibility.
            record["state_budget"]={"scope":"CPU B1 reference","status":"unsupported",
                                    "device_fit":"not_proven","reason":str(err)}
    if q4 and model["dtype"] not in ("bfloat16","float32"):
        record["matrices"] = []
        record["structural"] = {"status":"invalid","reason":"unsupported Qwen4 weight dtype: " + model["dtype"]}
        return record
    record["matrices"] = matrix_specs(spec)
    if not any(root.glob("*.safetensors")) and not (root/"model.safetensors.index.json").exists():
        record["structural"]["reason"]="no checkpoint shards or index"
        return record
    try:
        if q4:
            from .qwen4_text_weights import preflight_qwen4_text_checkpoint
            validation=preflight_qwen4_text_checkpoint(root,spec.config)
            from .checkpoint import CheckpointManifest, _unique_json_object
            index_path=root/"model.safetensors.index.json"
            if index_path.is_file():
                indexed=json.loads(index_path.read_text(encoding="utf-8"),object_pairs_hook=_unique_json_object)["weight_map"]
            else:
                indexed=CheckpointManifest.from_path(root).tensors
            validation["excluded_keys"]={
                "vision":sorted(k for k in indexed if k.startswith("model.visual.")),
                "mtp":sorted(k for k in indexed if k.startswith("mtp."))}
            valid=True
        else:
            result=spec.adapter().validate_checkpoint(root,spec.config)
            valid=result.ok
            validation=result.as_dict()
        record["structural"]={"status":"headers_valid" if valid else "invalid","validation":validation}
    except (ValueError, OSError, KeyError) as err:
        record["structural"]={"status":"invalid","reason":str(err)}
    return record
