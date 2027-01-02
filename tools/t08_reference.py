"""Independent resident Hugging Face reference and replayable trajectory binding."""
import base64
from hashlib import sha256 as _hash
from importlib import import_module, metadata
import inspect
from pathlib import Path

from .release_d2_evidence import case_check, demand
from .t07_selection import digest
from .t08_model import ARCH, verify as verify_model


def _installed(package, modules):
    """Require imported implementation files to match their wheel RECORD entries."""
    distribution = metadata.distribution(package)
    registered = {str(entry): entry for entry in distribution.files or ()}
    info = {}
    for module in modules:
        name = module.__name__
        relative = name.replace(".", "/")+("/__init__.py" if hasattr(module, "__path__") else ".py")
        entry = registered.get(relative)
        demand(entry and entry.hash and entry.hash.mode == "sha256", "unrecorded reference source "+name)
        expected = Path(distribution.locate_file(entry)).resolve(strict=True)
        demand(Path(inspect.getfile(module)).resolve(strict=True) == expected, "shadowed reference module "+name)
        content = expected.read_bytes()
        value = _hash(content)
        demand(len(content) == entry.size and
               base64.urlsafe_b64encode(value.digest()).decode("ascii").rstrip("=") == entry.hash.value,
               "installed file differs from RECORD "+name)
        info[relative] = dict(bytes=len(content), sha256=value.hexdigest())
    return dict(version=distribution.version, files=info)


def _implementation(manifest, device):
    import torch
    import transformers
    family = manifest["config"]["model_type"]
    demand(device in ("cpu", "cuda:0"), "expected CPU or one independently leased HF card")
    version = "2.4.1+cpu" if device == "cpu" else "2.4.1+cu121"
    demand(str(torch.__version__) == version and transformers.__version__ == "4.51.3",
           "unsupported reference torch or transformers version")
    root = f"transformers.models.{family}"
    module = import_module(f"{root}.modeling_{family}")
    cls = getattr(module, ARCH[family])
    source = inspect.getfile(module)
    demand(cls.__module__ == module.__name__ and cls.__qualname__ == ARCH[family]
           and inspect.getfile(cls) == source and inspect.getsourcefile(inspect.unwrap(cls.forward)) == source,
           "unexpected model class or forward implementation")
    modules = [transformers, module, import_module(f"{root}.configuration_{family}"),
               import_module("transformers.modeling_utils"), import_module("transformers.cache_utils"),
               import_module("transformers.modeling_rope_utils"),
               import_module("transformers.integrations.sdpa_attention")]
    installed = dict(transformers=_installed("transformers", modules), torch=_installed("torch", [torch]),
                     safetensors=_installed("safetensors", [import_module("safetensors"),
                                                           import_module("safetensors.torch")]))
    demand(installed["transformers"]["version"] == transformers.__version__ and
           installed["torch"]["version"] == version, "mismatched installation metadata")
    return cls, dict(installation=installed, implementation=module.__name__+"."+cls.__qualname__,
                     source_sha256=_hash(Path(source).read_bytes()).hexdigest())


def _tensor_digest(t):
    t = t.detach().contiguous()
    return _hash(memoryview(t.numpy()).cast("B")).hexdigest()


def _proof(raw, case, manifest, sha256, device, source):
    import torch
    from .practical_score import check_reference
    demand(digest(manifest) == sha256, "HF model identity not approved")
    vocab = manifest["config"]["vocab_size"]
    req = case_check(case, vocab)
    demand(all(len(r["prompt_ids"])+len(r["forced_ids"]) <= manifest["config"]["max_position_embeddings"]
               for r in req), "reference exceeds the approved context")
    check_reference(raw, {r["id"]: r for r in req}, vocab)
    demand(raw["class"] == ARCH[manifest["config"]["model_type"]] and
           raw["hf_source"] == source["source_sha256"], "different reference implementation")
    records = {}
    for path in ("teacher", "free"):
        records[path] = {}
        for request in req:
            owner = request["id"]
            record = raw[path][owner]
            logits = record["logits"]
            demand(type(logits) is torch.Tensor and not logits.requires_grad, "unexpected reference tensor")
            expected = [] if device == "cpu" else [
                [dict(layer=i, ops={"aten::_scaled_dot_product_flash_attention": 1})
                 for i in range(manifest["geometry"]["layers"])] for _ in record["tokens"]]
            demand(record["ops"] == expected, "unobserved HF layer or attention operator")
            meta = {k: v for k, v in record.items() if k != "logits"}
            records[path][owner] = dict(trajectory_sha256=digest(meta), logits_sha256=_tensor_digest(logits),
                                        shape=list(logits.shape), steps=len(record["tokens"]))
    return dict(schema="cascade.t08.independent_hf.v1", device=device, attention="sdpa", dtype="bfloat16",
                model_sha256=sha256, weights_sha256=manifest["weights_sha256"], case_sha256=digest(case),
                producer=raw["producer"], trajectories=records, **source)


def verify(raw, provenance, case, manifest, sha256, *, device="cpu"):
    """Recheck every row and input trajectory against the installed reference."""
    _, source = _implementation(manifest, str(device))
    demand(digest(provenance) == digest(_proof(raw, case, manifest, sha256, str(device), source)),
           "reference provenance, input or logits changed")


def capture(checkpoint: Path, case: dict, *, device="cpu", manifest: dict, sha256: str,
            check_authorization=None):
    """Run only the installed official model with a private HF cache per owner and trajectory."""
    import torch
    from .release_d2_capture import hf_capture
    device = str(device)
    cuda = device == "cuda:0"
    demand(device == "cpu" or (cuda and callable(check_authorization)), "missing resident HF lease")
    check = check_authorization if cuda else (lambda: None)
    check()
    verify_model(checkpoint, manifest, sha256)
    case_check(case, manifest["config"]["vocab_size"])
    cls, source = _implementation(manifest, device)
    check()
    model, loading = cls.from_pretrained(checkpoint, local_files_only=True, use_safetensors=True,
                                         torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                         output_loading_info=True, **({"device_map": device} if cuda else {}))
    model.eval()
    demand(not any(loading.values()) and type(model) is cls and model.config._attn_implementation == "sdpa"
           and all(p.device == torch.device(device) and p.dtype == torch.bfloat16 for p in model.parameters())
           and (model.get_input_embeddings().weight is model.get_output_embeddings().weight)
           == manifest["geometry"]["tied"], "HF did not fully load the approved model")
    check()
    raw = hf_capture(model, case, device, cuda=cuda)
    check()
    del model
    verify_model(checkpoint, manifest, sha256)
    proof = _proof(raw, case, manifest, sha256, device, source)
    check()
    return raw, proof
