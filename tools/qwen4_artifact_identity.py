"""Local checkpoint metadata identity; an index digest is NOT a weight-content digest."""
import hashlib
import json
from pathlib import Path


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()


def checkpoint_identity(checkpoint):
    p=Path(checkpoint)
    config=p/"config.json";index=p/"model.safetensors.index.json";fixture=p/"fixture_identity.json"
    identity={"config.json":sha256(config)}
    if index.is_file():
        identity[index.name]=sha256(index)
    if fixture.is_file():
        info=json.loads(fixture.read_text())
        if (info.get("config_sha256")!=identity["config.json"] or
                sha256(p/"model.safetensors")!=info.get("weights_sha256")):
            raise ValueError("fixture payload/config differs from its recorded identity")
        identity[fixture.name]=sha256(fixture)
    if len(identity)==1:
        identity["model.safetensors"]=sha256(p/"model.safetensors")
    registration=(p/".download/COMPLETE",p/".download/modelscope.json")
    if any(path.exists() for path in registration):
        if not all(path.is_file() for path in registration):raise ValueError("incomplete checkpoint receipt")
        identity.update({str(path.relative_to(p)):sha256(path) for path in registration})
    return identity
