"""Relocate a sealed SM89 suite without copying weights or changing requests."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile

from .practical_device import require
from .practical_bench import check_suite, sha, read, REQUIRED
from .practical_long_inputs import BASE, SCENES, MODELS, OLD, NEW, tokenizer_identity
from .d2_coverage import check_contract


def encoded(value):
    return json.dumps(value, indent=2, allow_nan=False).encode()


def index(root):
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p != root/"inputs.json"}


def base_index(files):
    return {k:v for k,v in sorted(files.items()) if k in ("weights.sha256","tokenizer.sha256")
            or ("/" in k and k.split("/")[1] in BASE)}


def seal(root, models):
    """Operate only on a new private copy. Rebuild both profiles and all transitive seals."""
    extended = read(root/"long-inputs.json")
    for model in MODELS:
        for scene in sorted(REQUIRED):
            panel = root/model/scene
            ids = {}
            for prefix,profile in (("",NEW),("c8-",OLD)):
                entry_path,contract_path = (panel/(prefix+k+".json") for k in ("entry","contract"))
                entry,contract = read(entry_path),read(contract_path)
                require(entry["profile"] == profile and entry["native"]["sm"] == "sm89", "wrong SM89 profile")
                check_contract(read(panel/"case.json"),contract,sha(panel/"case.json"),sha(entry_path))
                entry["checkpoint"] = str(models/PurePosixPath(entry["checkpoint"]).name)
                entry_path.write_bytes(encoded(entry))
                ids[profile] = contract["entry_sha256"] = sha(entry_path)
                contract_path.write_bytes(encoded(contract))
            if scene in SCENES:
                item = read(panel/"source.json")
                item["entry_sha256"] = ids
                (panel/"source.json").write_bytes(encoded(item))
                extended["models"][model]["scenes"][scene]["entry_sha256"] = ids
    parent = base_index(index(root))
    require(len(parent)==52, "missing base scene")
    extended["parent_sha256"] = hashlib.sha256(encoded(parent)).hexdigest()
    (root/"long-inputs.json").write_bytes(encoded(extended))
    (root/"inputs.json").write_bytes(encoded(index(root)))


def model_root(models, only):
    physical = Path(models).resolve(strict=True)
    if only is not None:
        require(Path(os.path.abspath(models)) == physical, "linked model root")
    return physical


def verify(root, digest, *, models=None, only=None):
    """Verify the entire sealed suite. Restrict only physical checkpoint access."""
    require(only is None or (only in MODELS and models is not None), "unknown or unbound family")
    require(not root.is_symlink() and not any(p.is_symlink() for p in root.rglob("*")), "linked suite member")
    check_suite(root,digest)
    files=read(root/"inputs.json")
    require(len(files)==109 and index(root)==files,"unsealed suite files")
    ext=read(root/"long-inputs.json")
    require(ext["parent_sha256"]==hashlib.sha256(encoded(base_index(files))).hexdigest(),
            "base input seal mismatch")
    if models is not None:
        models = model_root(models, only)
    selected = None
    for model,kind in MODELS.items():
        template=read(root/model/"whole"/"entry.json")
        if models is not None and (only is None or model==only):
            checkpoint=models/PurePosixPath(template["checkpoint"]).name
            require(str(checkpoint)==template["checkpoint"] and not checkpoint.is_symlink()
                    and checkpoint.resolve(strict=True).is_relative_to(models),"checkpoint root changed")
            if only is not None:
                # Check optional tokenizer members and nested templates before reading any bytes.
                require(not any(p.is_symlink() for p in checkpoint.rglob("*")), "linked checkpoint content")
            require(read(checkpoint/"config.json")["model_type"]==kind,"checkpoint family changed")
            hashes=tokenizer_identity(checkpoint,root/"weights.sha256",template["checkpoint_sha256"])
            require(hashes==ext["models"][model]["tokenizer_files"],"tokenizer changed")
            if only is not None:
                selected = checkpoint.name
        for scene in REQUIRED:
            panel=root/model/scene
            entry=read(panel/"entry.json")
            require(entry["profile"]==NEW and entry["native"]["sm"]=="sm89" and
                    all(entry[k]==template[k] for k in ("checkpoint","checkpoint_sha256")) and
                    read(panel/"c8-entry.json")==dict(entry,profile=OLD),"mixed entry identity")
            for pre in ("","c8-"):
                check_contract(read(panel/"case.json"),read(panel/(pre+"contract.json")),
                               sha(panel/"case.json"),sha(panel/(pre+"entry.json")))
            if scene in SCENES:
                source=read(panel/"source.json")
                expected=dict(case_sha256=sha(panel/"case.json"),workload_sha256=sha(panel/"workload.json"),
                              entry_sha256={NEW:sha(panel/"entry.json"),OLD:sha(panel/"c8-entry.json")})
                require(ext["models"][model]["scenes"][scene]==expected and
                        all(source[k]==v for k,v in expected.items()),"extended input seal mismatch")
    if models is not None:
        require(only is None or selected, "selected checkpoint missing")
        verify_weights(root,models,only_name=selected)
    return digest


def verify_weights(root,models,*,only_name=None):
    models = model_root(models, only_name)
    seen=set()
    for line in (root/"weights.sha256").read_text(encoding="utf8").splitlines():
        wanted,key=line.split()
        rel=PurePosixPath(key)
        require(not rel.is_absolute() and len(rel.parts)==2 and ".." not in rel.parts
                and rel.as_posix()==key and key not in seen, "bad weight inventory")
        seen.add(key)
        if only_name is not None and rel.parts[0]!=only_name:
            continue
        path=models/key
        require(len(PurePosixPath(key).parts)==2 and not path.parent.is_symlink() and not path.is_symlink()
                and path.resolve(strict=True).is_relative_to(models), "bad weight path")
        stamp=lambda: tuple(getattr(path.stat(), key) for key in ("st_dev","st_ino","st_size","st_mtime_ns","st_ctime_ns"))
        before=stamp()
        require(sha(path)==wanted and before==stamp(),"weight mismatch: "+key)
    require(only_name is None or any(PurePosixPath(k).parts[0]==only_name for k in seen),
            "empty selected weight inventory")


def bind(source, digest, models, out, *, template=False, only=None):
    require(only is None or (not template and only in MODELS), "invalid binding scope")
    require(not out.exists() and not out.is_symlink() and not out.resolve().is_relative_to(source.resolve()),
            "new suite destination required")
    require(not source.is_symlink() and not any(p.is_symlink() for p in source.rglob("*")), "linked source")
    check_suite(source,digest)
    require(len(index(source))==109 and read(source/"inputs.json")==index(source),"extra files")
    if template:
        models=PurePosixPath(models)
        require(models.is_absolute() and ".." not in models.parts, "invalid template root")
    else:
        verify(source,digest)
        models=model_root(models,only)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        root=Path(td)/"new"
        shutil.copytree(source,root)
        check_suite(root,digest)
        seal(root,models)
        result=verify(root,sha(root/"inputs.json"),models=None if template else models,only=only)
        require(sha(source/"inputs.json")==digest and not out.exists(),"source or destination race")
        root.rename(out)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("action",choices=["bind","verify"])
    parser.add_argument("--source",required=True,type=Path)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--models",type=Path,required=True)
    parser.add_argument("--only",choices=tuple(MODELS))
    parser.add_argument("--out",type=Path)
    a=parser.parse_args()
    if a.action=="bind":
        require(a.out is not None,"--out required")
        print(bind(a.source,a.sha256,a.models,a.out,only=a.only))
    else:
        print(verify(a.source,a.sha256,models=a.models,only=a.only))
