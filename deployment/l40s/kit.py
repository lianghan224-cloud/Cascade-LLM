"""Self-contained Linux rental bootstrap. Only 'run' hands control to the live launcher."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import uuid

KIT = Path(__file__).resolve().parent
GIB = 1 << 30
MASK = dict(CUDA_VISIBLE_DEVICES="-1", NVIDIA_VISIBLE_DEVICES="void")


def need(value, why):
    if not value:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def publish(tmp, path):
    # A same-filesystem hard link fails atomically if a previous seal exists.
    os.link(tmp, path)
    tmp.unlink()


def save(path, obj):
    tmp = path.with_name(".new-" + uuid.uuid4().hex)
    with tmp.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    publish(tmp, path)


def check(path, pin):
    need(path.is_file() and not path.is_symlink() and path.stat().st_size == pin.get("bytes", path.stat().st_size)
         and sha(path) == pin["sha256"], "missing or corrupt: " + str(path))


def fetch(url, path, pin, offline):
    need(url.startswith("https://") and not path.is_symlink(), "unsafe source or destination")
    if offline or path.exists():
        check(path, pin)
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".part")
    need(not tmp.is_symlink(), "linked partial file")
    expected = pin.get("bytes")
    for attempt in range(4):
        if tmp.exists() and (expected is None or tmp.stat().st_size >= expected):
            if sha(tmp) == pin["sha256"]:
                check(tmp, pin)
                publish(tmp, path)
                return
            if expected is not None:
                tmp.rename(path.with_name(".bad-" + uuid.uuid4().hex))
        offset = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Accept-Encoding":"identity"}
        if offset:
            headers["Range"] = "bytes=%d-" % offset
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as r:
                need(r.geturl().startswith("https://"), "non-HTTPS redirect")
                if r.status == 206:
                    need(r.headers.get("Content-Range","").startswith("bytes %d-" % offset), "wrong range")
                else:
                    need(r.status == 200, "download refused")
                    offset = 0
                with tmp.open("ab" if offset else "wb") as f:
                    for part in iter(lambda: r.read(4 << 20), b""):
                        need(f.tell()+len(part) <= (expected or 3*GIB), "oversized payload")
                        f.write(part)
                    f.flush()
                    os.fsync(f.fileno())
            if expected is not None and tmp.stat().st_size < expected:
                raise OSError("short response")
            check(tmp, pin)
            publish(tmp, path)
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def release():
    info = read(KIT/"release.json")
    need(info["schema"]=="cascade.rental.kit.v1" and info["target"]=="sm89","wrong kit")
    wheel = info["wheel"]
    required = {"source.bundle","kit.py","dependencies.json","requirements.lock","site.template.json",
                "permit.template.json","model-pins.json",wheel}
    suite = {(p.relative_to(KIT)).as_posix() for p in (KIT/"suite-sm89").rglob("*") if p.is_file()}
    # This bootstrap runs before any project package is installed.
    need(type(wheel) is str and re.fullmatch(
             r"cascade_llm_runtime-[0-9][a-zA-Z0-9._+]*-py3-none-any\.whl", wheel)
         and len(suite)==110 and set(info["files"])==required|suite,"incomplete release")
    for name,pin in info["files"].items():
        need((KIT/name).resolve().is_relative_to(KIT), "kit member outside root")
        check(KIT/name,pin)
    need(sha(KIT/"suite-sm89"/"inputs.json")==info["suite_sha256"], "unbound inputs")
    return info


def source(root, info):
    for name in ("src","c8"):
        path = root/name
        commit, tree = info[name]
        if not path.exists():
            scratch = root/(".clone-"+uuid.uuid4().hex)
            subprocess.run(["git","clone","-q","--no-checkout",KIT/"source.bundle",scratch],check=True)
            subprocess.run(["git","checkout","-q","--detach",commit],cwd=scratch,check=True)
            scratch.rename(path)
        def git(*args):
            return subprocess.check_output(["git",*args],cwd=path,text=True).splitlines()
        need(git("rev-parse","HEAD","HEAD^{tree}")==[commit,tree] and not git("status","--porcelain","--ignored"),
             "changed checkout: "+name)


def dependencies(root, offline):
    for pin in read(KIT/"dependencies.json").values():
        fetch(pin["url"],root/"wheelhouse"/pin["filename"],pin,offline)


def run(cmd, cwd, *, live=False):
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INDEX="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    for key in ("PYTHONPATH","PYTHONHOME","PIP_TARGET","PIP_PREFIX","PIP_USER","VIRTUAL_ENV"):
        env.pop(key,None)
    if live:
        os.chdir(cwd)
        os.execve(cmd[0],list(map(str,cmd)),env)
    subprocess.run(cmd, env=dict(env,**MASK),cwd=cwd,check=True)


def install(root, info, offline):
    v = root/"venv"
    python = v/"bin/python"
    stamp = root/"installed.json"
    if not stamp.exists():
        dependencies(root, offline)
        if not python.exists():
            run([sys.executable,"-IB","-m","venv",v],root)
        pip = [python,"-IB","-m","pip","--isolated","install","--no-index","--no-cache-dir","--no-deps","--no-compile"]
        run([*pip,"--require-hashes","--find-links",root/"wheelhouse","-r",KIT/"requirements.lock"],root)
        run([*pip,"--force-reinstall",KIT/info["wheel"]],root)
        audit(root, info)
        save(stamp,dict(release=sha(KIT/"release.json")))
    else:
        need(read(stamp)["release"]==sha(KIT/"release.json"),"use a new root for this release")
        audit(root, info)


def audit(root, info):
    python = root/"venv/bin/python"
    run([python,"-IB","-m","pip","check"],root)
    code = """
import importlib.metadata as md,json,sys,zipfile
from pathlib import Path
import tools.practical_launch, layer_streaming, torch, transformers, tokenizers
from tools.practical_device import require
from tools.practical_diagnostic import check_software
import ctypes
stack=check_software()
for name,row in stack['libraries'].items():
    lib_handle=ctypes.CDLL(row['path'])
    if name=='nvrtc':
        x,y=ctypes.c_int(),ctypes.c_int()
        require(lib_handle.nvrtcVersion(ctypes.byref(x),ctypes.byref(y))==0 and (x.value,y.value)==(12,1),'NVRTC')
    elif name=='cupti':
        api=ctypes.c_uint()
        require(lib_handle.cuptiGetVersion(ctypes.byref(api))==0 and api.value>0,'CUPTI API')
lib=Path(layer_streaming.__file__).resolve().parents[1]
require(lib.is_relative_to(Path(sys.prefix)) and Path(tools.practical_launch.__file__).is_relative_to(lib),
        'imports escaped wheel installation')
require(torch.version.cuda=='12.1' and not torch.cuda.is_initialized(),'wrong stack or early CUDA initialization')
for key,pin in json.load(open(sys.argv[1])).items():
    require(md.version(key)==pin['version'], 'changed dependency '+key)
with zipfile.ZipFile(sys.argv[2]) as archive:
    for member in archive.namelist():
        if member.startswith(('layer_streaming/','tools/')) and not member.endswith('/'):
            require((lib/member).read_bytes()==archive.read(member),'changed installed file '+member)
print('isolated imports',layer_streaming.__file__,tools.practical_launch.__file__,torch.__version__)
"""
    run([python,"-IB","-c",code,KIT/"dependencies.json",KIT/info["wheel"]],root)


def tool(root, module, *argv, live=False):
    run([root/"venv/bin/python","-B","-m","tools."+module,*argv],root/"src",live=live)


def model_keys(large, only):
    if only is not None:
        need(not large and only in ("llama", "qwen"), "invalid single-family staging")
        return (only,)
    return ("llama", "qwen", "large") if large else ("llama", "qwen")


def plain_member(root, relative):
    """Validate every path component before even stat'ing a target through an alias."""
    need(not relative.is_absolute() and ".." not in relative.parts, "invalid relative cache path")
    path=root
    for part in relative.parts:
        path=path/part
        need(not path.is_symlink(), "linked cache or model component")
    return path


def models(root, large, offline, *, verify_only=False, cache_from=None, only=None):
    keys = model_keys(large, only)
    need(only is None or offline, "T08 single-family staging is offline only")
    pins = read(KIT/"model-pins.json")
    if large and not verify_only:
        code = """from tools.l40s_rental import host_resources,GIB
from tools.practical_device import require
r=host_resources()
require(r['capacity']>=192*GIB and r['available']>=168*GIB and r['cpu']>=4
        and (r['memlock'] is None or r['memlock']>=8*GIB),'G3 host insufficient')"""
        run([root/"venv/bin/python","-B","-c",code],root/"src")
        if cache_from:
            cache(root,cache_from,large=True)
    for key in keys:
        obj = pins[key]
        folder = plain_member(root, Path("models")/obj["name"])
        need(folder.resolve().is_relative_to(root/"models"),"model path escaped storage")
        if only is not None:
            # Tokenizer identity also inspects optional files beyond the locked inventory.
            need(not any(p.is_symlink() for p in folder.rglob("*")), "linked checkpoint content")
        for name in obj["files"]:
            plain_member(folder,Path(name))
        if not verify_only:
            folder.mkdir(parents=True,exist_ok=True)
        remaining = sum(v["bytes"] for k,v in obj["files"].items() if not (folder/k).exists())
        if not verify_only:
            need(shutil.disk_usage(folder).free > remaining+(76 if large else 65)*GIB, "model and evidence space")
        for filename, pin in obj["files"].items():
            fetch(obj["source_url"]+filename,folder/filename,pin,offline)
        print("verified",obj["name"],obj["revision"],obj["shards"],flush=True)


def rebind(root, info, *, only=None):
    target = root/"suite-sm89"
    selection = [] if only is None else ["--only",only]
    if not target.exists():
        tool(root,"l40s_suite","bind","--source",KIT/"suite-sm89","--sha256",info["suite_sha256"],
             "--models",root/"models","--out",target,*selection)
    else:
        # A local paths file may be stale. Check the release binding before following any model name.
        recompute_bound(root,info)
        tool(root,"l40s_suite","verify","--source",target,"--sha256",sha(target/"inputs.json"),"--models",root/"models",*selection)
    return recompute_bound(root,info)


def recompute_bound(root,info):
    target = root/"suite-sm89"
    model_root = root/"models"
    # Recompute the expected seal from the original template, never trust a pre-existing local seal.
    code = """import sys,tempfile
from pathlib import Path
from tools.l40s_suite import bind,sha,require
src,expected,models,bound=sys.argv[1:]
with tempfile.TemporaryDirectory(dir=Path(bound).parent) as tmp:
    require(bind(Path(src),expected,Path(models),Path(tmp)/'new',template=True)==sha(Path(bound)/'inputs.json'),
            'relocated suite differs from release')
"""
    run([root/"venv/bin/python","-B","-c",code,KIT/"suite-sm89",info["suite_sha256"],model_root,target],root/"src")
    return sha(target/"inputs.json")


def g5_request(args):
    """Only a single explicit candidate may enter formal capture."""
    need(args.matrix=="g5" and args.action in ("prepare","plan","run") and
         args.arm in ("A","B","C","D") and not (args.large or args.large_plus or
         args.replay or args.model or args.scene) and type(args.seconds) is int and args.seconds>600,
         "G5 requires one --arm, both models, and an explicit bounded single-card workflow")
    names = ("qkv","gate_up","residual_rms","silu_mul","rope_kv","final_head")
    selected = [] if args.fusion is None else list(names) if args.fusion=="all" else args.fusion.split("+")
    need((not selected or args.arm=="D") and len(selected)==len(set(selected)) and set(selected)<=set(names),
         "only D accepts a single named fusion combination, no sweep")
    return dict(arm=args.arm, fusions=[n for n in names if n in selected], prefetch_depth=2,
                resident_prefix_layers=0, seconds=args.seconds)


def config(root, info, args):
    cfg = read(KIT/"site.template.json")
    target = root/"suite-sm89"
    model_root = root/"models"
    wheel = KIT/info["wheel"]
    cfg.update(matrix=args.matrix,version=info["src"],suite_sha256=recompute_bound(root,info),wheel_sha256=sha(wheel),
               pins_sha256=sha(KIT/"model-pins.json"),compute_compare=args.compare,run_large=args.large,
               paths=dict(out=str(root/"evidence"),wheel=str(wheel),inputs=str(target),c8=str(root/"c8"),
                          installed_python=str(root/"venv/bin/python"),models=str(model_root),
                          pins=str(KIT/"model-pins.json")))
    if getattr(args,"large_plus",False):
        need(args.large and not args.compare and args.matrix=="g2","G3+ requires isolated G2 and G3")
        cfg["run_large_plus"]=True
    if args.matrix=="g5":
        selection=g5_request(args)
        cfg.update(g5=selection,compute_compare=True)
        if selection["fusions"]:
            cfg["fusion"]="+".join(selection["fusions"])
    elif getattr(args,"fusion",None) is not None:
        need(args.matrix=="g4" and args.compare and not args.large,"fusion needs --matrix g4 --compare")
        cfg["fusion"]=args.fusion
    if args.matrix=="g4":
        need(args.compare and not args.large, "G4 only requires --compare and excludes G3")
    if args.action=="run":
        need(args.permit, "run needs --permit, no implicit authorization")
        path = args.permit.resolve(strict=True)
        permit = read(path)
        if args.matrix=="g5":
            need(permit.get("g5")==cfg["g5"] and json.dumps(permit["g5"],sort_keys=True)==
                 json.dumps(cfg["g5"],sort_keys=True), "permit must explicitly cover the exact G5 selection and time")
            cfg["authorization"]["g5"]=permit.pop("g5")
        need(set(permit)==set(read(KIT/"permit.template.json")), "incomplete or unknown permit fields")
        cfg["node"] = permit.pop("node")
        permit["uuids"] = [permit.pop("uuid")]
        permit["evidence"] = str((path.parent/permit["evidence"]).resolve(strict=True))
        cfg["authorization"].update(permit)
    else:
        cfg["matrix"] = args.matrix
    return cfg


def export(root):
    source_dir = root/"evidence"
    need(source_dir.is_dir() and not source_dir.is_symlink(), "no evidence")
    name = "evidence-"+uuid.uuid4().hex
    path = root/(name+".tar")
    tmp = root/(name+".part")
    items = sorted(source_dir.rglob("*"))
    need(all(not x.is_symlink() and (x.is_file() or x.is_dir()) for x in items),"unsupported evidence member")
    need(shutil.disk_usage(root).free > sum(x.stat().st_size for x in items if x.is_file())+GIB,"export space")
    index={item.relative_to(root).as_posix():dict(bytes=item.stat().st_size,sha256=sha(item))
           for item in items if item.is_file()}
    with tarfile.open(tmp,"x") as archive:
        for item in items:
            archive.add(item,item.relative_to(root).as_posix(),recursive=False)
    # Verify the archived bytes before publishing, including partial and failed sessions.
    seen=set()
    with tarfile.open(tmp,"r:") as archive:
        for member in archive:
            if member.isdir():
                continue
            need(member.isfile() and member.name in index and member.name not in seen,
                 "unrecognized or duplicated archive member")
            h=hashlib.sha256()
            with archive.extractfile(member) as stream:
                for block in iter(lambda:stream.read(4<<20),b""):
                    h.update(block)
            need(index[member.name]==dict(bytes=member.size,sha256=h.hexdigest()),
                 "archive byte mismatch: "+member.name)
            seen.add(member.name)
    need(seen==index.keys() and sorted(source_dir.rglob("*"))==items,"incomplete or changing archive")
    publish(tmp,path)
    save(root/(name+".json"),dict(file=path.name,sha256=sha(path),bytes=path.stat().st_size,files=index))
    print(path)


def launch(root,info,args):
    live = args.action=="run"
    cfg = config(root,info,args)
    flags = []
    if args.model or args.scene:
        need(args.model and args.scene and not args.replay,"select a single case or a replay")
        flags += ["--model",args.model,"--scene",args.scene]
    if args.replay:
        flags += ["--replay",args.replay.absolute()]
    need(not (flags and (args.compare or args.large)), "optional stages require their complete controls")
    if getattr(args,"resume",None):
        need(args.matrix=="g5" and args.action in ("run","plan"), "--resume belongs to G5 only")
        flags += ["--resume",args.resume.absolute()]
    if live:
        need(args.matrix in ("g2","g5") or (args.matrix=="g4" and args.compare and not args.large),
             "live mode requires G2, targeted G4 with --compare, or a frozen G5")
        need(not args.large or (root/"models"/"Llama-3.1-70B-Instruct").is_dir(), "prepare G3 first")
    target = root/("session-"+uuid.uuid4().hex)
    target.mkdir(mode=0o700)
    save(target/"site.json",cfg)
    print("site",target,flush=True)
    phase="g5" if args.matrix=="g5" else "diagnostic"
    tool(root,"practical_launch",phase if live else phase+"-plan","--config",target/"site.json",
         "--seconds",str(args.seconds),"--reserve-seconds","600",*flags,live=live)
    # Offline planning only. The live command replaces this process.
    common = ["--inputs",root/"suite-sm89","--sha256",cfg["suite_sha256"]]
    trials=["--fusion",args.fusion] if getattr(args,"fusion",None) is not None else []
    if trials:
        tool(root,"r6_diagnostic","--compile-only")
    if args.action=="prepare" or args.controls or trials:
        if args.action=="prepare" or args.controls:
            tool(root,"l40s_c8",*common,"--c8",root/"c8","--out",target/"c8.json")
        tool(root,"l40s_compute",*common,"--plan-only","--factorial",*trials)
    if args.large:
        tool(root,"l40s_large","plan","--models",root/"models","--pins",KIT/"model-pins.json","--out",target/"large")
    if args.action=="prepare":
        tool(root,"t06_semantics","--suite",root/"suite-sm89","--out",target/"cpu-frontend.json")
    if args.resources:
        code = """import json,shutil,sys
from pathlib import Path
from tools.l40s_rental import budget,host_resources,requirements
cfg=json.load(open(sys.argv[1]))
out=Path(cfg['paths']['out'])
plan,=[p for p in out.glob('00_environment/*/diagnostic-plan.json')
       if sys.argv[1] in json.load((p.parent/'inputs.json').open())['arguments']]
g5=json.load((plan.parent/"g5-plan.json").open()) if cfg["matrix"]=="g5" else None
diag=json.load(plan.open())
print(json.dumps(requirements(cfg,diag,large=cfg['run_large'],g5=g5),indent=2),flush=True)
print(json.dumps(budget(cfg,diag,host_resources(),shutil.disk_usage(out).free,
                        large=cfg['run_large'],g5=g5),indent=2))"""
        run([root/"venv/bin/python","-B","-c",code,target/"site.json"],root/"src")


def cache(root, previous, *, large=False, only=None, dependencies_only=False):
    """Use verified immutable objects from a separate installation, never its code or grants."""
    keys = model_keys(large, only)
    need(not dependencies_only or (not large and only is None), "dependency import cannot select models")
    previous=previous.resolve(strict=True)
    need(root!=previous and not root.is_relative_to(previous) and not previous.is_relative_to(root),
         "separate cache and work roots required")
    def reuse(rel,pin):
        src,dst=plain_member(previous,rel),plain_member(root,rel)
        if dst.exists() or not src.exists():
            return
        need(src.resolve().is_relative_to(previous) and dst.resolve().is_relative_to(root),
             "cache member outside root")
        check(src,pin)
        dst.parent.mkdir(parents=True,exist_ok=True)
        # Source and destination must never share a writable inode.
        import errno
        import fcntl
        tmp=dst.with_name(".copy-"+uuid.uuid4().hex)
        try:
            with tmp.open("xb") as out, src.open("rb") as inp:
                try:
                    fcntl.ioctl(out,0x40049409,inp.fileno())  # Linux FICLONE
                except OSError as error:
                    if error.errno not in (errno.EXDEV, errno.EOPNOTSUPP, errno.ENOTTY, errno.EINVAL):
                        raise
                    shutil.copyfileobj(inp,out,length=4<<20)
            check(tmp,pin)
            publish(tmp,dst)
        finally:
            tmp.unlink(missing_ok=True)
    if not large:
        for pin in read(KIT/"dependencies.json").values():
            reuse(Path("wheelhouse")/pin["filename"],pin)
    # Offline setup has no authorized family. Read model objects only at preparation.
    if dependencies_only:
        return
    for key,obj in read(KIT/"model-pins.json").items():
        if key in keys and (key=="large")==large:
            for name,pin in obj["files"].items():
                reuse(Path("models")/obj["name"]/name,pin)


def import_cache(root, args, only):
    if args.cache_from:
        need(args.action in ("setup","prepare","models"),"cache import only during staging")
        cache(root, args.cache_from, only=only,
              dependencies_only=args.action == "setup" and args.offline)


def t08_staging(args):
    """An explicit preparation scope never enters the G-series launcher."""
    scope = getattr(args, "t08_scope", None)
    expected = getattr(args, "release_sha256", None)
    if scope is None:
        need(expected is None, "release pin requires explicit T08 staging scope")
        return None
    need(scope in ("llama", "qwen", "both") and args.action in ("prepare", "verify")
         and args.offline and not any(getattr(args, flag, None) for flag in (
             "model","large","large_plus","compare","replay","controls","resources","permit",
             "resume","fusion","arm","scene","g5_root"))
         and args.matrix == "full", "T08 staging is offline prepare or verify only")
    need(expected and not (KIT/"release.json").is_symlink()
         and sha(KIT/"release.json")==expected, "independent release digest required")
    return scope


def check_staging_paths(keys):
    pins = read(KIT/"model-pins.json")
    folders = [pins[k]["name"] for k in pins]
    need(len(folders)==len(set(folders)), "ambiguous checkpoint names")
    for key in keys:
        obj = pins[key]
        folder = obj["name"]
        entry = read(KIT/"suite-sm89"/key/"whole"/"entry.json")
        need(folder and folder not in (".","..") and Path(folder).name==folder
             and Path(entry["checkpoint"]).name==folder, "unbound model directory")
        need(obj["files"] and all(not Path(n).is_absolute() and ".." not in Path(n).parts
             for n in obj["files"]), "unbound model members")


def main(args):
    import fcntl
    os.umask(0o077)
    need(sys.version_info[:2]==(3,10) and platform.system()=="Linux" and platform.machine()=="x86_64",
         "Linux x86_64 Python 3.10 required")
    scope = t08_staging(args)
    only = None if scope == "both" else scope
    root = args.root.resolve()
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    need(not KIT.is_relative_to(root/"src") and not root.is_relative_to(KIT),"separate kit and working directories")
    need(root.stat().st_uid==os.getuid() and root.stat().st_mode & 0o022==0,"use a private, owned root")
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.set_inheritable(lock.fileno(),True)
        if args.action=="export":
            if (root/"evidence"/"04_g5").exists():
                info=release()
                source(root,info)
                audit(root,info)
                tool(root,"t07_campaign","review-all","--root",root/"evidence"/"04_g5")
            return export(root)
        info = release()
        if scope:
            check_staging_paths(model_keys(False, only))
        import_cache(root, args, only)
        if args.action=="deps":
            return dependencies(root,args.offline)
        if args.action=="models" and not args.large:
            return models(root,False,args.offline)
        source(root,info)
        if args.action in ("setup","prepare"):
            install(root,info,args.offline)
        else:
            audit(root,info)
        if args.action=="setup":
            return
        if args.action=="review":
            need(args.g5_root and args.g5_root.resolve().parent==root/"evidence"/"04_g5",
                 "review needs --g5-root under this installation's evidence/04_g5")
            return tool(root,"t07_campaign","review","--root",args.g5_root.absolute())
        if args.action in ("models","verify","prepare"):
            models(root,args.large,args.offline or args.action=="verify",verify_only=args.action=="verify",
                   cache_from=args.cache_from,only=only)
            if args.action=="models":
                return
            print("local suite",rebind(root,info,only=only),flush=True)
            if scope:
                need(sha(KIT/"release.json")==args.release_sha256, "changed T08 release")
                return
            if args.action=="verify":
                return
        launch(root,info,args)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("action",choices=["deps","setup","models","prepare","verify","plan","run","review","export"])
    parser.add_argument("--root",type=Path,default=Path("/workspace/cascade"))
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--t08-scope",choices=("llama","qwen","both"),help="stage only these approved models; no launch")
    parser.add_argument("--release-sha256",help="externally approved release.json SHA-256 for T08 staging")
    parser.add_argument("--cache-from",type=Path,help="previous private root, pinned wheels and models only")
    parser.add_argument("--permit",type=Path)
    parser.add_argument("--matrix",choices=["g2","g4","full","g5"])
    parser.add_argument("--arm",choices=["A","B","C","D"],help="one formal G5 selection")
    parser.add_argument("--resume",type=Path,help="prior G5 directory with identical execution identity")
    parser.add_argument("--g5-root",type=Path,help="one exported or local G5 session for masked review")
    parser.add_argument("--model",choices=["llama","qwen"])
    parser.add_argument("--scene")
    parser.add_argument("--replay",type=Path)
    parser.add_argument("--seconds",type=int)
    parser.add_argument("--large",action="store_true")
    parser.add_argument("--large-plus",action="store_true",help="G3, independent 70B HF and four placement controls")
    parser.add_argument("--compare",action="store_true")
    parser.add_argument("--fusion",help="sweep, all or a + joined list of R6 operations against D")
    parser.add_argument("--controls",action="store_true")
    parser.add_argument("--resources",action="store_true")
    args = parser.parse_args()
    if args.seconds is None:
        args.seconds=10800 if args.large_plus else 5400
    if args.large_plus:
        args.large=True
    args.matrix = args.matrix or ("g2" if args.action=="run" or args.large_plus else "full")
    need(args.matrix=="g5" or not (args.arm or args.resume),"--arm and --resume are G5-only")
    need((args.action=="review")==bool(args.g5_root),"--g5-root is required only for review")
    if args.matrix=="g5":
        g5_request(args)
    main(args)
