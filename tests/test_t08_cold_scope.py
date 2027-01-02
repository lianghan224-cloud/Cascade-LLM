"""Synthetic scoped cache and complete input contracts. Not a release or model."""
from contextlib import contextmanager
import hashlib
from pathlib import Path, PurePosixPath
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from deployment.l40s import kit
from tools import d2_coverage, l40s_suite as suite
from tools.practical_long_inputs import fingerprint


def fixture(root, selected):
    """Create deterministic inert inputs. Only selected placeholders are written."""
    work, cache = root/"fixture", root/"cache"
    source = work/"suite-sm89"
    source.mkdir(parents=True)
    cache.mkdir()
    def save(path, obj):
        path.write_bytes(suite.encoded(obj))
        return suite.sha(path)
    weights, tokenizers, pins, extra = [], [], {}, {}
    for family, kind in suite.MODELS.items():
        name = family+"-inert"
        shard = "part.safetensors"
        mapping = {"fixture":shard}
        payload = {"config.json":suite.encoded(dict(model_type=kind)),
                   "model.safetensors.index.json":suite.encoded(dict(weight_map=mapping)),
                   "tokenizer.json":suite.encoded(dict(fixture=family)),
                   shard:b"inert shape, not a model"}
        files = {k:dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for k,v in payload.items()}
        pins[family] = dict(name=name,files=files,source_url="https://invalid.invalid/",
                            revision="fixture",shards=1)
        if family in selected:
            path = cache/"models"/name
            path.mkdir(parents=True)
            for key, value in payload.items():
                (path/key).write_bytes(value)
        tokens = {"tokenizer.json":files["tokenizer.json"]["sha256"]}
        ck = fingerprint(dict(config=files["config.json"]["sha256"],tokenizer=fingerprint(tokens),
            weights=fingerprint(dict(weight_map=mapping,shards={shard:files[shard]["sha256"]}))))
        extra[family] = dict(tokenizer_files=tokens, scenes={})
        for key, row in files.items():
            target = tokenizers if key == "tokenizer.json" else weights
            target.append(row["sha256"]+"  "+name+"/"+key+"\n")
        for scene in sorted(suite.REQUIRED):
            panel = source/family/scene
            panel.mkdir(parents=True)
            case = dict(limits=dict(max_batch_requests=1), requests=[dict(id="fixture")])
            sha = save(panel/"case.json", case)
            ids = {}
            for prefix, profile in (("",suite.NEW),("c8-",suite.OLD)):
                entry = dict(profile=profile, native=dict(sm="sm89"),
                             checkpoint="/fixtures/"+name, checkpoint_sha256=ck)
                ids[profile] = save(panel/(prefix+"entry.json"),entry)
                save(panel/(prefix+"contract.json"),dict(schema=d2_coverage.SCHEMA,mode="fixed_chunks",
                     case_sha256=sha,entry_sha256=ids[profile],prefill_peak=1,decode_peak=1))
            if scene in suite.SCENES:
                part = save(panel/"workload.json",dict(fixture=True))
                value = dict(entry_sha256=ids, case_sha256=sha, workload_sha256=part)
                save(panel/"source.json",value)
                extra[family]["scenes"][scene] = value
    (source/"weights.sha256").write_bytes("".join(weights).encode())
    (source/"tokenizer.sha256").write_bytes("".join(tokenizers).encode())
    parent = hashlib.sha256(suite.encoded(suite.base_index(suite.index(source)))).hexdigest()
    save(source/"long-inputs.json",dict(parent_sha256=parent,models=extra))
    save(source/"inputs.json",suite.index(source))
    save(work/"model-pins.json",pins)
    save(work/"dependencies.json",{})
    return work, cache


@contextmanager
def forbidden(unselected):
    """Catch even an existence check of an unapproved model root."""
    stat, op = Path.stat, Path.open
    touches = []
    def guard(path):
        if any(n+"-inert" in path.parts for n in unselected):
            touches.append(str(path))
            raise AssertionError("unselected checkpoint was accessed")
    def probe(path,*a,**kw):
        guard(path)
        return stat(path,*a,**kw)
    def read(path,*a,**kw):
        guard(path)
        return op(path,*a,**kw)
    with patch.object(Path,"stat",probe), patch.object(Path,"open",read):
        yield touches


class ColdScope(unittest.TestCase):
    def test_offline_setup_only_imports_wheels_then_scoped_prepare(self):
        # A full cache may contain objects outside the later approved scope.
        # Exercise the same staging dispatcher as the bootstrap, without
        # provisioning an environment, a model, a release or a device.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            work, cache = fixture(base, ("llama", "qwen"))
            wheel = cache / "wheelhouse/stub.whl"
            wheel.parent.mkdir()
            wheel.write_bytes(b"inert")
            pins = {"example": dict(filename=wheel.name, bytes=5, sha256=suite.sha(wheel))}
            (work / "dependencies.json").write_bytes(suite.encoded(pins))
            root = base / "installed"
            root.mkdir()
            args = SimpleNamespace(action="setup", offline=True, cache_from=cache)
            with patch.object(kit, "KIT", work):
                with forbidden(set(suite.MODELS)):
                    kit.import_cache(root, args, None)
                dest = root / "wheelhouse/stub.whl"
                self.assertEqual(dest.read_bytes(), wheel.read_bytes())
                self.assertFalse(dest.samefile(wheel))
                self.assertFalse((root / "models").exists())
                args.action = "prepare"
                with forbidden({"llama"}):
                    kit.import_cache(root, args, "qwen")
                    kit.models(root, False, True, only="qwen", verify_only=True)
                self.assertEqual([p.name for p in (root / "models").iterdir()], ["qwen-inert"])
                args.action = "verify"
                with self.assertRaisesRegex(ValueError, "cache import"):
                    kit.import_cache(root, args, "qwen")
                with self.assertRaisesRegex(ValueError, "cannot select"):
                    kit.cache(root, cache, dependencies_only=True, only="llama")

    def test_direct_scoped_binding_rejects_links_before_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp).resolve()
            work,cache=fixture(base,("qwen",))
            source=work/"suite-sm89"
            digest=suite.sha(source/"inputs.json")
            models=cache/"models"
            bound=base/"bound"
            seal=suite.bind(source,digest,models,bound,only="qwen")
            folder=models/"qwen-inert"
            real=Path.is_symlink
            op=Path.open
            def no_read(p,*a,**kw):
                if p.is_relative_to(folder):
                    raise AssertionError("read before checking checkpoint links")
                return op(p,*a,**kw)
            for key in ("config.json","tokenizer.json","chat_templates"):
                path=folder/key
                if not path.exists():
                    path.mkdir()
                with patch.object(Path,"is_symlink",lambda p:p==path or real(p)),patch.object(Path,"open",no_read):
                    with self.assertRaisesRegex(ValueError,"linked checkpoint"):
                        suite.bind(source,digest,models,base/"again",only="qwen")
                    with self.assertRaisesRegex(ValueError,"linked checkpoint"):
                        suite.verify(bound,seal,models=models,only="qwen")
                self.assertFalse((base/"again").exists())

    def test_alias_refused_before_digest_or_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp).resolve()
            work,cache=fixture(base,("llama", "qwen"))
            fresh=base/"fresh"
            fresh.mkdir()
            is_link=Path.is_symlink
            for path in (cache/"models", cache/"models"/"llama-inert", fresh/"models",
                         fresh/"models"/"llama-inert"):
                def linked(p):
                    return p==path or is_link(p)
                with patch.object(kit,"KIT",work),patch.object(Path,"is_symlink",linked), \
                        patch.object(kit,"sha",side_effect=AssertionError("unapproved read")), \
                        self.assertRaisesRegex(ValueError,"linked cache"):
                    kit.cache(fresh,cache,only="llama")
                self.assertFalse(list(fresh.iterdir()))

    def test_complete_seal_scoped_files(self):
        for only in ("llama","qwen",None):
            with self.subTest(only=only), tempfile.TemporaryDirectory() as tmp:
                base=Path(tmp).resolve()
                selected = kit.model_keys(False,only)
                work, cache=fixture(base,selected)
                source = work/"suite-sm89"
                digest = suite.sha(source/"inputs.json")
                bound = base/"bound"
                with patch.object(kit,"KIT",work), forbidden(set(suite.MODELS)-set(selected)), \
                        patch.object(kit.urllib.request,"urlopen",side_effect=AssertionError("unexpected download")):
                    kit.check_staging_paths(selected)
                    kit.models(cache,False,True,only=only,verify_only=True)
                    seal=suite.bind(source,digest,cache/"models",bound,only=only)
                    self.assertEqual(seal,suite.verify(bound,seal,models=cache/"models",only=only))
                    self.assertEqual(len(suite.index(bound)),109)
                    # A template always targets a Linux installation, even on Windows.
                    posix=PurePosixPath(cache/"models")
                    expected=seal if posix.is_absolute() else digest
                    self.assertEqual(expected,suite.bind(source,digest,
                        posix if posix.is_absolute() else "/fixtures",base/"template",template=True))
                if only:
                    with self.assertRaises((ValueError,OSError)):
                        suite.verify(bound,seal,models=cache/"models")
                selected_root=cache/"models"/(selected[0]+"-inert")
                for key in ("part.safetensors","tokenizer.json"):
                    item=selected_root/key
                    old=item.read_bytes()
                    item.write_bytes(b"changed fixture")
                    with self.assertRaises((ValueError,RuntimeError)):
                        suite.verify(bound,seal,models=cache/"models",only=only)
                    item.write_bytes(old)
                (bound/"qwen"/"whole"/"entry.json").unlink()
                with self.assertRaises((ValueError,OSError)):
                    suite.verify(bound,seal,models=cache/"models",only=only)

    def test_isolated_offline_scope_cannot_be_a_launch(self):
        args=SimpleNamespace(t08_scope="llama",action="prepare",offline=True,matrix="full",release_sha256=None)
        for change in ({},{"action":"run"},{"offline":False},{"model":"qwen"},
                       {"t08_scope":"large"},{"permit":"not allowed"}):
            with self.assertRaises(ValueError):
                kit.t08_staging(SimpleNamespace(**{**vars(args),**change}))
        with self.assertRaises(ValueError):
            kit.model_keys(True,"llama")
        with self.assertRaises(ValueError):
            kit.models(Path("."),False,False,only="qwen")

    def test_unknown_scope_and_wrong_pin_against_absent_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            work,cache=fixture(root,("llama",))
            source=work/"suite-sm89"
            with self.assertRaises(ValueError):
                suite.bind(source,"0"*64,cache/"models",root/"bad",only="llama")
            self.assertFalse((root/"bad").exists())
            with self.assertRaises(ValueError):
                suite.verify(source,suite.sha(source/"inputs.json"),models=cache/"models",only="unknown")
            with self.assertRaises(ValueError):
                suite.bind(source,suite.sha(source/"inputs.json"),cache/"models",root/"test",
                           template=True,only="qwen")
