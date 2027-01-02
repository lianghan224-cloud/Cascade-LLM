"""Portable negative controls for the cross-version gate. No torch or GPU."""
import copy
import unittest

from tools.t08_regression import SCHEMA, VERSION, compare, digest


def fixture():
    plan = dict(schema=SCHEMA, policy=VERSION, cases={})
    def side(number):
        return dict(build=dict(device=digest("local"), environment=digest("stack"),
                               source=digest(["src", number]), wheel=digest(["wheel", number]),
                               files={"common.py": digest("same"), "path.py": digest(number)}), cases={})
    left, right = side(1), side(2)
    plan["baseline"] = digest(left["build"])
    for key in ("Alpha", "Beta", "Reject", "Keep", "Fresh"):
        numerical = key in ("Alpha", "Beta", "Fresh")
        execute = key != "Reject"
        identity = dict(entry="public", model=digest("model"), input=digest(key), request=key,
                        generation=1, phase="prefill" if numerical else "admission",
                        comparison="Ho" if numerical else "contract", scenario="case", trajectory="free")
        rule = dict(position=0, prefix=digest(["ids", key]), reference_sha256=digest(["hf", key]), vocab=64)
        contract = dict(identity=identity, expect="execute" if execute else "reject",
                        reference=digest(["reference", key]), budget=64, routes=["normal"],
                        rows=[rule] if numerical else [], new=key == "Fresh", exact=False,
                        dependencies=["common.py" if key == "Keep" else "path.py"], target=key.lower())
        plan["cases"][key] = contract
        for n, side_ in enumerate((left, right)):
            if not n and key == "Fresh":
                continue
            row = dict(rule, policy=VERSION, phase="prefill", candidate=3, hf=3, top5_hits=5,
                       kl=0., cosine=1., bitwise=True, ordered_top10=True, stable_top10=True,
                       max_abs=0., outside=0, outside64=0, first_outside=None, first_outside64=None,
                       candidate_sha256=rule["reference_sha256"])
            record = dict(identity=identity.copy(), build=digest(side_["build"]), policy=VERSION,
                          reference=contract["reference"], contract=digest(contract), run=str(n)+key,
                          peak=64, elapsed_ns=n+1, outcome=contract["expect"], route="normal",
                          issued=execute, delivered=execute, eligible=execute, released=True,
                          rows=[row] if numerical else [], capture=digest(["raw", n, key]), status="complete")
            side_["cases"][key] = seal(record)
    return plan, left, right


def seal(record):
    record["evidence"] = digest({k: v for k, v in record.items() if k != "evidence"})
    return record


def lose(record):
    record["rows"][0].update(candidate_sha256=digest(["changed", record["run"]]), max_abs=.125,
                             outside=1, outside64=1, bitwise=False, first_outside=17, first_outside64=17,
                             cosine=.99998, kl=.00002)
    seal(record)


def controls():
    yield "clean", None, fixture()
    p, a, b = fixture()
    lose(a["cases"]["Alpha"])
    lose(b["cases"]["Beta"])
    yield "equal_total", "Beta", (p, a, b)
    for field, value in (("status", "skipped"), ("status", "timeout"), ("reference", digest(2)),
                         ("route", "undeclared"), ("outcome", "reject"), ("peak", 65),
                         ("eligible", False), ("issued", False), ("released", False),
                         ("delivered", False), ("rows", []), ("rows", [None])):
        p, a, b = fixture()
        r = b["cases"]["Beta"]
        r[field] = value
        seal(r)
        yield field+("_"+value if field == "status" else "_malformed" if value == [None] else ""), "Beta", (p, a, b)
    for field in ("prefix", "vocab", "position", "skipped"):
        p, a, b = fixture()
        r = b["cases"]["Beta"]
        r["rows"][0][field] = digest("other") if field == "prefix" else 13
        seal(r)
        yield "row_"+field, "Beta", (p, a, b)
    for mode in ("deletion", "copied", "relabel", "slice", "stale", "policy", "illegal", "inherit", "weak"):
        p, a, b = fixture()
        cases = b["cases"]
        r = cases["Beta"]
        if mode == "deletion":
            del cases["Beta"]
        if mode == "copied":
            cases["Beta"] = copy.deepcopy(a["cases"]["Beta"])
        if mode == "relabel":
            r["rows"] = copy.deepcopy(cases["Alpha"]["rows"])
            seal(r)
        if mode == "slice":
            r["capture"] = cases["Alpha"]["capture"]
            seal(r)
        if mode == "stale":
            cases["Beta"] = {"inherit": digest(a["cases"]["Beta"])}
        if mode == "policy":
            r["policy"] = "relaxed"
            seal(r)
        if mode == "illegal":
            cases["Reject"].update(outcome="execute", issued=True)
            seal(cases["Reject"])
        if mode == "inherit":
            cases["Keep"] = {"inherit": digest(a["cases"]["Keep"])}
        if mode == "weak":
            r["contract"] = digest(dict(p["cases"]["Beta"], budget=100))
            seal(r)
        yield mode, {"illegal": "Reject", "inherit": None}.get(mode, "Beta"), (p, a, b)



def physical(directory, p, a, b, *, omit=None, defect=None, modules=None, assets=None):
    """Build independent archive/RECORD fixtures and rebind every receipt to its real side."""
    import base64
    import hashlib
    from pathlib import Path
    from zipfile import ZipFile
    from tools.t08_dependencies import build_inventory

    def sha(data):
        return hashlib.sha256(data).hexdigest()

    def record_row(key, data):
        value = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        return f"{key},sha256={value},{len(data)}\n"

    pairs = {}
    for name, side in (("before", a), ("after", b)):
        bad = defect if name == "after" or (defect or "").startswith("both_") else None
        root = Path(directory)/name
        root.mkdir()
        source, wheel = root/"source.zip", root/"cascade_llm_runtime-1.0-py3-none-any.whl"
        pairs.update({name+"_source": source, name+"_wheel": wheel})
        data = {"tools/__init__.py": b"", "layer_streaming/__init__.py": b"",
                "tools/panel.txt": b"data", "layer_streaming/kernel.h": b"/* source only */"}
        data.update({k: ("# "+v+"\n").encode() for k, v in side["build"]["files"].items()})
        if modules:
            data.update(modules[name == "after"])
        text = {"both_direct":"from layer_streaming.bridge import prepare",
                "both_relative":"from . import bridge",
                "both_sub":"import tools.bridge as helper",
                "both_optional":"try:\n    import tools.optional\nexcept ImportError:\n    pass"}
        if bad in text:
            data["tools/reader.py"] = text[bad].encode()
        inventory = {k: sha(v) for k, v in data.items()}
        if omit and name in omit[0]:
            del inventory[omit[1]]
        files = dict(data)
        if assets:
            files.update(assets[name == "after"])
        files["deployment/docker/versions.env"] = b"CASCADE_VERSION=1.0\n"
        files["pyproject.toml"] = (
            b'[project]\nname="cascade-llm-runtime"\n[project.scripts]\ncascade="layer_streaming:main"\n'
            b'[tool.setuptools.packages.find]\ninclude=["layer_streaming*", "tools*"]\n'
            b'[tool.setuptools.package-data]\ntools=["panel.txt"]\n')
        if bad == "rules":
            files["pyproject.toml"] = files["pyproject.toml"].replace(b'"tools*"', b'"other*"')
        if bad == "both_listed":
            files["SOURCE_SHA256SUMS"] = b"a"*64+b"  layer_streaming/missing.h\n"
        if bad == "version_comment":
            files["deployment/docker/versions.env"] += b"# packaging instructions\n"
        if bad == "source_alias":
            files["tools/./panel.txt"] = data["tools/panel.txt"]
        if bad == "source_changed":
            files["tools/panel.txt"] = b"stale"
        with ZipFile(source,"w") as z:
            for key, raw in files.items():
                z.writestr(key,raw)
        dist = "cascade_llm_runtime-1.0.dist-info/"
        payload = {k:v for k,v in data.items() if k.startswith(("tools/","layer_streaming/"))
                   and k.endswith((".py",".txt"))}
        if bad == "missing_data":
            del payload["tools/panel.txt"]
        if bad == "missing_module":
            del payload["layer_streaming/__init__.py"]
        if bad == "wheel_alias":
            payload["tools/../tools/panel.txt"] = data["tools/panel.txt"]
        payload[dist+"METADATA"] = b"Name: cascade-llm-runtime\nVersion: 1.0\n"
        payload[dist+"WHEEL"] = b"Root-Is-Purelib: true\nTag: py3-none-any\n"
        payload[dist+"entry_points.txt"] = b"[console_scripts]\ncascade = layer_streaming:main\n"
        record = dist+"RECORD"
        rows = [record_row(key,val) for key,val in payload.items()] + [record+",,\n"]
        if bad == "record_duplicate":
            rows[1] = rows[0]
        if bad == "record_missing":
            rows.pop(0)
        if bad == "record_hash":
            rows[0] = rows[0].replace("sha256=", "sha256=wrong")
        payload[record] = "".join(rows).encode()
        with ZipFile(wheel,"w") as z:
            for key, raw in payload.items():
                z.writestr(key,raw)
        if bad == "damaged_wheel":
            wheel.write_bytes(wheel.read_bytes()[:-32])
        build = side["build"]
        build.update(files=inventory, wheel=sha(wheel.read_bytes()), source=sha(source.read_bytes()))
        if not bad and not omit:
            extra = tuple(k for k in data if not k.startswith(("tools/", "layer_streaming/")))
            expected = build_inventory(source, wheel, extra=extra)
            assert expected == {k:build[k] for k in ("files","wheel","source")}
        for key, receipt in side["cases"].items():
            if set(receipt) == {"inherit"}:
                receipt["inherit"] = digest(a["cases"][key])
            else:
                receipt.update(build=digest(build), contract=digest(p["cases"][key]))
                seal(receipt)
    p["baseline"] = digest(a["build"])
    return pairs


def checked(*args, **mutations):
    from tempfile import TemporaryDirectory
    inputs = copy.deepcopy(args)
    with TemporaryDirectory() as root:
        archives = physical(root, *inputs, **mutations)
        return compare(*inputs, **archives)


class TestChangeGate(unittest.TestCase):

    def _inherit(self, roots, old, new, changed, *, phase="admission", assets=None, entry="public"):
        """Only Keep asks for reuse. Beta is a fresh measured control on the same report."""
        p, a, b = fixture()
        b["build"]["files"] = a["build"]["files"].copy()
        contract = p["cases"]["Keep"]
        contract.update(dependencies=roots)
        contract["identity"].update(phase=phase, entry=entry)
        a["cases"]["Keep"]["identity"] = contract["identity"].copy()
        b["cases"]["Keep"] = dict(inherit=digest(a["cases"]["Keep"]))
        result = checked(p, a, b, modules=(old, new), assets=assets)
        self.assertTrue(all(s["verified"] for s in result["inventory"].values()))
        case = result["cases"]["Keep"]
        self.assertTrue(case["inherited"])
        self.assertEqual(case["inheritance_accepted"], not changed)
        self.assertEqual(case["changed"], sorted(changed))
        self.assertEqual(case["state"], "missing" if changed else "kept")
        self.assertEqual(result["passed"], not changed)
        self.assertEqual(result["blocked"], {"keep": ["Keep"]} if changed else {})
        self.assertEqual(result["cases"]["Beta"]["state"], "kept")
        self.assertFalse(result["cases"]["Beta"]["inheritance_accepted"])

    def test_admission_four_controls(self):
        directory = "layer_streaming/attention/paged/"
        entry = directory+"native_flash_sdpa_b4_short.py"
        helper = directory+"native_flash_sdpa_b2_pack.py"
        old = {entry: b"from .native_flash_sdpa_b2_pack import MAX_VISIBLE\n",
               helper: b"MAX_VISIBLE = 64\n"}
        new = dict(old, **{helper: b"MAX_VISIBLE = 63\n"})
        self._inherit([entry], old, new, [helper])
        self._inherit([entry, helper], old, new, [helper])
        self._inherit([entry], old, new, [helper], phase="execution")
        self._inherit([entry], old, old, [])

    def test_physical_roots_follow_packages_relative_imports_and_optional_changes(self):
        entry = "layer_streaming/slot/entry.py"
        parent = "layer_streaming/slot/__init__.py"
        child = "layer_streaming/allocator.py"
        controls = "tools/control.py"
        leaf = "layer_streaming/limits.py"
        peer = "layer_streaming/unrelated.py"
        old = {entry: b"from ..allocator import check\n", parent: b"from tools import control\n",
               child: b"from . import limits\ndef check(): return limits.allow\n",
               controls: b"allow = True\n", leaf: b"allow = True\n", peer: b""}
        for key in (parent, child, leaf, controls, peer):
            with self.subTest(key=key):
                new = dict(old, **{key: old[key]+b"allow = False\n"})
                self._inherit([entry], old, new, [] if key == peer else [key])
        # A module-valued identity can be an additional entry, not a replacement
        # for explicit dependencies. The root may also be outside both packages.
        new = dict(old, **{leaf: b"allow = False\n"})
        self._inherit([peer], old, new, [leaf], entry="layer_streaming.slot.entry:check")
        for side in (old, new):
            side["common.py"] = b"from layer_streaming.slot import entry"
        self._inherit(["common.py"], old, new, [leaf])
        optional = {entry: b"try:\n    from .. import limits\nexcept ImportError:\n    pass\n"}
        extra = dict(optional, **{leaf: old[leaf]})
        self._inherit([entry], optional, extra, [leaf])
        self._inherit([entry], extra, optional, [leaf])
        self._inherit([entry], extra, dict(optional, **{peer: old[leaf]}), [leaf])

    def test_resources_dynamic_selection_and_independent_cases(self):
        entry = "layer_streaming/ext/select.py"
        provider = "layer_streaming/ext/impl.py"
        peer = "tools/unrelated.py"
        for selection in (b"import importlib\nimportlib.import_module('.impl', __package__)",
                          b"from importlib import import_module as choose\nchoose(selected[name])",
                          b"import importlib\nlookup = importlib.import_module\ndef select(x): return lookup(x)\n",
                          b"import importlib\nresolve = getattr(importlib,'import_module')\n",
                          b"__import__('layer_streaming.ext.impl')"):
            with self.subTest(selection=selection):
                old = {entry: selection, provider: b"allow=True\n"}
                new = dict(old, **{provider: b"allow=False\n"})
                self._inherit([entry], old, new, [provider])
                self._inherit([entry], old, old, [])
                self._inherit(["common.py"], old, new, [])
        config = "config/rules.json"
        settings = ({config: b'{"allow":true}'}, {config: b'{"allow":false}'})
        old = {entry: b"from pathlib import Path\nrules = Path('config') / 'rules.json'\n",
               peer: b"pass\n"}
        self._inherit([entry], old, old, [config], assets=settings)
        self._inherit([peer], old, old, [], assets=settings)
        late = {entry: b"from pathlib import Path\nuse = Path.read_bytes\ndef read(key): return use(key)\n"}
        self._inherit([entry], late, late, [config], assets=settings)
        self._inherit([entry], old, old, [],
                      assets=({"docs/notes.md": b"old"}, {"docs/notes.md": b"new"}))
        import hashlib
        docs = tuple({"README.md": value, "SOURCE_SHA256SUMS":
                      hashlib.sha256(value).hexdigest().encode()+b"  README.md\n"}
                     for value in (b"old", b"new"))
        self._inherit([entry], late, late, [], assets=docs)
        used = {entry: b"document = open('SOURCE_SHA256SUMS')\n"}
        self._inherit([entry], used, used, ["SOURCE_SHA256SUMS"], assets=docs)
        data = "tools/panel.txt"
        old = {entry: b"from importlib.resources import files\nfiles('tools').joinpath('panel.txt')",
               data: b"yes"}
        self._inherit([entry], old, dict(old, **{data: b"no"}), [data])

    def test_inventory_is_proven_for_each_side_before_inheritance(self):
        p, a, b = fixture()
        p["cases"]["Alpha"]["dependencies"] = ["tools/t08_worker.py"]
        b["build"]["files"] = dict(a["build"]["files"])
        for side in (a, b):
            for path in ("tools/t08_worker.py", "tools/t08_controls.py", "layer_streaming/sub/api.py"):
                side["build"]["files"][path] = digest(path)
        b["cases"]["Alpha"] = dict(inherit=digest(a["cases"]["Alpha"]))
        self.assertTrue(checked(p, a, b)["passed"])
        for path in ("tools/t08_controls.py","layer_streaming/sub/api.py","layer_streaming/kernel.h","tools/panel.txt"):
            for omitted in (("before",),("after",),("before","after")):
                with self.subTest(path=path, omitted=omitted):
                    outcome = checked(p, a, b, omit=(omitted, path))
                    self.assertEqual(outcome["blocked"], {"alpha":["Alpha"]})
                    self.assertEqual(outcome["cases"]["Beta"]["state"], "kept")
                    self.assertEqual({k for k,v in outcome["inventory"].items() if not v["verified"]}, set(omitted))
        b["build"]["files"]["tools/t08_controls.py"] = digest("real change")
        outcome = checked(p, a, b)
        self.assertTrue(all(x["verified"] for x in outcome["inventory"].values()))
        self.assertEqual(outcome["cases"]["Alpha"]["changed"], ["tools/t08_controls.py"])
        self.assertEqual(outcome["blocked"], {"alpha":["Alpha"]})

    def test_inventory_reconciles_source_packaging_wheel_and_record(self):
        p, a, b = fixture()
        b["cases"]["Keep"] = dict(inherit=digest(a["cases"]["Keep"]))
        for defect in ("rules","source_alias","source_changed","missing_data","missing_module",
                       "wheel_alias","record_duplicate","record_missing","record_hash","damaged_wheel"):
            with self.subTest(defect=defect):
                result = checked(p, a, b, defect=defect)
                self.assertEqual(result["blocked"], {"keep":["Keep"]})
                self.assertTrue(result["inventory"]["before"]["verified"])
                self.assertFalse(result["inventory"]["after"]["verified"])
        self.assertTrue(checked(p, a, b)["passed"])

    def test_inventory_is_lazy_and_bound_to_receipt_digests(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        p, a, b = fixture()
        with patch("tools.t08_regression.inventory_proof", side_effect=AssertionError):
            self.assertTrue(compare(p, a, b)["passed"])
        b["cases"]["Keep"] = dict(inherit=digest(a["cases"]["Keep"]))
        self.assertEqual(compare(p, a, b)["blocked"], {"keep":["Keep"]})
        with TemporaryDirectory() as root:
            files = physical(root, p, a, b)
            self.assertTrue(compare(p, a, b, **files)["passed"])
            for key in files:
                with self.subTest(key=key):
                    options = dict(files)
                    del options[key]
                    self.assertEqual(compare(p, a, b, **options)["blocked"], {"keep":["Keep"]})
            target = files["before_source"]
            target.write_bytes(target.read_bytes()+b"trailing")
            self.assertEqual(compare(p, a, b, **files)["blocked"], {"keep":["Keep"]})

    def test_closed_inventory_checks_both_archives_through_cli(self):
        import hashlib
        import json
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tools.t08_regression import main
        for defect in ("both_direct","both_relative","both_sub","both_listed",
                       "both_optional","version_comment",None):
            with self.subTest(defect=defect), TemporaryDirectory() as directory:
                p, a, b = fixture()
                b["cases"]["Keep"] = dict(inherit=digest(a["cases"]["Keep"]))
                paths = physical(directory, p, a, b, defect=defect)
                target = Path(directory)/"decision.json"
                args = ["--output", str(target)]
                for field, obj in (("plan",p), ("before",a), ("after",b)):
                    file = Path(directory)/(field+".json")
                    file.write_bytes(json.dumps(obj).encode())
                    args += ["--"+field, str(file), "--"+field+"-sha256",
                             hashlib.sha256(file.read_bytes()).hexdigest()]
                for key, path in paths.items():
                    args += ["--"+key.replace("_","-"), str(path)]
                with redirect_stdout(StringIO()):
                    code = main(args)
                expected = defect in (None, "both_optional", "version_comment")
                verdict = json.loads(target.read_bytes())
                self.assertEqual(code, int(not expected))
                self.assertEqual(verdict["blocked"], {} if expected else {"keep":["Keep"]})
                self.assertEqual(verdict["cases"]["Alpha"]["state"], "kept")

    def test_named_controls(self):
        for name, target, inputs in controls():
            with self.subTest(name=name):
                result = checked(*inputs) if name in ("inherit", "stale") else compare(*inputs)
                self.assertEqual(result["passed"], target is None)
                if target:
                    self.assertIn(target, result["blocked"][target.lower()])
                if name == "equal_total":
                    self.assertEqual(result["cases"]["Alpha"]["state"], "fixed")
                    self.assertEqual(result["cases"]["Beta"]["state"], "regression")
                    self.assertEqual(result["cases"]["Beta"]["after"]["reasons"], ["element"])

    def test_no_tradeoff_or_silent_omission(self):
        p, a, b = fixture()
        lose(a["cases"]["Alpha"])
        lose(b["cases"]["Alpha"])
        lose(b["cases"]["Fresh"])
        result = compare(p, a, b)
        self.assertEqual(result["cases"]["Alpha"]["state"], "still_failed")
        self.assertEqual(result["cases"]["Fresh"]["state"], "new_failed")
        self.assertEqual(result["cases"]["Beta"]["delta"], dict(peak=0, elapsed_ns=1))
        self.assertFalse(result["passed"])
        del p["cases"]["Beta"]
        self.assertIn("Beta", compare(p, a, b)["unregistered"])

    def test_explicit_inheritance_rechecks_execution_and_scoring(self):
        # Hold the registered case and original signed receipt fixed. Change only
        # an indirect member in the second build, including addition/deletion.
        plan, a, b = fixture()
        name = "Alpha"
        plan["cases"] = {name: plan["cases"][name]}
        a["cases"] = {name: a["cases"][name]}
        shared = ("layer_streaming/kv/api.py", "layer_streaming/attention/paged/dispatcher.py",
                  "tools/serve_gloo_pp_cpu.py", "tools/practical_quality.py",
                  "tools/t08_regression.py", "tools/t08_l3_score.py")
        for path in shared:
            a["build"]["files"][path] = digest("old")
        plan["baseline"] = digest(a["build"])
        record = a["cases"][name]
        record["build"] = plan["baseline"]
        seal(record)
        b["cases"] = {name: {"inherit": digest(record)}}
        for path in (*shared, "layer_streaming/attention/paged/new_provider.py",
                     "tools/run_cpu_profile.py", "docs/review.md"):
            with self.subTest(path=path):
                b["build"]["files"] = dict(a["build"]["files"], **{path: digest("new")})
                verdict = checked(plan, a, b)
                safe = path in ("tools/run_cpu_profile.py", "docs/review.md")
                self.assertEqual(verdict["passed"], safe)
                self.assertEqual(verdict["cases"][name]["changed"], [] if safe else [path])
        b["build"]["files"] = dict(a["build"]["files"])
        del b["build"]["files"][shared[0]]
        self.assertFalse(checked(plan, a, b)["passed"])
        b["build"]["files"] = dict(a["build"]["files"])
        self.assertTrue(checked(plan, a, b)["passed"])
        # A fresh execution is needed to disambiguate two approved implementations.
        plan["cases"][name]["routes"].append("other")
        record["contract"] = digest(plan["cases"][name])
        seal(record)
        b["cases"][name] = {"inherit": digest(record)}
        self.assertFalse(checked(plan, a, b)["passed"])


    def test_transitive_inheritance_preserves_independent_and_fresh_cases(self):
        # Registration names entry points only. Keep is an independent admission
        # contract. The ordinary Beta execution must remain eligible for a replay.
        for path in ("tools/t08_controls.py", "tools/t06_gemm_proof.py",
                     "tools/t08_review.py", "tools/t08_archive.py",
                     "tools/t08_kv_receipts.py", "tools/t08_event_fields.py",
                     "tools/t08_reference.py", "tools/t08_timing_trace.py"):
            with self.subTest(helper=path):
                p, a, b = fixture()
                roots = ["tools/t08_worker.py", "tools/t08_score.py"]
                p["cases"]["Alpha"]["dependencies"] = roots
                a["build"]["files"].update({name: digest(name) for name in roots+[path]})
                b["build"]["files"] = dict(a["build"]["files"], **{path: digest("changed")})
                p["baseline"] = digest(a["build"])
                for side in (a, b):
                    for key, record in side["cases"].items():
                        record.update(build=digest(side["build"]), contract=digest(p["cases"][key]))
                        seal(record)
                b["cases"]["Keep"] = dict(inherit=digest(a["cases"]["Keep"]))
                self.assertTrue(checked(p, a, b)["passed"])  # fresh Alpha and Beta
                b["cases"]["Alpha"] = dict(inherit=digest(a["cases"]["Alpha"]))
                result = checked(p, a, b)
                self.assertFalse(result["passed"])
                self.assertEqual(result["blocked"], {"alpha": ["Alpha"]})
                self.assertEqual(result["cases"]["Alpha"]["changed"], [path])
                self.assertEqual(result["cases"]["Keep"]["state"], "kept")

    def test_callable_graph_and_unresolved_members(self):
        from tools.t08_dependencies import _closure, _edges, inheritance_changes
        from unittest.mock import patch
        roots = {"tools/t08_worker.py", "tools/t08_score.py"}
        reached, _ = _closure(roots, {}, {})
        self.assertTrue({"tools/t08_controls.py", "tools/t06_gemm_proof.py"} <= reached)
        text = ("from . import child\nfrom .left import f\n"
                "def review():\n    from tools.right import run\n"
                "    runpy.run_module('tools.late')\n")
        edges, opaque = _edges(text)
        self.assertEqual(edges, {"tools/"+s+".py" for s in ("child", "left", "right", "late")})
        self.assertFalse(opaque)
        self.assertTrue(_edges("importlib.import_module(registry[name])")[1])
        contract = fixture()[0]["cases"]["Keep"]
        start = "tools/start.py"
        child = "tools/resolver.py"
        leaf = "tools/provider.py"
        peer = "tools/other.py"
        contract["dependencies"] = [start]
        old = {s: digest(s) for s in (start, child, leaf, peer, "tools/__init__.py")}
        graph = {s: (v, set(), False) for s, v in old.items()}
        graph[start] = old[start], {child}, False
        graph[child] = old[child], {leaf}, False
        graph[leaf] = old[leaf], {start}, False
        def check(mapping):
            return inheritance_changes(contract, old, mapping)
        with patch("tools.t08_dependencies._inspect", side_effect=graph.get):
            self.assertEqual(check(old), [])
            both = {k:v for k,v in old.items() if k != leaf}
            self.assertEqual(inheritance_changes(contract, both, both), [leaf])
            other = dict(both, **{child:digest("another build without leaf")})
            self.assertEqual(inheritance_changes(contract, other, other), [])
            self.assertEqual(check(dict(old, **{peer: digest(2)})), [])
            self.assertEqual(check(dict(old, **{leaf: digest(2)})), [leaf])
            renamed = old.copy()
            renamed["tools/new.py"] = renamed.pop(leaf)
            self.assertEqual(check(renamed), ["tools/new.py", leaf])
            self.assertEqual(check(dict(old, **{"tools/late.py": digest(3)})), ["tools/late.py"])
            self.assertEqual(check(dict(old, **{"docs/note.md": digest(3)})), [])
            # The resolver target is now computed. Lack of source evidence or a
            # different reviewer source also invalidates an exclusion proof.
            for uncertain in ((old[child], set(), True), None, (digest(4), set(), False)):
                graph[child] = uncertain
                self.assertEqual(check(dict(old, **{peer: digest(2)})), [peer])

    def test_environment_drift(self):
        p, a, b = fixture()
        b["build"]["environment"] = digest("different")
        self.assertIn("environment changed", compare(p, a, b)["cases"]["Alpha"]["issues"])

    def test_inconsistent_row_evidence(self):
        for change in (dict(top5_hits=4), dict(candidate=2),
                       dict(first_outside=63, outside=2), dict(first_outside64=63, outside64=2)):
            p, a, b = fixture()
            r = b["cases"]["Beta"]
            r["rows"][0].update(candidate_sha256=digest("tail"), bitwise=False, max_abs=.0625, **change)
            seal(r)
            self.assertEqual(compare(p, a, b)["cases"]["Beta"]["state"], "missing")

    def test_signed_zero(self):
        p, a, b = fixture()
        r = b["cases"]["Beta"]
        r["rows"][0].update(candidate_sha256=digest("signed"), bitwise=False, cosine=.9999999999999998)
        seal(r)
        self.assertTrue(compare(p, a, b)["passed"])

    def test_exact_and_consistency(self):
        p, a, b = fixture()
        c = p["cases"]["Beta"]
        c["exact"] = True
        for side in a, b:
            r = side["cases"]["Beta"]
            r["contract"] = digest(c)
            seal(r)
        r["rows"][0].update(candidate_sha256=digest("other"), max_abs=.01, bitwise=False)
        seal(r)
        self.assertEqual(compare(p, a, b)["cases"]["Beta"]["after"]["reasons"], ["non_exact"])
        r["rows"][0]["hf"] = 4
        seal(r)
        self.assertEqual(compare(p, a, b)["cases"]["Beta"]["state"], "missing")


if __name__ == "__main__":
    unittest.main()

