"""Inert controller tests. No permit, worker, model or approved selection."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from tools import t08_campaign as campaign, t08_select as select
from tools.t07_selection import digest
from tools.t08_plan import budget_policy, controls
from tools.t08_review import claim_session


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class BudgetTests(TestCase):
    def test_same_effective_limits_only(self):
        p = dict(layer_counts=[3, 1, 2], arm="B", fusions=[], depth=0)
        base = budget_policy(p)
        options = controls("B", [], 0, 0, 512)
        for k in base["ranks"][0]:
            explicit = [{}, {k: options.get(k, 123)}, {}]
            same = dict(p, workspace_mib=512, rank_options=explicit)
            if k != "gpu_free_bytes":
                self.assertEqual(budget_policy(same), base)
            explicit[1][k] += 1
            self.assertNotEqual(budget_policy(same), base)
            for value in (None, False, 1.0, -1):
                explicit[1][k] = value
                with self.subTest(k=k, v=value), self.assertRaises(ValueError):
                    budget_policy(same)
        for x in (0, False, None, 512.0):
            with self.assertRaises(ValueError):
                budget_policy(dict(p, workspace_mib=x))
        self.assertNotEqual(budget_policy(dict(p, workspace_mib=513)), base)
        self.assertEqual(budget_policy(dict(p, arm="D", fusions=["qkv"], depth=2)), base)


class SessionTests(TestCase):
    def test_service_expectation_is_taken_from_separate_ordinary_delivery(self):
        from tools.t08_archive import _service_expected
        role = "free-ordinary"
        actor = "single"
        case = dict(requests=[dict(id="owner", forced_ids=[0, 0])])
        job = dict(case=case, actor=actor, role=role, mode="cpu")
        statement = dict(candidate_tokens=[2, 1, 4], stop="finished")
        receipt = dict(deliveries=dict(owner=statement), passed=True, practical=True,
                       service=dict(status="PASS", eligible=True))
        report = dict(pairs={role: {"hf_single": receipt}})
        with TemporaryDirectory() as d:
            root = Path(d)
            actual = dict(id=1, status="finished", tokens=[2, 1, 4])
            path = root/actor/role/"run"/"result.json"
            write(path, dict(requests=[actual]))
            self.assertEqual(_service_expected(root,[job],report,actor), [[2,1,4]])
            for patchrow in (dict(id=True), dict(tokens=[2, True, 4]), dict(status="cancelled")):
                write(path, dict(requests=[dict(actual, **patchrow)]))
                with self.assertRaises(ValueError):
                    _service_expected(root,[job],report,actor)
            write(path, dict(requests=[actual]))
            receipt["service"]["status"] = "REVIEW"
            with self.assertRaises(ValueError):
                _service_expected(root,[job],report,actor)

    def test_export_rechecks_exact_written_bytes(self):
        from tools import t08_preflight
        from zipfile import ZipFile
        with TemporaryDirectory() as d:
            root = Path(d)
            header = dict(summary=dict(qualification=False))
            source = root/"summary.json"
            write(source,header["summary"])
            dest = root/"valid.zip"
            campaign.export_verified(root,dest,header,{})
            with ZipFile(dest) as archive:
                self.assertEqual(archive.read(source.name), source.read_bytes())
            broken = root/"broken.zip"
            with patch.object(t08_preflight,"check_export",side_effect=lambda *a:write(source,{})):
                with self.assertRaisesRegex(ValueError, "changed export bytes"):
                    campaign.export_verified(root,broken,header,{})
            self.assertEqual(set(root.iterdir()), {source,dest})

    def test_invalid_protocol_constants_and_duplicate_keys(self):
        with TemporaryDirectory() as d:
            source = Path(d)/"summary.json"
            for payload in ('{"a":1,"a":2}', '[1e999]', '[NaN]', '[-Infinity]', '[Infinity]'):
                source.write_text(payload)
                with self.subTest(payload=payload), self.assertRaises(ValueError):
                    campaign.load(source)
            source.write_text('[1.0, 0, false]')
            self.assertEqual(list(map(type, campaign.load(source))), [float, int, bool])

    def test_unique_across_scenes_and_roles(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            seen = set()
            for a, mode, actor in (("first", "cpu", "single"), ("second", "pipeline", "hf"),
                                   ("third", "pipeline", "service")):
                path = root / a
                job = dict(mode=mode, actor=actor, work={})
                source = (path if mode == "cpu" else path/"session")/"job.json"
                write(source, dict(session=a))
                self.assertEqual(claim_session(path, job, seen), a)
                for uid in ("first", "", False):
                    write(source, dict(session=uid))
                    with self.assertRaises(ValueError):
                        claim_session(path, job, seen)
            job = dict(mode="cpu", actor="hf", work={})
            self.assertIsNone(claim_session(root/"hf", job, seen))
            with self.assertRaises(ValueError):
                claim_session(root/"first", job, seen)


class Adjudication(TestCase):
    """Synthetic phase changes behind real dependency, resume and prefix logic."""
    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        self.root = Path(ctx.enter_context(TemporaryDirectory()))
        self.args = SimpleNamespace(out=self.root/"current", approval="offline", action="run",
                                    checkpoint=self.root, permit=None, stop_after=None,
                                    review_loss=False, interrupt_after_actor=None)
        self.args.out.mkdir()
        self.grant = dict(devices=[], ranks=[], node=None, authorization=None, scope="CPU_TEST_ONLY")
        self.install = dict(version="v", wheel="fixture")
        self.profile = dict(arm="D", fusions=[], depth=2, layer_counts=[3], model="one", scope="diagnostic",
                            cases=[dict(case_id=k, requests=[]) for k in ("p128", "long")],
                            archive="shortlist", device="cpu", performance=True, timing_case="long")
        self.manifest = dict(files={})
        write(self.args.out/"manifest.json", self.manifest)
        self.ident = dict(campaign.identity(self.profile, self.manifest, self.grant, self.install),
                          registry=self.args.approval)
        self.sources = {}
        for depth in (0, 2):
            for arm in "ABCD":
                runs = self.sources[arm, (), depth] = {}
                for model in ("one", "other"):
                    path = self.root / (arm + str(depth) + model)
                    src = dict(self.profile, model=model, arm=arm, depth=depth)
                    write(path/"profile.json", src)
                    runs[model] = dict(out=str(path), pin=digest(src))
        self.sources["D", ("qkv",), 2] = self.sources["D", (), 2]
        self.records = {}
        for arm in "ABCD":
            self.records[arm] = dict(against=dict(arm=arm, fusions=[]),
                                     dependencies={k: digest(self.records[k]) for k in select.peers(arm, ())})
        self.panel = [[dict(actor=a, role=r, installation=self.install, scene=c["case_id"], case=c)
                       for a, r in (("hf", "teacher-ordinary"), ("single", "teacher-ordinary"),
                                    ("single", "free-ordinary"))] for c in self.profile["cases"]]
        self.mode = {}
        self.called = []
        self.changed = False
        self.trigger = None
        self.services = 0
        self.started = []
        self.passing = True
        self.loss = False
        self.verified = 0

        def raw(args, item, model):
            p = select.load(Path(item["out"])/"profile.json")
            arm = p["arm"]
            self.called.append((arm, model, p["depth"]))
            outcome = self.mode.get((arm, model))
            if outcome == "missing":
                raise FileNotFoundError("unreviewed control")
            record = deepcopy(self.records[arm])
            if outcome == "loss":
                record.update(loss=digest([arm, model]))
            data = dict(devices=digest(dict(devices=[], ranks=[], node=None, auth=None)),
                        **{k:self.ident[k] for k in ("version", "wheel", "precision", "environment")})
            return data, select.study_shape(p, self.ident, self.manifest), record, {}, p["cases"][0]

        def launch(args, job, folder, grant):
            self.started.append(job["scene"])
            write(folder/"probe.json", dict(actor=job["actor"]))
            if self.trigger == "actor":
                self.changed = True

        def replay(target, jobs, profile, *, run=None, before_service=None, **kw):
            if self.trigger == "replay":
                self.changed = True
            if run and jobs[0]["scene"] == "long" and not self.loss:
                before_service()
                self.services += 1
                if self.trigger == "service":
                    self.mode["B", "one"] = "missing"
            return dict(passed=not self.loss, qualification=False)

        def verify(*args):
            self.verified += 1
            if self.changed:
                raise ValueError("fixture drift")

        load = select.load
        ctx.enter_context(patch.object(select, "load", lambda p: self.grant if p is None else load(p)))
        ctx.enter_context(patch.object(select, "registered", return_value=self.sources))
        ctx.enter_context(patch.object(select, "raw", raw))
        ctx.enter_context(patch.object(select, "paired", lambda *a: {"paired": self.passing}))
        ctx.enter_context(patch.object(campaign, "lease", return_value=self.grant))
        ctx.enter_context(patch.object(campaign, "launch", launch))
        ctx.enter_context(patch.object(campaign, "software", return_value=self.install))
        ctx.enter_context(patch("tools.t08_model.verify", verify))
        ctx.enter_context(patch("tools.t08_actors.read", return_value=({}, {})))
        ctx.enter_context(patch("tools.t08_review.replay", replay))
        ctx.enter_context(patch("tools.t08_review.shortlist_report"))

    def run_panel(self):
        return campaign.resume(self.args, self.profile, self.manifest, self.grant, self.ident, self.panel)

    def test_veto_is_not_a_loss_and_reentry_rechecks(self):
        for mode, expected in (("missing", "needs_evidence"), ("loss", "blocked_by_dependency")):
            self.mode["B", "one"] = mode
            with self.assertRaises(select.DependencyError) as result:
                self.run_panel()
            r = result.exception.receipt
            self.assertEqual((r["status"], r["launch_calls"]), (expected, 0))
            self.assertEqual([e["arm"] for e in r["path"]], ["D","B"])
            self.assertEqual(list(self.args.out.iterdir()), [self.args.out/"manifest.json"])
        self.assertFalse(self.started)
        self.mode.clear()
        self.args.stop_after = 1
        self.run_panel()
        self.started.clear()
        self.args.stop_after = None
        self.records["C"]["new_evidence"] = 1
        with self.assertRaises(select.DependencyError) as result:
            self.run_panel()
        self.assertEqual(result.exception.receipt["launch_calls"], 0)
        self.assertFalse(self.started)
        self.records["C"].pop("new_evidence")
        self.run_panel()
        self.assertEqual(self.started, ["long"]*3)
        self.assertEqual(self.services, 1)
        self.assertTrue((self.args.out/"summary.json").exists())

    def test_fusion_depends_on_unfused_controls_at_same_depth(self):
        self.profile["fusions"] = ["qkv"]
        self.mode["B","one"] = "loss"
        with self.assertRaises(select.DependencyError) as result:
            self.run_panel()
        self.assertEqual([x["arm"] for x in result.exception.receipt["path"]], ["D","D","B"])
        self.assertFalse(result.exception.receipt["path"][1]["fusions"])
        self.mode.clear()
        self.called.clear()
        verified = select.dependencies(self.args, self.profile, self.ident, self.grant)
        self.assertEqual(list(verified), ["D"])
        self.assertEqual(self.called, [(a, "one", 2) for a in "ABCD"])

    def test_marker_alone_does_not_prove_sibling_loss(self):
        item = self.sources["D", (), 2]["other"]
        write(Path(item["out"])/"numerical-loss.json", dict(unreviewed=True))
        self.mode["D","other"] = "missing"
        with self.assertRaises(select.DependencyError):
            self.run_panel()
        self.assertFalse((self.args.out/"paired-stop.json").exists())
        self.mode["D","other"] = "loss"
        root = Path(item["out"])
        attempt = root/"attempt-lost"
        write(attempt/"report.json", dict(passed=False))
        write(root/"numerical-loss.json", dict(attempt=attempt.name, files=campaign.members(root, attempt)))
        with self.assertRaisesRegex(ValueError, "other family lost"):
            self.run_panel()
        self.assertTrue((self.args.out/"paired-stop.json").is_file())
        self.assertFalse(self.started)
        self.args.action, self.args.review_loss = "review", True
        self.assertEqual(self.run_panel()["skipped"]["proof"], digest(["D","other"]))
        self.changed = True
        with self.assertRaisesRegex(ValueError, "fixture drift"):
            self.run_panel()

    def test_sibling_members_still_bound_after_terminal_checks(self):
        root = Path(self.sources["D", (), 2]["other"]["out"])
        attempt = root/"attempt-rejected"
        report = attempt/"report.json"
        write(report, dict(passed=False))
        write(root/"numerical-loss.json", dict(attempt=attempt.name, files=campaign.members(root, attempt)))
        self.mode["D","other"] = "loss"
        original = campaign._installation
        def late(*args):
            report.write_bytes(report.read_bytes()+b" ")
            return original(*args)
        with patch.object(campaign, "_installation", late), self.assertRaisesRegex(
                select.DependencyError, "changed comparison member") as raised:
            self.run_panel()
        self.assertFalse(self.started)
        self.assertEqual(raised.exception.receipt["status"], "needs_evidence")
        self.assertFalse((self.args.out/"paired-stop.json").exists())

    def test_panel_rechecks_first_record_before_and_after_adjudication(self):
        item = self.sources["D", (), 2]["other"]
        other = self.sources["D", (), 2]["one"]
        marker = Path(item["out"])/"comparison-loss.json"
        source = select.raw
        def late(*args):
            write(marker, dict(controls=[]))
        def read(args, entry, name):
            if name == "one":
                late()
            return source(args, entry, name)
        registry = {("D", (), 2): {"other": item, "one": other}}
        with patch.object(select, "registry_entries", return_value=registry), \
                patch.object(select, "MODELS", ("other", "one")):
            with patch.object(select, "raw", read), patch.object(select, "decide") as boundary, \
                    self.assertRaisesRegex(ValueError, "changed comparison evidence"):
                select.freeze(self.args)
            boundary.assert_not_called()
            write(marker, dict(controls=["old"]))
            with patch.object(select, "decide", late), self.assertRaisesRegex(
                    ValueError, "changed comparison evidence"):
                select.freeze(self.args)

    def test_dependency_loss_in_other_family_is_not_sibling_stop(self):
        item = self.sources["B", (), 2]["other"]
        write(Path(item["out"])/"comparison-loss.json", {})
        self.mode["B","other"] = "loss"
        with self.assertRaises(select.DependencyError) as result:
            self.run_panel()
        self.assertEqual(result.exception.receipt["status"], "blocked_by_dependency")
        self.assertFalse(self.started)
        self.assertFalse((self.args.out/"paired-stop.json").exists())

    def test_terminal_dependent_cannot_hide_a_failed_prerequisite(self):
        panel = {}
        for depth in (0, 2):
            for arm in "ABCD":
                panel[arm, (), depth] = {
                    model: (dict(against=dict(arm=arm, fusions=[]), loss=digest([arm, model]),
                                 seals=[], costs=[]), None, None) for model in select.MODELS
                }
        with patch.object(select, "choose", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "failed comparison baseline"):
                select.decide(panel, dict.fromkeys(select.MODELS, {}), {}, "offline")
            panel["A", (), 0][select.MODELS[0]][0]["rates"] = [1., 1., 1.]
            with self.assertRaisesRegex(ValueError, "timed or ambiguous"):
                select.decide(panel, dict.fromkeys(select.MODELS, {}), {}, "offline")

    def test_after_service_drift_cannot_seal(self):
        self.trigger = "service"
        with self.assertRaises(select.DependencyError) as result:
            self.run_panel()
        self.assertEqual(result.exception.receipt["launch_calls"], len(self.started)+1)
        self.assertEqual(self.services, 1)
        self.assertTrue((self.args.out/"000000.certificate.json").exists())
        self.assertFalse((self.args.out/"000001.certificate.json").exists())
        self.assertFalse((self.args.out/"summary.json").exists())

    def test_final_identity_applies_to_true_loss_and_review(self):
        self.loss = True
        for self.trigger in ("actor","replay"):
            self.changed = False
            with self.assertRaisesRegex(ValueError, "fixture drift"):
                self.run_panel()
            self.assertFalse((self.args.out/"numerical-loss.json").exists())
        self.trigger, self.changed = None, False
        with self.assertRaisesRegex(ValueError, "numerical loss recorded"):
            self.run_panel()
        self.args.action, self.args.review_loss = "review", True
        self.assertEqual(self.run_panel()["case"], "p128")
        self.changed = True
        with self.assertRaisesRegex(ValueError, "fixture drift"):
            self.run_panel()

    def test_false_is_not_integer_zero_in_recovered_summary(self):
        self.run_panel()
        summary = self.args.out/"summary.json"
        write(summary, dict(select.load(summary), qualification=0))
        with self.assertRaisesRegex(ValueError, "summary"):
            self.run_panel()
        self.assertEqual(self.services, 1)
