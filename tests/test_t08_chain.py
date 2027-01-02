"""Hand-calculated, padded-free witness. Only the evidence is mutated."""
import copy
import unittest

from tools.t08_chain import audit, causal


def fixture():
    cfg = dict(checkpoint="local", chunk=1, width=1, pages=2, requests=[
        dict(prompt_tokens=[0], sampling={"max_new_tokens": 1}, eos_token_ids=[])])
    limits = dict(page_count=2, page_size=2, max_active=1, max_batch_size=1, prefill_chunk_tokens=1)
    entry = dict(profile="cpu_dense_reference", checkpoint="local", checkpoint_sha256="a"*64, limits=limits)
    identity = dict(profile=entry["profile"], device="cpu", model_type="test", configured_limits=limits,
                    checkpoint_sha256=entry["checkpoint_sha256"], kv=dict(page_size=2, page_count=2))
    engine = "reference_paged_exact"
    route = dict(engine=engine, workload="full_prefill", execution_path="paged_dispatcher",
                 fallback_reason=None, status="completed")
    summary = dict(total_calls=1, legacy_fallback_calls=0, failed_calls=0, pending_calls=0,
                   unresolved_error_calls=0, fallback_calls=0, executions=[dict(route, count=1)])
    observed = dict(identity=identity, observation=dict(actual_attention=summary, ready=True),
                    results=[dict(request_id=1, status="finished", finish_reason="length", token_ids=[1])])
    meta = dict(vocab_size=2, hidden_size=2, intermediate_size=2, num_attention_heads=1,
                num_key_value_heads=1, num_hidden_layers=1, rope_theta=10000, model_type="test")
    start = dict(r=1, g=9, v=0, n=0, layers=[0], pending=None, pages=[])
    end = dict(start, v=1, n=1, layers=[1], pages=[[0, 3, 1]])
    events = [dict(op="submit", r=1, tokens=[0], k=1),
              dict(op="work", ids=[1], phase="prefill", n=[1], starts=[0], states=[start],
                   gen=[[9, 0]], positions=[[0]], tokens=[[0]], kv=[["cpu", i, 16, 0] for i in (1, 2)])]
    tensors = {n: dict(dtype="BF16", shape=[2, 2]) for n in ("model.embed_tokens.weight", "lm_head.weight")}
    row = [1., 2.]
    for i, label in enumerate(("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
                                "mlp.gate", "mlp.up", "mlp.down")):
        name = "model.layers.0."+label+"_proj.weight"
        tensors[name] = dict(file="piece", dtype="BF16", shape=[2, 2], data_offsets=[i*8, i*8+8],
                             sha=str(i)*64, sample=[1., 0.])
        events.append(dict(op="linear", name=name, layer=0, shape=[2, 2], rows=[1],
                           dtype="torch.bfloat16", digest=str(i)*64, x=[[row]], y=[[row]],
                           ptr=["cpu", 3, 56, i*8]))
        if label == "self_attn.v":
            arr = [[[row]]]
            events.extend([
                dict(op="commit", state=end), dict(op="write", states=[end], k=arr, v=arr, l=0, rotary=False),
                dict(op="dispatch", route=dict(supported=True, selected=engine, requested=engine,
                     attention_backend=engine, fallback_reason=None, workload="full_prefill"), output=[[row]]),
                dict(op="route", **route), dict(op="read", l=0, phase="prefill", groups=1, window=None,
                     states=[end], pos=[[0]], q=arr, o=arr, history=[[[[row]], [[row]]]])])
    events.extend([dict(op="logits", rows=[[row]]), dict(op="done", pos=[[0]], tokens=[[0]], selected=[0]),
                   dict(op="release", state=dict(end, pages=[])), dict(op="emit", out=[[1, 1]], candidates=[[1, [1]]])])
    return cfg, dict(config=meta, tensors=tensors, shards={"piece": "x"}, path="local"), events, copy.deepcopy(observed), observed, entry


class Audit(unittest.TestCase):
    def test_inclusive_causal_gqa(self):
        q = [[0], [0]]
        v = [[[2]], [[6]], [[9999]]]
        self.assertEqual(causal(q, v, v, 0, 2), [2, 2])
        self.assertEqual(causal(q, v, v, 1, 2), [4, 4])

    def test_same_wire_different_computation(self):
        self.assertEqual(audit(*fixture())["attention_elements"], 2)
        for kind, bad in [("linear", {"digest": "f"*64}), ("work", {"phase": "decode"}),
                          ("work", {"positions": [[1]]}), ("read", {"history": [None]}),
                          ("write", {"l": 1}), ("emit", {"out": [[1, None]]}),
                          ("route", {"engine": "claimed"}), ("done", {"selected": [1]})]:
            args = fixture()
            next(x for x in args[2] if x["op"] == kind).update(bad)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                audit(*args)
        for i in range(len(fixture()[2])):
            args = fixture()
            missing = args[2].pop(i)["op"]
            with self.subTest(missing=missing), self.assertRaises((KeyError, ValueError)):
                audit(*args)


class Portable(unittest.TestCase):
    """Tiny, non-executable transport records. No process, model or hardware."""

    def setUp(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tests.test_r1_rank_lease import topology
        from tools import t08_archive as audit_api
        from tools.t08_campaign import identity
        from tools.t08_l3 import save
        from tools.t07_selection import digest as pin
        from tools.practical_launch import digest
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base = Path(d.name).resolve()
        self.work = self.base / "work"
        self.work.mkdir()
        self.media = self.base / "registration"
        self.media.mkdir()
        script = self.media / "quality8.py"
        script.write_text("# inert fixture")
        p = self.media / "panel.json"
        question = dict(id="basic", turns=["cue"], target="word", kind="instruction")
        panel = dict(schema="cascade.t08.l3.panel.v1", split="public", seeds=[7], max_new_tokens=3,
                     page_size=16, prefill_chunk_tokens=5, top_k=3, temperature=0.75, items=[question])
        save(p,panel)
        row = dict(key="basic", prompt=[1,3], labels=[7,5,2], task="instruction", expected="word", limit=3)
        case = audit_api.quality_case(row,panel["page_size"],panel["prefill_chunk_tokens"])
        cfg = dict(vocab_size=23,num_hidden_layers=1,eos_token_id=2)
        topo = topology(1)
        topo["devices"] = topo["devices"][1:]
        roles = ["teacher-ordinary","free-ordinary"]
        profile = dict(schema="cascade.t08.study.v1",model="stub",device="cuda",scope="diagnostic",
                       layer_counts=[1],topology=topo,joint=False,max_inflight=1,arm="A",depth=0,
                       fusions=[],roles=roles,cases=[case])
        template = pin("message")
        meta = {"tokenizer.json":dict(bytes=4,sha256=pin("data"))}
        manifest = dict(config=cfg,generation_config=None,files=meta,tokenizer=dict(
            mode="local",template_sha256=template,external_templates=[]))
        lock = dict(files=meta,name="local")
        lock_path = self.media/"model-pins.json"
        save(lock_path,{"stub":lock})
        version = [pin(k)[:40] for k in ("synthetic source","synthetic tree")]
        wh = "cascade_llm_runtime-0.1.0-py3-none-any.whl"
        release = self.media/"release.json"
        save(release,dict(src=version,wheel=wh,files={wh:dict(sha256=pin("wheel")),
             lock_path.name:dict(sha256=digest(lock_path),bytes=lock_path.stat().st_size)}))
        common = dict(version=version,wheel=pin("wheel"),release=digest(release),software=dict(scope="test",python="test"))
        proof = dict(common,model_lock=pin(lock),checkpoint="/fixture/local")
        ids = [2]+row["prompt"]+row["labels"]
        self.binding = dict(kit=proof,profile=pin(profile),model=pin(manifest),reader=audit_api.quality_reader(),
                            script=digest(script),panel=digest(p),schema=audit_api.QUALITY,qualification=False,
                            quality_decision=None,encoded=[row],item=row,template=template,eos=[2],
                            tokenizer=dict(tokenizer="inert",size=23,vocab_sha256=pin("ids"),
                                           tokens=len(ids),ids_sha256=pin(ids)))
        installation = dict(common,python="test",isolated=True)
        jobs = [dict(actor=actor,role=role,installation=copy.deepcopy(installation),case=case,
                     model="stub",scene=case["case_id"],mode="pipeline",work=dict(checkpoint=proof["checkpoint"]),
                     inputs=dict(case=pin(case),manifest=pin(manifest),profile=pin(profile)))
                for actor,role in [("hf",roles[0]),("single",roles[0]),("single",roles[1])]]
        ident = identity(profile,manifest,{},installation)
        self.headers = dict(profile=profile,manifest=manifest,plan=[jobs],ident=ident)
        self.kwargs = audit_api.quality_sources(script,p,digest(p),release,digest(release),lock_path)

    def test_cross_release_and_late_role(self):
        from tools.t08_archive import check_registration
        from tools.t08_campaign import identity
        from tools.t07_selection import digest
        check_registration(self.binding,**self.headers,**self.kwargs)
        for changed in ("wheel","release","version","software"):
            headers = copy.deepcopy(self.headers)
            jobs, = headers["plan"]
            for job in jobs:
                job["installation"][changed] = (["a"*40,"b"*40] if changed=="version" else digest("foreign"))
            headers["ident"] = identity(headers["profile"],headers["manifest"],{},jobs[0]["installation"])
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError,"role installation"):
                check_registration(self.binding,**headers,**self.kwargs)
        for changed in ("release","wheel","version","software"):
            headers = copy.deepcopy(self.headers)
            headers["plan"][0][-1]["installation"].pop(changed)
            with self.subTest(missing=changed), self.assertRaisesRegex(ValueError,"role installation"):
                check_registration(self.binding,**headers,**self.kwargs)
        headers = copy.deepcopy(self.headers)
        headers["ident"]["environment"] = digest("unrelated")
        with self.assertRaisesRegex(ValueError,"environment"):
            check_registration(self.binding,**headers,**self.kwargs)

    def test_roles_match_enrolled_interpreter(self):
        from tools.t08_archive import check_registration
        from tools.t08_campaign import identity
        for value in ("second runtime", True, ""):
            headers = copy.deepcopy(self.headers)
            jobs = headers["plan"][0]
            for job in jobs:
                job["installation"]["python"] = value
            headers["ident"] = identity(headers["profile"],headers["manifest"],{},jobs[0]["installation"])
            with self.subTest(value=value), self.assertRaisesRegex(ValueError,"environment"):
                check_registration(self.binding,**headers,**self.kwargs)
        for value in (None, "  ", 1):
            binding = copy.deepcopy(self.binding)
            software = binding["kit"]["software"]
            if value is None:
                software.pop("python")
            else:
                software["python"] = value
            with self.subTest(malformed=value), self.assertRaisesRegex(ValueError,"registration release"):
                check_registration(binding,**self.headers,**self.kwargs)

    def test_reader_tracks_distribution_and_validation_sources(self):
        from pathlib import Path
        from unittest.mock import patch
        from tools import t08_archive as archive

        # Relocation must be harmless. A changed reader must not inherit the binding.
        original = Path(archive.__file__).resolve().parent
        replica = self.base / "reader"
        for path in original.rglob("*.py"):
            target = replica / path.relative_to(original)
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(path.read_bytes())
        with patch.object(archive, "__file__", str(replica / "t08_archive.py")):
            self.assertEqual(archive.quality_reader(), self.binding["reader"])
            for name in ("__init__.py", "t08_deployment.py", "t08_study.py"):
                with self.subTest(changed=name):
                    changed = replica / name
                    raw = changed.read_bytes()
                    try:
                        changed.write_bytes(raw + b"\n# independent revision\n")
                        with self.assertRaisesRegex(ValueError, "reader"):
                            archive.check_registration(self.binding, **self.headers, **self.kwargs)
                    finally:
                        changed.write_bytes(raw)

    def test_enrollment_dependencies(self):
        from tools.t08_archive import check_registration
        from tools.t07_selection import digest
        for key in ("reader","script","panel","model","profile","template","eos"):
            with self.subTest(replaced=key),self.assertRaises(ValueError):
                check_registration(dict(self.binding,**{key:digest("unrelated")}),**self.headers,**self.kwargs)
        for key in ("model_lock","release","version","wheel","checkpoint","software"):
            changed = copy.deepcopy(self.binding)
            del changed["kit"][key]
            with self.subTest(missing=key),self.assertRaises(ValueError):
                check_registration(changed,**self.headers,**self.kwargs)

    def test_score_digest_and_private_record_are_distinct(self):
        from tools.t07_selection import digest
        from tools.t08_policy import decision
        from tools.t08_portable import _safe_document
        gate = decision([],role="teacher-ordinary",reference="Hf",exact=False,case_sha256=digest("test"))
        _safe_document({"pairs":[{"r7":gate}]})
        _safe_document({"authorization":{"basis":"fixture","evidence_sha256":digest("fixture")}},rank=True)
        for bad in ({"evidence":gate["evidence"]},dict(gate,evidence="private"),
                    {"authorization":{"evidence":gate["evidence"]}}):
            with self.assertRaisesRegex(ValueError,"private"):
                _safe_document(bad,rank=True)

    def test_portable_incident_relocated(self):
        import shutil
        from types import SimpleNamespace
        from tools import t08_portable as transport
        from tools import t08_incident as incident
        from tools.t08_l3 import save
        from tools.t07_selection import digest as pin
        from tools.practical_launch import digest
        for key,value in self.headers.items():
            save(self.work/("identity.json" if key=="ident" else key+".json"),value)
        m,root = self.media,self.base
        save(m/"profile.json",self.headers["profile"])
        save(m/"binding.json",self.binding)
        target = self.work/("attempt-"+"f"*32)
        target.mkdir()
        (target/"private.log").write_text("outside transport")
        obs = root/"observation"
        save(obs,dict(schema=incident.OBSERVATION,attempt=target.name,phase="actor",exit_code=5,
                      elapsed_ns=123,cleanup="unknown"))
        fail = root/"incident.zip"
        incident.capture(self.work,obs,digest(obs),fail)
        anchors = root/"pins.json"
        save(anchors,dict(binding=digest(m/"binding.json"),panel=digest(m/"panel.json"),
                          model=self.binding["model"],identity=pin(self.headers["ident"]),
                          script=self.binding["script"],profile=self.binding["profile"],
                          plan=pin(self.headers["plan"]),release=digest(m/"release.json"),
                          observation=digest(obs),archive=digest(fail)))
        args = dict(anchors=anchors,anchors_sha256=digest(anchors))
        bundle = root/"portable"
        result = transport.pack(SimpleNamespace(**args,out=bundle,work=self.work,kit=m,observation=obs,
                    script=m/"quality8.py",panel=m/"panel.json",registration=m,archive=fail))
        fresh = root/"moved"
        shutil.copytree(bundle,fresh)
        self.work.rename(root/"hidden")
        m.rename(root/"gone")
        obs.unlink()
        fail.unlink()
        verify = SimpleNamespace(**args,bundle=fresh,bundle_sha256=result["bundle_sha256"],extract=None)
        replay = transport.verify(verify)
        self.assertEqual(result,replay)
        self.assertFalse(replay["evidence"]["success_certificate"])
        self.assertNotIn("private.log",replay["members"])
        (fresh/"binding.json").unlink()
        with self.assertRaisesRegex(ValueError,"portable members"):
            transport.verify(verify)
