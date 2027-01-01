"""Metadata-only offload and trajectory admission. No physical device inspection."""
import json
from copy import deepcopy
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.test_r1_rank_lease import topology
from tools import t08_lease, t08_model, t08_offload, t08_study
from tools.t07_selection import digest
from tools.t08_campaign import resume
from tools.t08_plan import GIB, evaluation_width
from tools.t08_protocol import IDENTITY


def panel():
    return dict(schema="cascade.d2.case.v1", panel="boundary", case_id="first",
                requests=[dict(id="a", prompt_ids=[1, 2, 3], forced_ids=[5, 6]),
                          dict(id="b", prompt_ids=[1], forced_ids=[3, 2, 4, 5, 6, 7, 8])],
                limits=dict(max_active=2, max_batch_tokens=6, max_batch_requests=2,
                            prefill_chunk_tokens=3, max_context_tokens=9, page_size=3, page_count=6))


def profile():
    return dict(schema="cascade.t08.study.v1", device="cpu", layer_counts=[1], model="unit",
                cases=[panel()], arm="D", fusions=[], depth=0, max_inflight=1, joint=False,
                scope="diagnostic", roles=["teacher-ordinary"])


def manifest(tied, *, vocab=19):
    cfg = dict(model_type="qwen3", vocab_size=vocab, hidden_size=28, num_hidden_layers=1,
               num_attention_heads=3, num_key_value_heads=1, head_dim=8, intermediate_size=41,
               tie_word_embeddings=tied, max_position_embeddings=9)
    geom = t08_model._geometry(cfg)
    tensors = {k: dict(shape=v, sha256=digest(k)) for k, v in t08_model._required(geom)}
    return dict(config=cfg, geometry=geom, tensors=tensors, tokenizer=dict(mode="token_ids_only"),
                aliases={"lm_head.weight": "model.embed_tokens.weight"} if tied else {})


def threshold(vocab):
    # Mixed lengths. Max prompt and longest cache belong to different owners.
    return 2*28*max(vocab, 41) + 8*1*1*8*9 + 3*(8*vocab + 32*41) + (512 << 20)


def reference(root, m, name, n):
    scene = dict(panel(), case_id=name)
    need = dict(capacity=220*GIB, available=220*GIB, memlock=8*GIB, cpu=4, disk_exclusive=76*GIB,
                device_bytes=[n])
    work = dict(layer_counts=[1], checkpoint=str(root), requests=[
        dict(prompt=r["prompt_ids"], max_new_tokens=len(r["forced_ids"])+1) for r in scene["requests"]])
    return dict(mode="pipeline", scene=name, seconds=900, actor="hf", role="teacher-ordinary",
                topology=topology(1), ranks=[dict(rank=0, begin=0, end=1, budget=dict(gpu_total_bytes=1))],
                work=work, reference_manifest=m, reference_case=scene, reference_sha256=digest(m),
                case=scene, offload=True, resources=need)


class Admission(unittest.TestCase):
    def test_evaluation_and_synthetic_tokens(self):
        p = profile()
        for size in (9, 10, 11, 1031):
            m = manifest(False, vocab=size)
            if size < 10:
                with self.assertRaisesRegex(ValueError, "Top10"):
                    t08_study.validate(p, m["config"])
                with self.assertRaisesRegex(ValueError, "Top10"):
                    t08_study.work_plan(".", m, p, p["cases"][0], "hf", "teacher")
                continue
            self.assertEqual(evaluation_width(m["config"]), 10)
            self.assertEqual(t08_study.validate_inputs(".", m, p), ["teacher-ordinary"])
            for invalid in (-1, True, size):
                bad = deepcopy(p)
                bad["cases"][0]["requests"][1]["forced_ids"][-1] = invalid
                with self.assertRaises(ValueError):
                    t08_study.validate_inputs(".", m, bad)
        p["roles"] = ["free-ordinary"]
        p["performance"] = True
        with self.assertRaisesRegex(ValueError, "real local tokenizer"):
            t08_study.validate_inputs(".", m, p)

    def test_exact_bound_and_aliases(self):
        for tied in (True, False):
            for vocab in (17, 61):
                m = manifest(tied, vocab=vocab)
                n = threshold(vocab)
                with self.assertRaisesRegex(ValueError, "budget"):
                    t08_offload._contract(panel(), m, n-1, "cpu")
                for budget in (n, n+1):
                    contract = t08_offload._contract(panel(), m, budget, "cpu")
                    self.assertEqual(contract["largest_owner_bytes"] + contract["workspace_bytes"], n)
                    self.assertEqual(contract["parameter_bytes"], 2*sum(
                        prod(x["shape"]) for x in m["tensors"].values()))
                    self.assertEqual(contract["placement"]["owners"]["lm_head"], vocab*28)
                    self.assertEqual(contract["cache_checked_calls"], 22)
                m["config"]["max_position_embeddings"] -= 1
                with self.assertRaisesRegex(ValueError, "context"):
                    t08_offload._contract(panel(), m, n, "cpu")
                with self.assertRaisesRegex(ValueError, "context"):
                    t08_study.validate(profile(), m["config"])
        m = manifest(True)
        m["aliases"]["lm_head.weight"] = "model.norm.weight"
        with self.assertRaisesRegex(ValueError, "aliases"):
            t08_offload._contract(panel(), m, GIB, "cpu")

    def test_host_reservation_and_manifest_replay(self):
        m = manifest(True)
        p = reference(".", m, "probe", GIB)
        for key, bound in (("capacity", 200*GIB+1), ("available", 200*GIB+1), ("memlock", 8*GIB)):
            for delta in (0, 1):
                with patch.dict(p["resources"], {key: bound+delta}):
                    t08_offload.validate_plan(p)
            with patch.dict(p["resources"], {key: bound-1}):
                with self.assertRaisesRegex(ValueError, "host"):
                    t08_offload.validate_plan(p)
        with self.assertRaisesRegex(ValueError, "unbound"):
            t08_offload.validate_plan(dict(p, reference_sha256=digest("other")))
        with self.assertRaisesRegex(ValueError, "unbound"):
            t08_offload.validate_plan(dict(p, reference_case=panel()))

    def test_pending_last_scene_prevents_any_launch(self):
        m = manifest(True)
        obs = dict(available=220*GIB, capacity=220*GIB, memlock=8*GIB, cpu=4)
        grant = dict(mode="pipeline", seconds=900, ranks=topology(1)["ranks"], devices=topology(1)["devices"],
                     limits=dict(min_start_free_mib=43008), authorization=dict(host_memory_mib=220*1024))
        ident = dict.fromkeys(IDENTITY, "example")
        ident["input_order"] = ["before", "after"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"config.json").write_text(json.dumps(m["config"]))
            args = SimpleNamespace(out=root, action="run", destination=None)
            n = threshold(19)
            first, last = [reference(root, m, scene, n) for scene in ident["input_order"]]
            t08_lease.bind_topology(grant, first)
            t08_lease.bind_topology(grant, last)
            last["resources"]["device_bytes"] = [n-1]
            p = dict(profile(), device="cuda", cases=[first["case"], last["case"]], large=True)
            with patch("tools.l40s_rental.host_resources", return_value=obs), \
                    patch("shutil.disk_usage", return_value=SimpleNamespace(free=100*GIB)), \
                    patch("tools.t08_campaign.launch") as launch, \
                    patch("subprocess.Popen") as spawn:
                with self.assertRaisesRegex(ValueError, "offloaded reference budget"):
                    resume(args, p, m, grant, ident, [[first], [last]])
            spawn.assert_not_called()
            launch.assert_not_called()
            self.assertEqual(list(root.glob("attempt-*")), [])

    def test_partition_without_falsey_fallback(self):
        from tools.t08_plan import partition
        self.assertEqual(partition(7, 3), [3, 2, 2])
        self.assertEqual(partition(7, 3, (1, 2, 4)), [1, 2, 4])
        for args in ((True, True), (1, True), (2, 0), (2, 3), (2, 1, []),
                     (2, 1, ()), (2, 1, False), (3, 2, [None, 1]), (3, 2, [True, 2])):
            with self.assertRaisesRegex(ValueError, "bad cuts"):
                partition(*args)

    def test_real_tokenizer_holes_added_tokens_and_free_length(self):
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast
        table = {"<unk>": 0, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "g": 7, "h": 8}
        fast = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(table, unk_token="<unk>")),
                                        unk_token="<unk>")
        fast.add_tokens(["added"])
        fast.add_special_tokens({"eos_token": "<end>", "bos_token": "<start>"})
        cfg = manifest(False)["config"]
        bos = fast.bos_token_id
        for prompt in ([bos, 1], [1]):
            t08_model.validate_members(fast, cfg, prompt, check_bos=True)
        for prompt in ([bos, bos, 1], [1, bos]):
            with self.assertRaisesRegex(ValueError, "BOS"):
                t08_model.validate_members(fast, cfg, prompt, check_bos=True)
        t08_model.validate_members(fast, cfg, [bos, 1, bos])  # Two independent trajectories.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fast.save_pretrained(root)
            m = manifest(False)
            files = sorted(x.name for x in root.iterdir() if x.name in t08_model.TOKEN_FILES)
            from tools.practical_launch import digest as sha256
            m.update(tokenizer=dict(mode="local", files=files), files={k: dict(sha256=sha256(root/k)) for k in files})
            m["config"]["eos_token_id"] = fast.eos_token_id
            p = profile()
            row = p["cases"][0]["requests"][0]
            row["prompt_ids"] = [1, fast.convert_tokens_to_ids("added"), fast.eos_token_id]
            t08_study.validate_inputs(root, m, p)
            row["forced_ids"][-1] = 13  # Valid embedding row, no tokenizer member.
            with self.assertRaisesRegex(ValueError, "outside tokenizer"):
                t08_study.validate_inputs(root, m, p)
            p["roles"] = ["free-ordinary"]
            t08_study.validate_inputs(root, m, p)
            row["prompt_ids"][0] = 13
            with self.assertRaisesRegex(ValueError, "outside tokenizer"):
                t08_study.validate_inputs(root, m, p)
