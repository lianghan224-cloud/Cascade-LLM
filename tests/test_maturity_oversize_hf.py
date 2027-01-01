"""Offline guard tests and tiny official HF + Accelerate CPU inference."""
from copy import deepcopy
import inspect
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import practical_oversize_hf as hf


def sample():
    return [dict(prompt_tokens=[1, 3, 5, 7], eos_token_ids=[],
                 sampling=dict(top_k=1, temperature=0.0, max_new_tokens=3))]


class OversizeControls(unittest.TestCase):
    def test_frozen_request(self):
        cfg = dict(vocab_size=83, max_position_embeddings=128)
        self.assertEqual(hf.fixed_request(sample(), cfg, 7), ([1, 3, 5, 7], 3))
        for change in (lambda r:r.extend(sample()), lambda r:r[0].update(eos_token_ids=[5]),
                       lambda r:r[0]["sampling"].update(max_new_tokens=1),
                       lambda r:r[0]["sampling"].update(top_k=True),
                       lambda r:r[0]["sampling"].update(temperature=0.5),
                       lambda r:r[0].update(prompt_tokens=[83])):
            request = sample()
            change(request)
            with self.assertRaises(ValueError):
                hf.fixed_request(request, cfg, 7)
        with self.assertRaises(ValueError):
            hf.fixed_request(sample(), cfg, 6)

    def test_host_and_card_limits(self):
        m = hf.MIB
        entry = dict(limits=dict(host_budget_mib=196608, gpu_weight_budget_mib=4096, safety_margin_mib=1024))
        config = dict(vocab_size=128256, num_attention_heads=64, num_key_value_heads=8,
                      num_hidden_layers=80, hidden_size=8192, intermediate_size=28672)
        headers = dict(bytes=140000000000, files=[dict(payload_bytes=5000000000)]*28)
        binding = dict(authorization=dict(host_memory_mib=196608), limits=dict(min_free_mib=2048))
        state = dict(rss=1200*m, available=300000*m, cgroup_free=196608*m,
                     free_cuda=22000*m, total_cuda=24576*m)
        def check(**changes):
            return hf.budget(entry, config, [1]*128, 3, headers, binding, {**state, **changes})
        plan = check()
        bound = plan["gpu_weights"]+plan["work"]+plan["reserve"]
        self.assertEqual(check(free_cuda=bound), plan)
        for updates in (dict(free_cuda=bound-1), dict(available=196608*m*5//4),
                        dict(cgroup_free=plan["host_need"]-state["rss"]-1)):
            with self.assertRaises(ValueError):
                check(**updates)
        binding["authorization"]["host_memory_mib"] -= 1
        with self.assertRaisesRegex(ValueError, "host allowance"):
            check()

    def test_physical_card_requires_both_sizes_and_uuid(self):
        uid = "GPU-11111111-1111-1111-1111-111111111111"
        binding = dict(mode="direct", node="synthetic", uuid=uid, visible=uid, minor="0",
                       policy_sha256="a"*64, session_id="b"*32, sm="sm86", name="test", pci="0000:17:00.0",
                       limits=dict(min_free_mib=2048), authorization=dict(basis="test"))
        card = dict(gpu_uuid="1"*32, sm="sm86", device_name="test", pci="0000:17:00.0")
        physical = dict(uuid=uid, sm=[8, 6], name="test", physical_vram_bytes=24576*hf.MIB,
                        nvidia_smi_mib=24576)
        amount = physical["physical_vram_bytes"]
        hf.whole_card(card, physical, binding, amount+1)
        with self.assertRaises(ValueError):
            hf.whole_card(card, physical, binding, amount)
        with self.assertRaises(ValueError):
            hf.whole_card(card, dict(physical, nvidia_smi_mib=24577), binding, amount+1)
        with self.assertRaises(ValueError):
            hf.whole_card(dict(card, gpu_uuid="2"*32), physical, binding, amount+1)

    def test_actual_tiny_offload_and_offline_replay(self):
        import torch
        if torch.version.cuda is not None or torch.version.hip is not None:
            self.skipTest("CPU-only Torch fixture")
        from transformers import AutoModelForCausalLM
        from tools.make_manifest_tiny_checkpoint import fixture
        with TemporaryDirectory() as tmp, patch.dict(os.environ, CUDA_VISIBLE_DEVICES="-1"):
            root = Path(tmp)
            constructed, manifest = fixture(root)
            requests, out = root/"requests.json", root/"evidence"
            hf.save(requests, sample())
            hf.main(["--cpu-fixture", "--manifest", str(manifest), "--requests", str(requests),
                     "--output", str(out)])
            ref, [record] = hf.validate(out, manifest, requests, binding=None)
            self.assertEqual(ref["scope"], "CPU_ONLY")
            self.assertFalse(ref["qualification"])
            early = hf.read(out/"admission.json")
            self.assertEqual(early["started_ns"],ref["started_ns"])
            self.assertNotIn("ended_ns",early)
            self.assertLess(early["started_ns"],ref["ended_ns"])
            final = out/"reference.json"
            saved = final.read_bytes()
            import json
            for edited in (dict(ended_ns=ref["started_ns"]),dict(started_ns=ref["started_ns"]-1)):
                final.write_text(json.dumps(dict(ref,**edited)))
                with self.assertRaisesRegex(ValueError,"admission"):
                    hf.validate(out,manifest,requests,binding=None)
            final.write_bytes(saved)
            self.assertIsNone(ref["physical_card"])
            self.assertEqual(ref["loaded"]["binding_content_sha256"], ref["inventory"]["named_bindings_sha256"])
            self.assertEqual(ref["placement"]["idle_parameter_device"], "meta")
            self.assertEqual(set(ref["placement"]["calls"].values()), {3})
            self.assertEqual(ref["placement"]["owners"], hf.owner_elements(root/"tiny"))
            self.assertEqual(record["logits"].dtype, torch.bfloat16)
            self.assertEqual(tuple(record["logits"].shape), (3, 83))
            self.assertEqual([c["visible"] for c in record["calls"]], [4, 5, 6])
            # Re-open the frozen files through the official resident HF path.
            # Casting the whole randomly initialized model also casts non-persistent buffers.
            baseline = AutoModelForCausalLM.from_pretrained(
                root/"tiny", local_files_only=True, trust_remote_code=False, use_safetensors=True,
                torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation="sdpa").eval()
            self.assertTrue(all(p.device.type=="cpu" and p.dtype==torch.bfloat16 for p in baseline.parameters()))
            params = inspect.signature(baseline.forward).parameters
            keep = next((k for k in ("logits_to_keep","num_logits_to_keep") if k in params), None)
            self.assertEqual(ref["placement"]["projection_argument"], keep)
            options = {keep:1} if keep else {}
            tokens = []
            cache = previous_cache = None
            with torch.inference_mode():
                for i in range(3):
                    ids = [tokens[-1]] if i else sample()[0]["prompt_tokens"]
                    step = baseline(input_ids=torch.tensor([ids]), past_key_values=cache, use_cache=True, **options)
                    cache = step.past_key_values
                    previous = constructed(input_ids=torch.tensor([ids]), past_key_values=previous_cache,
                                           use_cache=True, **options)
                    previous_cache = previous.past_key_values
                    drift = (previous.logits[0,-1].float()!=step.logits[0,-1].float()).sum().item()
                    if drift:
                        print("CPU constructed vs reloaded HF diagnostic", dict(step=i, unequal=drift))
                    self.assertTrue(torch.equal(record["logits"][i].float(), step.logits[0,-1].float()))
                    tokens.append(int(step.logits[0,-1].float().argmax()))
            self.assertEqual(tokens, record["tokens"])
            with self.assertRaisesRegex(ValueError, "scope"):
                hf.validate(out, manifest, requests, binding={"session_id":"untrusted"})
            config = hf.read(root/"tiny"/"config.json")
            for change in (lambda r,p:r["logits"][1].fill_(torch.nan),
                           lambda r,p:r["calls"][1].update(inputs=[-1]),
                           lambda r,p:r["calls"][0].update(cache_shape=[]),
                           lambda r,p:r.update(logits=r["logits"][:1]),
                           lambda r,p:r["tokens"].pop(),
                           lambda r,p:p["calls"].popitem(),
                           lambda r,p:p.update(execution_device="cuda:0")):
                row, placement = deepcopy(record), deepcopy(ref["placement"])
                change(row, placement)
                with self.assertRaises(ValueError):
                    hf.check_records([row], placement, record["prompt"], 3, config, live=False,
                                     payload=ref["inventory"]["payload_bytes"])
            with (out/"raw.pt").open("ab") as f:
                f.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "raw data"):
                hf.validate(out, manifest, requests, binding=None)
