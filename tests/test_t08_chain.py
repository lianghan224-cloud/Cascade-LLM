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

