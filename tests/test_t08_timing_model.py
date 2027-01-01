"""Executable service geometry from a separately registered model, never peer agreement."""
from copy import deepcopy
from unittest import TestCase

from tools.t07_selection import digest
from tools.t08_model import _geometry, _required
from tools.t08_timing_trace import _activation, _packet, bind_service


def model(width):
    cfg = dict(model_type="llama", hidden_size=width, intermediate_size=width+7,
               num_hidden_layers=5, num_attention_heads=3, num_key_value_heads=1,
               torch_dtype="bfloat16", vocab_size=283, max_position_embeddings=320)
    geometry = _geometry(cfg)
    return dict(schema="cascade.t08.model.v1", config=cfg, geometry=geometry,
                tensors={name: dict(shape=shape, dtype="BF16") for name, shape in _required(geometry)})


def middle(width, thread):
    ticket = dict(step=1, microbatch=3, ids=[7, 4], epochs=[2, 5], lengths=[2, 3], starts=[4, 7],
                  valid_rows=[1, 4], phase="prefill", input_end_rows=[1, 4], head_rows=[1, 4])
    opened = dict(limits=dict(top_k=5, max_inflight=3), layer_start=2, layer_stop=3)
    activation = dict(step=1, dtype="torch.bfloat16", file=None, shape=[1, 5, width], nbytes=10*width)
    stops = [6, 10]
    events = [
        dict(event="transfer_complete", direction="recv", thread=thread),
        dict(event="stage_start", thread=thread, **ticket),
        dict(event="activation_recv", thread=thread, **deepcopy(activation)),
        dict(event="precision", thread=thread, precision=dict(thread=thread)),
        dict(event="stage_done", thread=thread, **ticket, kv_lengths=stops, layer_start=2,
             layer_stop=3, logits_file=None),
        dict(event="last_consume", source="activation", thread=thread),
        dict(event="activation_send", thread=thread, **deepcopy(activation)),
        dict(event="middle_forward_posted", capacity=3, count=2, thread=thread),
        dict(event="transfer_complete", direction="forward", thread=thread+1),
        dict(event="transfer_complete", direction="reply", thread=thread+1),
    ]
    return events, (ticket, stops, None), opened


class TimedModel(TestCase):
    def test_approved_partitions_and_header_agreement(self):
        m = model(90)
        cuts = [2, 1, 2]
        job = dict(inputs=dict(manifest=digest(m)), work=dict(layer_counts=cuts),
                   ranks=[dict(rank=i, begin=sum(cuts[:i]), end=sum(cuts[:i+1])) for i in range(len(cuts))])
        bind_service(job, m)
        self.assertEqual(_activation(m, cuts), {"width": 90})
        for other in (None, model(96)):
            with self.assertRaises(ValueError):
                bind_service(job, other)
        for counts in ([1, 2, 1], [1, True, 3]):
            with self.assertRaises(ValueError):
                _activation(m, counts)
        for where, key, value in (("geometry", "hidden", 90.), ("config", "torch_dtype", "float16"),
                                  ("config", "num_hidden_layers", 6)):
            broken = deepcopy(m)
            broken[where][key] = value
            with self.assertRaises(ValueError):
                _activation(broken, cuts)
        for key,value in (("dtype","F16"), ("shape",[90.])):
            broken = deepcopy(m)
            broken["tensors"]["model.layers.2.input_layernorm.weight"][key] = value
            with self.assertRaises(ValueError):
                _activation(broken, cuts)
        job["ranks"][1]["begin"] = 1
        with self.assertRaises(ValueError):
            bind_service(job, m)

    def test_middle_cut_one_or_both_peers_and_async_consumer(self):
        for width in (90, 126):
            original, ticket, opened = middle(width, 15)
            geometry = _activation(model(width), [2, 1, 2])
            def check(events, binding):
                _packet(events, ticket, 1, 3, True, opened, None, binding, "cuda")
            check(original, geometry)
            with self.assertRaises(ValueError):
                check(original, {})
            for positions in ((2,), (6,), (2, 6)):
                for defect in ("width", "nbytes", "dtype"):
                    events = deepcopy(original)
                    for i in positions:
                        row = events[i]
                        if defect == "width":
                            row["shape"][-1] += 1
                            row["nbytes"] = 10 * row["shape"][-1]
                        elif defect == "nbytes":
                            row["nbytes"] = float(row["nbytes"])
                        else:
                            row["dtype"] = "torch.float16"
                    with self.subTest(where=positions, defect=defect), self.assertRaises(ValueError):
                        check(events, geometry)
            for positions in ((1,), (3,), (4,), (1, 4)):
                events = deepcopy(original)
                for i in positions:
                    events[i]["thread"] += 1
                events[3]["precision"]["thread"] = events[3]["thread"]
                with self.assertRaises(ValueError):
                    check(events, geometry)
