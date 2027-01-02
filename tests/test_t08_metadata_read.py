"""One metadata view per attempt, including tokenizer settings and sharded index."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools import t08_model as model
from tools.t07_selection import digest


def fixture(root):
    cfg = dict(model_type="llama", hidden_size=12, intermediate_size=19, num_hidden_layers=2,
               num_attention_heads=3, num_key_value_heads=1, vocab_size=31,
               max_position_embeddings=128, torch_dtype="bfloat16", tie_word_embeddings=False)
    mapping = {}
    shapes = list(model._required(model._geometry(cfg)))
    for part in range(2):
        name = f"weight-{part}.safetensors"
        cursor, entries = 0, {}
        for key, shape in shapes[part::2]:
            end = cursor + 2*math.prod(shape)
            entries[key] = dict(shape=shape, dtype="BF16", data_offsets=[cursor, end])
            mapping[key] = name
            cursor = end
        header = json.dumps(entries).encode()
        (root/name).write_bytes(len(header).to_bytes(8, "little")+header+bytes(cursor))
    files = {"config.json":cfg, "generation_config.json":{"bos_token_id":1},
             "tokenizer_config.json":{"chat_template":"a"}, "tokenizer.json":{},
             model.INDEX:{"weight_map":mapping}}
    for name, obj in files.items():
        (root/name).write_bytes(json.dumps(obj).encode())
    return files


class MetadataRead(TestCase):
    def test_one_read_and_fresh_verification(self):
        original = Path.read_bytes
        calls = Counter()

        def count(path):
            calls[path.name] += 1
            return original(path)

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            files = fixture(root)
            with patch.object(Path, "read_bytes", count):
                m = model.prepare(root)
                self.assertEqual(calls, Counter(files.keys()))
                model.verify(root, m, digest(m))
                self.assertEqual(calls, Counter({name:2 for name in files}))
            self.assertEqual(m["tokenizer"]["template_sha256"], digest("a"))
            for f in root.iterdir():
                self.assertEqual(m["files"][f.name]["sha256"], hashlib.sha256(original(f)).hexdigest())
            for name, a, b in (("tokenizer_config.json", b'"a"', b'"b"'),
                               ("generation_config.json", b": 1", b": 2"),
                               ("weight-0.safetensors", bytes(3), bytes([0, 1, 0]))):
                target = root/name
                src = original(target)
                before = target.stat()
                altered = src.replace(a,b,1) if name in files else src[:-3]+b
                self.assertNotEqual(src, altered)
                target.write_bytes(altered)
                os.utime(target, ns=(before.st_atime_ns,before.st_mtime_ns))
                with self.assertRaisesRegex(ValueError, "differs from approved"):
                    model.verify(root, m, digest(m))
                target.write_bytes(src)
                model.verify(root, m, digest(m))

    def test_mid_scan_rejects_drift_and_no_reuse_after_error(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            fixture(root)
            baseline = model.prepare(root)
            path = root/"config.json"
            data = path.read_bytes()
            original = model._shard

            def mutate(*args):
                path.write_bytes(data + b" ")
                return original(*args)

            with patch.object(model, "_shard", mutate):
                with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                    model.verify(root, baseline, digest(baseline))
            path.write_bytes(data)
            model.verify(root, baseline, digest(baseline))
            bad = root/"tokenizer_config.json"
            bad.write_bytes(b'{"duplicate":0,"duplicate":1}')
            with self.assertRaisesRegex(ValueError, "duplicate JSON"):
                model.prepare(root)
