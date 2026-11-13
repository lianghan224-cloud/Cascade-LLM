"""Saved chat state validates before replacing a live session."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from layer_streaming import SamplingConfig
from tools.chat_llama31_70b_int8 import ChatSession


class FakeKVCache:
    max_length = 128

    def __init__(self):
        self.clear_calls = 0

    def clear(self):
        self.clear_calls += 1


class ChatSessionLoadTest(unittest.TestCase):
    def session(self):
        cache = FakeKVCache()
        executor = SimpleNamespace(kv_cache=cache, top_k=1)
        config = SimpleNamespace(
            _name_or_path="tiny", vocab_size=100, max_position_embeddings=128
        )
        session = ChatSession(
            tokenizer=None, config=config, executor=executor, runtime=None,
            device="cpu", sampling=SamplingConfig(top_k=1, max_new_tokens=4),
            max_context_tokens=32, stop_token_ids=(), stop_strings=[],
            generator=torch.Generator().manual_seed(7), seed=7,
            system_prompt="old",
        )
        return session, cache

    def test_invalid_saved_state_does_not_mutate_live_session(self):
        session, cache = self.session()
        before = (session.session_payload(), cache.clear_calls, session.generator.initial_seed())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            for change, message in (
                ({"model": "other"}, "model does not match"),
                ({"settings": {"seed": 42, "stop_strings": [3]}}, "stop_strings"),
                ({"system_prompt": 3}, "system_prompt"),
            ):
                payload = session.session_payload()
                payload.update(change)
                path.write_text(json.dumps(payload))
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                    session.load_session(path)
                self.assertEqual(session.messages, before[0]["messages"])
                self.assertEqual(session.system_prompt, "old")
                self.assertEqual(cache.clear_calls, before[1])
                self.assertEqual(session.generator.initial_seed(), before[2])

    def test_valid_saved_state_replaces_session_after_validation(self):
        session, cache = self.session()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            payload = session.session_payload()
            payload["system_prompt"] = "new"
            payload["messages"] = [{"role": "user", "content": "hello"}]
            payload["settings"]["seed"] = 42
            path.write_text(json.dumps(payload))
            session.load_session(path)
        self.assertEqual(session.system_prompt, "new")
        self.assertEqual(session.messages, payload["messages"])
        self.assertEqual(session.generator.initial_seed(), 42)
        self.assertEqual(cache.clear_calls, 2)


if __name__ == "__main__":
    unittest.main()
