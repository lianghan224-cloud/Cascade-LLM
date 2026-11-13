"""CPU check that chat uses the common single-request lifecycle."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from layer_streaming import SamplingConfig
from tools import chat_llama31_70b_int8 as chat


class FakeCache:
    max_length = 32

    def __init__(self):
        self.clear_calls = 0

    def clear(self):
        self.clear_calls += 1


class FakeExecutor:
    vocab_runtime = None
    top_k = 2

    def __init__(self):
        self.kv_cache = FakeCache()
        self.calls = []

    def begin(self, input_ids):
        self.calls.append(input_ids.tolist())
        return SimpleNamespace()

    def finish(self, state):
        token = 5 if len(self.calls) == 1 else 2
        state.topk_values = torch.tensor([[[2.0, 1.0]]])
        state.topk_indices = torch.tensor([[[token, 8]]])
        return state


class FakeRuntime:
    last_profile = {"wall_ms": 1.0}

    def run(self, executor, state):
        return state


class ChatGenerationLifecycleTest(unittest.TestCase):
    def test_chat_prefill_and_decode_share_one_request(self):
        executor = FakeExecutor()
        tokenizer = SimpleNamespace(
            decode=lambda ids, **kwargs: "hello" if ids else ""
        )
        session = chat.ChatSession(
            tokenizer=tokenizer,
            config=SimpleNamespace(vocab_size=20, max_position_embeddings=32),
            executor=executor,
            runtime=FakeRuntime(),
            device="cpu",
            sampling=SamplingConfig(top_k=2, max_new_tokens=3),
            max_context_tokens=16,
            stop_token_ids=(2,),
            stop_strings=[],
            generator=torch.Generator().manual_seed(1),
            seed=1,
            system_prompt="",
        )
        prompt = SimpleNamespace(
            input_ids=torch.tensor([[1, 4]]),
            messages=[{"role": "user", "content": "hi"}],
            dropped_messages=0,
        )
        with patch.object(chat, "render_chat_prompt", return_value=prompt), patch.object(
            torch.cuda, "synchronize"
        ):
            answer, stats = session.ask("hi", stream=False)

        self.assertEqual(answer, "hello")
        self.assertEqual(stats["model_steps"], 2)
        self.assertEqual(executor.calls, [[[1, 4]], [[5]]])
        self.assertEqual(executor.kv_cache.clear_calls, 2)


if __name__ == "__main__":
    unittest.main()
