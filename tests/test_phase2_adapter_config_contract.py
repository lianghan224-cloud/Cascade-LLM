"""Shared config type/absence contract across the supported phase-two adapters."""

from types import SimpleNamespace
import unittest

from layer_streaming import adapter_for_config


FAMILIES = ("llama", "qwen3", "olmoe", "qwen3_moe")


def model_config(model_type):
    return dict(
        model_type=model_type, hidden_size=32, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, num_hidden_layers=2,
        intermediate_size=64, max_position_embeddings=128, vocab_size=128,
        tie_word_embeddings=False,
    )


def build(config):
    return adapter_for_config(config).build_geometry(config)


class AdapterConfigContract(unittest.TestCase):
    def test_valid_json_and_object_configs(self):
        for family in FAMILIES:
            for tie in (False, True):
                config = dict(model_config(family), tie_word_embeddings=tie)
                if family in ("qwen3", "qwen3_moe"):
                    config["head_dim"] = 16  # Not constrained to hidden_size / heads.
                for item in (config, SimpleNamespace(**config)):
                    with self.subTest(family=family, tie=tie, kind=type(item)):
                        result = build(item)
                        self.assertEqual(result.head_dim, config["head_dim"])
                        self.assertEqual(result.num_key_value_heads, 2)
                        self.assertIs(result.tie_word_embeddings, tie)

    def test_absent_fields_keep_defaults(self):
        for family in FAMILIES:
            config = model_config(family)
            for name in ("head_dim", "num_key_value_heads", "tie_word_embeddings"):
                del config[name]
            if family == "qwen3":
                config["num_attention_heads"] = 64
            with self.subTest(family=family):
                result = build(config)
                self.assertEqual(result.head_dim, 128 if family == "qwen3" else 8)
                self.assertEqual(result.num_key_value_heads, 32 if family == "qwen3" else 4)
                self.assertIs(result.tie_word_embeddings, False)

    def test_none_preserves_each_family_optional_geometry_contract(self):
        for family in FAMILIES:
            for field, default in (("head_dim", 8), ("num_key_value_heads", 4)):
                config = dict(model_config(family), **{field: None})
                with self.subTest(family=family, field=field):
                    if family == "qwen3_moe" or (family == "qwen3" and field == "num_key_value_heads") or (family == "llama" and field == "head_dim"):
                        self.assertEqual(getattr(build(config), field), default)
                    else:
                        with self.assertRaisesRegex(ValueError, field + " must be an integer"):
                            build(config)

    def test_explicit_malformed_geometry_is_never_defaulted_or_truncated(self):
        for family in FAMILIES:
            for field in ("head_dim", "num_key_value_heads"):
                valid = model_config(family)[field]
                for malformed in (False, True, 0, -1, valid + 0.75, str(valid)):
                    with self.subTest(family=family, field=field, value=malformed):
                        with self.assertRaisesRegex(ValueError, field + " must be (an integer|positive)"):
                            build(dict(model_config(family), **{field: malformed}))

    def test_tied_weight_setting_requires_real_boolean(self):
        for family in FAMILIES:
            for malformed in ("false", "true", 0, 1, None):
                with self.subTest(family=family, value=malformed):
                    with self.assertRaisesRegex(ValueError, "tie_word_embeddings must be boolean"):
                        build(dict(model_config(family), tie_word_embeddings=malformed))
