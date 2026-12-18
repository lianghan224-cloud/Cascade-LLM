"""Keep three legacy parser entry points compatible without merging SI units."""
import argparse
import unittest

from tools import benchmark, compare_reference, qualify_llama70b_single_request, run_llama31
from tools.byte_sizes import parse_byte_size


class CleanupByteSizesTests(unittest.TestCase):
    def test_reexports_and_existing_binary_units(self):
        for module in (compare_reference, qualify_llama70b_single_request, run_llama31):
            self.assertIs(module.parse_byte_size, parse_byte_size)
        for raw, expected in (
            ("1GiB", 2**30), (" 1.5 mIb ", 1572864), ("8 B", 8),
            ("42", 42), ("0.5B", 0), ("-0.5", 0), ("1e2", 100),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(parse_byte_size(raw), expected)

    def test_existing_errors_and_benchmark_si_units(self):
        for raw in ("1GB", "1MB", "123kib", "nan", "-1", ""):
            with self.subTest(raw=raw), self.assertRaises(argparse.ArgumentTypeError):
                parse_byte_size(raw)
        for raw in ("inf", "-inf", "1e999"):
            with self.subTest(raw=raw), self.assertRaises(OverflowError):
                parse_byte_size(raw)
        self.assertEqual(benchmark.parse_byte_size("1GB"), 10**9)
        self.assertEqual(benchmark.parse_byte_size("1MB"), 10**6)
