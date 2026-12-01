# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Exercise the actual parity CLI, including retained failed console controls."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/compare-logits.py"
EVIDENCE = ROOT / "docs/audit/excellence/execution-2026-11-08"


class CompareLogitsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.a = Path(self.temp.name) / "a.bin"
        self.b = Path(self.temp.name) / "b.bin"
        for path in (self.a, self.b):
            np.array([1., 2., 3.], dtype=np.float32).tofile(path)

    def run_gate(self, *options, a=None, b=None):
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(a or self.a), str(b or self.b), *options],
            capture_output=True, text=True, check=False,
        )

    def sidecar(self, path, data):
        Path(str(path) + ".json").write_text(json.dumps(data))

    def test_identical_valid_dump_passes(self):
        self.assertEqual(self.run_gate().returncode, 0)

    def test_zero_reference_has_defined_exact_match(self):
        np.zeros(3, dtype=np.float32).tofile(self.a)
        np.zeros(3, dtype=np.float32).tofile(self.b)
        options = ("--max-abs-diff", "0", "--nmse", "0")
        result = self.run_gate(*options)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("0.000e+00", result.stdout)
        np.array([0., 0., 1.], dtype=np.float32).tofile(self.b)
        result = self.run_gate(*options)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("nmse         : inf", result.stdout)

    def test_finite_float32_extremes_use_float64_metrics(self):
        tiny = np.nextafter(np.float32(0), np.float32(1))
        np.array([tiny, -tiny], dtype=np.float32).tofile(self.a)
        np.array([tiny, -tiny], dtype=np.float32).tofile(self.b)
        result = self.run_gate("--max-abs-diff", "0", "--nmse", "0")
        self.assertEqual(result.returncode, 0, result.stdout)

        large = np.finfo(np.float32).max
        np.array([large, 0.], dtype=np.float32).tofile(self.a)
        np.array([large / 2, 0.], dtype=np.float32).tofile(self.b)
        result = self.run_gate("--max-abs-diff", str(float(large)), "--nmse", "0.25")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("2.500e-01", result.stdout)

    def test_shape_mismatch_never_passes_on_matching_piece(self):
        np.array([1., 2.], dtype=np.float32).tofile(self.b)
        for p in (self.a, self.b):
            self.sidecar(p, {"top1_piece": "same"})
        self.assertEqual(self.run_gate().returncode, 1)

    def test_invalid_binary_inputs_fail_without_traceback(self):
        for raw in (b"", b"x", self.a.read_bytes() + b"x",
                    np.array([np.nan], dtype=np.float32).tobytes(),
                    np.array([np.inf], dtype=np.float32).tobytes()):
            with self.subTest(raw=raw):
                self.b.write_bytes(raw)
                result = self.run_gate()
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Traceback", result.stderr)
        self.b.unlink()
        self.assertEqual(self.run_gate().returncode, 2)

    def test_malformed_or_inconsistent_sidecar_fails(self):
        for raw in ("{", "[]", '{"vocab_size": 4}', '{"vocab_size": true}'):
            with self.subTest(raw=raw):
                Path(str(self.b) + ".json").write_text(raw)
                self.assertEqual(self.run_gate().returncode, 2)

    def test_incompatible_metadata_fails(self):
        for key in ("prompt", "tokenizer_sha256", "vocab_sha256", "top1_piece"):
            with self.subTest(key=key):
                self.sidecar(self.a, {key: "A"})
                self.sidecar(self.b, {key: "B"})
                self.assertEqual(self.run_gate().returncode, 1)

    def test_invalid_thresholds_fail(self):
        for flag, value in (("--max-abs-diff", "nan"), ("--max-abs-diff", "-1"),
                            ("--nmse", "inf"), ("--nmse", "-1"),
                            ("--top-k", "0"), ("--top-k", "-1"),
                            ("--top-k-min", "nan"), ("--top-k-min", "1.1"),
                            ("--top-k-min", "-0.1")):
            with self.subTest(flag=flag, value=value):
                self.assertEqual(self.run_gate(flag, value).returncode, 2)

    def test_retained_console_results_keep_frozen_verdicts(self):
        for model, arm, expected in (("coder", "A", 1), ("lfm", "A", 0),
                                     ("lfm", "B", 0)):
            with self.subTest(model=model, arm=arm):
                result = self.run_gate(
                    a=EVIDENCE / f"prefill-logits-{model}-CPU.bin",
                    b=EVIDENCE / f"prefill-logits-{model}-{arm}.bin",
                )
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)


PIN_SCRIPT = ROOT / "scripts/compare-pin-logits.py"


def write_capture(prefix, rows, prompt="What is the capital of Italy?"):
    rows = np.asarray(rows, dtype=np.float32)
    rows.tofile(str(prefix) + ".bin.positions.bin")
    Path(str(prefix) + ".bin.positions.json").write_text(json.dumps({
        "prompt": prompt, "positions": list(range(rows.shape[0])),
        "vocab_size": rows.shape[1], "n_prompt_tokens": rows.shape[0]}))


class ComparePinLogitsTests(unittest.TestCase):
    """The #741 cross-pin gate: fixed thresholds, raised only to a checkpoint's
    own measured noise floor (--ubatch 1 on the baseline pin)."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        rng = np.random.default_rng(741)
        self.base = rng.normal(0, 4, size=(4, 64)).astype(np.float32)
        self.base[:, 7] = 30.0  # one clear top-1 per row

    def gate(self, reordered, candidate, **capture):
        write_capture(self.dir / "base", self.base)
        write_capture(self.dir / "reordered", reordered)
        write_capture(self.dir / "candidate", candidate, **capture)
        out = self.dir / "verdict.json"
        result = subprocess.run(
            [sys.executable, str(PIN_SCRIPT), str(self.dir / "base"), str(self.dir / "reordered"),
             str(self.dir / "candidate"), "--json", str(out)],
            capture_output=True, text=True, check=False)
        return result, (json.loads(out.read_text()) if out.exists() else None)

    def shifted(self, by):
        rows = self.base.copy()
        rows[:, 0] += by  # one logit moved: max abs = by, top-1 untouched
        return rows

    def test_low_floor_keeps_the_fixed_thresholds(self):
        result, report = self.gate(self.shifted(1e-6), self.shifted(0.4))
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertFalse(report["floor_raised_limits"])
        self.assertEqual(report["limits"]["max_abs_diff"], 0.5)
        result, report = self.gate(self.shifted(1e-6), self.shifted(0.6))
        self.assertEqual(result.returncode, 1, result.stdout)

    def test_high_floor_raises_the_limit_to_the_measured_floor_only(self):
        # Qwen3.5-0.8B on #741: floor 0.674, candidate 0.604, fixed limit 0.5.
        result, report = self.gate(self.shifted(0.674), self.shifted(0.604))
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertTrue(report["floor_raised_limits"])
        self.assertAlmostEqual(report["limits"]["max_abs_diff"], 0.674, places=5)
        result, _ = self.gate(self.shifted(0.674), self.shifted(0.7))
        self.assertEqual(result.returncode, 1, result.stdout)

    def test_floor_never_excuses_a_different_top1(self):
        candidate = self.base.copy()
        candidate[0, 7], candidate[0, 3] = 0.0, 31.0
        result, report = self.gate(self.shifted(100.0), candidate)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertFalse(report["rows"][0]["top1_match"])

    def test_different_prompt_or_shape_is_an_input_error(self):
        result, _ = self.gate(self.shifted(0), self.base, prompt="another prompt")
        self.assertEqual(result.returncode, 2, result.stdout)
        result, _ = self.gate(self.shifted(0), self.base[:3])
        self.assertEqual(result.returncode, 2, result.stdout)


if __name__ == "__main__":
    unittest.main()
