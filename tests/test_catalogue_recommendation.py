#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""check-coherence.py: catalogue `measured` copies a Series S benchmark row,
one Store chat entry is `recommended`, and no model ships in the package."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_coherence", ROOT / "scripts/check-coherence.py")
COHERENCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COHERENCE)

SOURCE = "2026-11-30-v1120-remeasure/m.csv"
ROW = {
    "selector": {"model": "m"},
    "source": SOURCE,
    "decode": 98.34,
    "prefill": 371.61,
    "ram": 311,
    "hosts": {"xbox-series-s-declared-t6"},
}


def entry(**extra):
    e = {
        "kind": "gguf",
        "store": True,
        "recommended": True,
        "measured": {
            "decode_tps": 98.3,
            "prefill_tps": 371.6,
            "peak_mib": 311,
            "source": "bench/results/" + SOURCE,
        },
    }
    e.update(extra)
    return e


def run(cat, rows=(ROW,)):
    errors, oks = [], []
    COHERENCE.check_catalogue_measurements(cat, [dict(r) for r in rows], errors.append, oks.append)
    return errors, oks


class MeasuredTest(unittest.TestCase):
    def test_a_copy_of_its_row_passes(self):
        errors, oks = run({"m": entry()})
        self.assertEqual(errors, [])
        self.assertIn("recommended m", oks[0])

    def test_a_drifted_figure_fails(self):
        e = entry()
        e["measured"]["decode_tps"] = 99.0
        errors, _ = run({"m": e})
        self.assertTrue(any("differs from its benchmark row" in x for x in errors), errors)

    def test_a_source_that_is_not_its_row_fails(self):
        e = entry()
        e["measured"]["source"] = "bench/results/other.csv"
        errors, _ = run({"m": e})
        self.assertTrue(any("is not one row" in x for x in errors), errors)

    def test_a_non_series_s_row_fails(self):
        errors, _ = run({"m": entry()}, rows=({**ROW, "hosts": {"linux-host"}},))
        self.assertTrue(any("not a Series S measurement" in x for x in errors), errors)


class RecommendedTest(unittest.TestCase):
    def test_exactly_one(self):
        errors, _ = run({"m": entry(recommended=False)})
        self.assertTrue(any("exactly one" in x for x in errors), errors)
        errors, _ = run({"m": entry(), "n": entry(recommended=True, measured=None)})
        self.assertTrue(any("exactly one" in x for x in errors), errors)

    def test_must_survive_the_store_filter(self):
        errors, _ = run({"m": entry(store=False)})
        self.assertTrue(any("not on the Store allowlist" in x for x in errors), errors)
        errors, _ = run({"m": entry(gpu_layers=99)})
        self.assertTrue(any("not on the Store allowlist" in x for x in errors), errors)

    def test_must_be_a_chat_model(self):
        errors, _ = run({"m": entry(role="embedding")})
        self.assertTrue(any("not a chat model" in x for x in errors), errors)


class PackageTest(unittest.TestCase):
    def check(self, items):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "uwp").mkdir()
            body = "".join(f'<None Include="{i}"><DeploymentContent>true</DeploymentContent></None>' for i in items)
            (root / "uwp/xllama.vcxproj").write_text(f"<Project>{body}</Project>", encoding="utf-8")
            errors, oks = [], []
            COHERENCE.check_no_models_in_package(errors.append, oks.append, root)
            return errors, oks

    def test_catalogue_and_licences_pass(self):
        errors, _ = self.check(["models\\manifest.json", "..\\LICENSES\\LiquidAI-LFM2.5-350M-LICENSE"])
        self.assertEqual(errors, [])

    def test_weights_or_a_model_directory_fail(self):
        for item in ("models\\lfm\\x.gguf", "x.onnx", "a\\model.onnx.data", "models\\sd\\vae.json"):
            with self.subTest(item=item):
                errors, _ = self.check(["models\\manifest.json", item])
                self.assertEqual(len(errors), 1)
                self.assertIn(item, errors[0])


if __name__ == "__main__":
    unittest.main()
