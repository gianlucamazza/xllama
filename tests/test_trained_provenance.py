#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""training/host/trained_provenance.py writes what the console reads
(include/xllama/trained_model.h parse_trained_provenance, schemas 1 and 2)."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "trained_provenance", ROOT / "training/host/trained_provenance.py")
TP = importlib.util.module_from_spec(SPEC)
sys.modules["trained_provenance"] = TP
SPEC.loader.exec_module(TP)


class IdTest(unittest.TestCase):
    def test_same_rule_as_the_console(self):
        # The cases of tests/test_trained_model.cpp trained_model_id_valid.
        for ok in ("personalized", "smollm2-lora.v2_1"):
            self.assertTrue(TP.id_valid(ok), ok)
        for bad in ("", "-lead", "Upper", "a/b", "..\\x", "a" * 65):
            self.assertFalse(TP.id_valid(bad), bad)


class ProvenanceTest(unittest.TestCase):
    def test_schema_one_with_every_key_the_console_reads(self):
        doc = TP.provenance(model_id="smollm2-lora-merged", display="SmolLM2 merged",
                            model_bytes=42, method="lora_merged",
                            base_source="hf:HuggingFaceTB/SmolLM2-360M-Instruct@abc",
                            samples=3, created="2026-12-01T21:00:00Z")
        self.assertEqual(doc, {
            "schema": 1, "id": "smollm2-lora-merged", "display": "SmolLM2 merged",
            "base": {"id": "", "file": "", "sha256": "",
                     "source": "hf:HuggingFaceTB/SmolLM2-360M-Instruct@abc"},
            "method": "lora_merged", "created": "2026-12-01T21:00:00Z", "samples": 3,
            "retention": {"base": 0.0, "trained": 0.0, "limit": 0.0}, "model_bytes": 42,
        })
        self.assertRegex(TP.utc_now(), r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")

    def test_adapter_is_schema_two_on_a_catalogue_base(self):
        # parse_trained_provenance: schema 2, adapter.gguf, a base catalogue id.
        doc = TP.provenance(model_id="coach-lora", display="Coach", model_bytes=9,
                            method="lora_adapter", base_source="host marker job",
                            base_id="qwen25-coder-0.5b", created="2026-12-01T21:00:00Z",
                            adapter=True, scale=0.5)
        self.assertEqual(doc["schema"], 2)
        self.assertEqual(doc["adapter"], {"file": "adapter.gguf", "scale": 0.5})
        self.assertEqual(doc["base"]["id"], "qwen25-coder-0.5b")
        kw = dict(model_id="a", display="D", model_bytes=1, method="m", base_source="s",
                  adapter=True)
        with self.assertRaisesRegex(ValueError, "base-id"):
            TP.provenance(**kw)
        with self.assertRaisesRegex(ValueError, "positive"):
            TP.provenance(**kw, base_id="b", scale=0)
        self.assertNotIn("adapter", TP.provenance(**{**kw, "adapter": False}))

    def test_refuses_what_the_console_would_skip(self):
        kw = dict(display="D", model_bytes=1, method="m", base_source="s")
        with self.assertRaisesRegex(ValueError, "not a trained model id"):
            TP.provenance(model_id="Bad", **kw)
        with self.assertRaisesRegex(ValueError, "empty"):
            TP.provenance(model_id="ok", **{**kw, "model_bytes": 0})
        with self.assertRaisesRegex(ValueError, "base came from"):
            TP.provenance(model_id="ok", **{**kw, "base_source": ""})

    def test_cli_writes_the_model_and_base_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "merged.gguf").write_bytes(b"x" * 7)
            (t / "data.jsonl").write_text('{"a":1}\n\n{"b":2}\n', encoding="utf-8")
            rc = TP.main(["model", "--id", "job", "--display", "Job", "--gguf",
                          str(t / "merged.gguf"), "--method", "lora_merged",
                          "--base-source", "hf:x", "--dataset", str(t / "data.jsonl"),
                          "--out", str(t / "trained" / "job")])
            self.assertEqual(rc, 0)
            doc = json.loads((t / "trained/job/provenance.json").read_text())
            self.assertEqual((doc["model_bytes"], doc["samples"]), (7, 2))
            rc = TP.main(["base", "--source", "hf:x@rev", "--out", str(t / "base-f16.json")])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads((t / "base-f16.json").read_text()), {"source": "hf:x@rev"})
            self.assertEqual(TP.main(["model", "--id", "Bad", "--display", "D", "--gguf",
                                      str(t / "merged.gguf"), "--method", "m",
                                      "--base-source", "s", "--out", str(t)]), 2)


if __name__ == "__main__":
    unittest.main()
