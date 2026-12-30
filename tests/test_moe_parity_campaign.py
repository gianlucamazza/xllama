# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Take synthetic captures through moe-parity-campaign.py and the real verifier."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("campaign", ROOT / "scripts/moe-parity-campaign.py")
campaign = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(campaign)

STEPS = campaign.STEPS
CASES = ("arithmetic-it", "code-en", "greeting-ru", "prose-it")
CANDIDATE = "a" * 40
PROMPT = [1, 5]
CONTINUATION = [11, 9, 8, 6, 3, 7, 10, 2, 4]
TEMPLATE = b"fixture chat template\n"
SETTINGS = {"platform": "Linux x86-64", "cpu": "fixture", "compiler": "g++", "cmake": {},
            "environment": {"GGML_CPU_DISABLE_FUSION": "1"}}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def row(step):
    return struct.pack("<12f", *(value + step for value in range(1, 13)))


class CampaignTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.identity = {
            "checkpoint_sha256": "1" * 64, "template_sha256": digest(TEMPLATE),
            "tokenizer_sha256": "3" * 64, "vocab_sha256": "4" * 64,
        }
        for name, value in (("build_settings", SETTINGS), ("library_hashes", {}),
                            ("llama_commit", "b" * 40), ("gguf_hashes", self.identity)):
            patch = mock.patch.object(campaign, name, return_value=value)
            patch.start()
            self.addCleanup(patch.stop)

        self.build = self.root / "build"
        (self.build / "bin").mkdir(parents=True)
        (self.build / "bin/moe-streamed-capture").write_bytes(b"binary")
        self.resident = self.root / "resident"
        # What the two tools record about the model file they loaded.
        self.model = {"bytes": 18, "sha256": self.identity["checkpoint_sha256"]}
        tokens = {"vocab_size": 12, "bos_token_id": 1, "prompt_token_ids": PROMPT,
                  "teacher_forced_token_ids": CONTINUATION}
        for arm in ("resident", "2", "512"):
            for case in CASES:
                directory = self.root / arm / case
                directory.mkdir(parents=True)
                for step in STEPS:
                    (directory / f"row-{step}.bin").write_bytes(row(step))
                if arm == "resident":
                    (directory / "rendered.txt").write_bytes(f"Rendered {case}".encode())
                    campaign.write_json(directory / "tokens.json", tokens)
                else:
                    campaign.write_json(directory / "fed.json", {
                        "vocab_size": 12, "prompt_token_ids": PROMPT,
                        "continuation_token_ids": CONTINUATION})
            if arm != "resident":
                campaign.write_json(self.root / arm / "stream.json", {
                    "cache_slots": int(arm), "model": dict(self.model), "threads": 1})
        (self.resident / "chat-template.jinja").write_bytes(TEMPLATE)
        self.write_inputs()

        self.earlier = self.root / "earlier.json"
        campaign.write_json(self.earlier, {
            "schema": "xllama-moe-parity-preparation-v1",
            "source": {"llama_commit": "c" * 40},
            "checkpoint": {"sha256": self.identity["checkpoint_sha256"]},
            **{key: self.identity[key] for key in ("template_sha256", "tokenizer_sha256", "vocab_sha256")},
            "execution": {"threads": 1, "context": 512, "n_batch": 512, "n_ubatch": 512,
                          "cache_slots": [2, 512], "prompt_tokens_max": 128,
                          "reference_rows_after_feeding": STEPS},
            "comparison": {"max_abs_diff": 0, "nmse": 0, "top_k": 10, "top_k_min": 1,
                           "same_top_token": True, "reject_nonfinite": True},
            "resident_reference": {"bos_origin": "fixture"},
            "cases": [{"id": case, **tokens, "prompt_sha256": digest(case.encode()),
                       "rendered_prompt_sha256": digest(f"Rendered {case}".encode()),
                       "resident_row_sha256_by_fed_tokens": {str(step): "0" * 64 for step in STEPS}}
                      for case in CASES],
        })
        self.declaration = self.root / "declaration.json"

    def write_inputs(self, **changes):
        campaign.write_json(self.resident / "inputs.json", {
            "model": dict(self.model), "threads": 1,
            "prompts": {case: digest(case.encode()) for case in CASES}, **changes})

    def declare(self, threads=1):
        campaign.declare(argparse.Namespace(
            declaration=self.earlier, resident=self.resident, build=self.build,
            candidate=CANDIDATE, output=self.declaration, threads=threads))

    def seal(self):
        with mock.patch("builtins.print"):
            campaign.seal(argparse.Namespace(
                declaration=self.declaration, resident=self.resident, build=self.build,
                candidate=CANDIDATE, output=self.root / "sealed", checkpoint=self.root / "unused",
                streamed_2=self.root / "2", streamed_512=self.root / "512", kernel_review="fixture"))

    def verify(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/verify-moe-parity.py"), str(self.declaration),
             str(self.resident), "--streamed-2", str(self.root / "2"),
             "--streamed-512", str(self.root / "512"),
             "--receipt", str(self.root / "sealed/receipt.json")],
            capture_output=True, text=True, check=False)
        return result.returncode, json.loads(result.stdout)

    def test_equal_captures_pass_and_every_pair_is_compared(self):
        self.declare()
        self.seal()
        code, report = self.verify()
        self.assertEqual(code, 0, report)
        self.assertEqual((report["resident_rows"], len(report["pairs"])), (24, 48))

    def test_four_workers_must_match_both_captures_and_resident(self):
        self.write_inputs(threads=4)
        with self.assertRaisesRegex(SystemExit, "threads"):
            self.declare()
        self.declare(threads=4)
        for arm in ("2", "512"):
            with self.assertRaisesRegex(SystemExit, "threads"):
                self.seal()
            path = self.root / arm / "stream.json"
            campaign.write_json(path, {**campaign.read_json(path), "threads": 4})
        self.seal()
        self.assertEqual(campaign.read_json(self.root / "sealed/receipt.json")["cpu_settings"]["threads"], 4)
        self.assertEqual(self.verify()[0], 0)

    def test_missing_and_invalid_thread_records_fail_closed(self):
        for value in (None, True, 1.0, "1", 0):
            self.write_inputs(threads=value)
            with self.subTest(value=value), self.assertRaisesRegex(SystemExit, "threads"):
                self.declare()

    def test_a_divergent_row_is_a_numerical_failure(self):
        self.declare()
        (self.root / "512/code-en/row-5.bin").write_bytes(row(6))
        self.seal()
        code, report = self.verify()
        self.assertEqual(code, 1, report)
        self.assertEqual([(pair["case"], pair["step"], pair["cache_slots"])
                          for pair in report["pairs"] if pair["status"] == "FAIL"],
                         [("code-en", 5, 512)])

    def test_sidecars_record_what_was_fed_not_what_was_declared(self):
        self.declare()
        path = self.root / "2/prose-it/fed.json"
        campaign.write_json(path, {**campaign.read_json(path),
                                   "continuation_token_ids": CONTINUATION[::-1]})
        self.seal()
        code, report = self.verify()
        self.assertEqual((code, report["status"]), (2, "INVALID_INPUT"))

    def test_a_new_pin_cannot_change_the_questions(self):
        path = self.resident / "greeting-ru/tokens.json"
        campaign.write_json(path, {**campaign.read_json(path),
                                   "teacher_forced_token_ids": CONTINUATION[::-1]})
        with self.assertRaisesRegex(SystemExit, "teacher_forced_token_ids differs"):
            self.declare()
        self.assertFalse(self.declaration.exists())

    def test_declare_refuses_export_of_another_model_file(self):
        self.write_inputs(model={**self.model, "sha256": "9" * 64})
        with self.assertRaisesRegex(SystemExit, "another model file"):
            self.declare()
        self.assertFalse(self.declaration.exists())

    def test_declare_refuses_export_without_recorded_inputs(self):
        (self.resident / "inputs.json").unlink()
        with self.assertRaisesRegex(SystemExit, "inputs.json"):
            self.declare()
        self.assertFalse(self.declaration.exists())

    def test_declare_refuses_export_of_another_prompt_file(self):
        self.write_inputs(prompts={case: "8" * 64 for case in CASES})
        with self.assertRaisesRegex(SystemExit, "another prompt file"):
            self.declare()
        self.assertFalse(self.declaration.exists())

    def test_seal_refuses_capture_of_another_model_file(self):
        self.declare()
        campaign.write_json(self.root / "512/stream.json", {
            "cache_slots": 512, "model": {**self.model, "sha256": "9" * 64}})
        with self.assertRaisesRegex(SystemExit, "another model file"):
            self.seal()
        self.assertFalse((self.root / "sealed/receipt.json").exists())

    def prepare_unbound(self):
        preparation = campaign.read_json(ROOT / "bench/moe-streaming/parity-preparation.json")
        self.checkpoint = self.root / "fixture.gguf"
        self.checkpoint.write_bytes(b"fixture checkpoint")
        preparation["checkpoint"].update(bytes=self.checkpoint.stat().st_size,
                                         sha256=self.identity["checkpoint_sha256"])
        preparation["template_sha256"] = self.identity["template_sha256"]
        for case in preparation["cases"]:
            prompt = self.root / case["prompt"]
            prompt.parent.mkdir(exist_ok=True)
            prompt.write_bytes(case["id"].encode())
            case["prompt_sha256"] = digest(prompt.read_bytes())
        self.preparation = self.root / "preparation.json"
        campaign.write_json(self.preparation, preparation)
        (self.build / "bin/moe-resident-reference").write_bytes(b"resident binary")
        return argparse.Namespace(declaration=self.preparation, resident=self.resident,
                                  build=self.build, candidate=CANDIDATE,
                                  output=self.declaration, checkpoint=self.checkpoint)

    def test_freeze_initial_reference_then_compare_all_pairs(self):
        args = self.prepare_unbound()
        original = self.preparation.read_bytes()
        campaign.freeze_reference(args)
        result = campaign.read_json(self.declaration)
        self.assertEqual(self.preparation.read_bytes(), original)
        self.assertEqual(result["source"]["upstream_candidate_commit"], CANDIDATE)
        self.assertEqual(result["source"]["preparation_sha256"], digest(original))
        self.assertEqual(result["execution"]["reference_rows_after_feeding"], STEPS)
        self.assertEqual(result["tokenizer_sha256"], self.identity["tokenizer_sha256"])
        self.assertEqual(result["cases"][0]["prompt_token_ids"], PROMPT)
        self.assertEqual(result["cases"][0]["teacher_forced_token_ids"], CONTINUATION)
        self.assertEqual(result["results"]["full_checkpoint_parity"], "NOT_RUN")
        self.assertEqual(result["results"]["resident_rows"], 24)
        self.assertIsNone(result["results"]["model_runs"])
        self.seal()
        code, report = self.verify()
        self.assertEqual(code, 0, report)
        self.assertEqual((report["resident_rows"], len(report["pairs"])), (24, 48))

    def test_freeze_refuses_already_bound_preparation(self):
        args = self.prepare_unbound()
        preparation = campaign.read_json(self.preparation)
        preparation["cases"][0]["prompt_token_ids"] = PROMPT
        campaign.write_json(self.preparation, preparation)
        with self.assertRaisesRegex(SystemExit, "unbound"):
            campaign.freeze_reference(args)
        self.assertFalse(self.declaration.exists())

    def test_freeze_refuses_wrong_checkpoint(self):
        args = self.prepare_unbound()
        self.checkpoint.write_bytes(b"wrong size")
        with self.assertRaisesRegex(SystemExit, "checkpoint size"):
            campaign.freeze_reference(args)
        self.assertFalse(self.declaration.exists())

    def test_freeze_refuses_changed_prompt(self):
        args = self.prepare_unbound()
        (self.root / "prompts/greeting-ru.txt").write_bytes(b"changed")
        with self.assertRaisesRegex(SystemExit, "prompt SHA-256"):
            campaign.freeze_reference(args)
        self.assertFalse(self.declaration.exists())

    def test_freeze_refuses_export_rendered_from_another_prompt(self):
        args = self.prepare_unbound()
        (self.resident / "greeting-ru/rendered.txt").write_bytes(b"Rendered something else")
        with self.assertRaisesRegex(SystemExit, "rendered prompt"):
            campaign.freeze_reference(args)
        self.assertFalse(self.declaration.exists())

    def test_freeze_refuses_export_of_another_model_file(self):
        args = self.prepare_unbound()
        self.write_inputs(model={**self.model, "sha256": "9" * 64})
        with self.assertRaisesRegex(SystemExit, "another model file"):
            campaign.freeze_reference(args)
        self.assertFalse(self.declaration.exists())

    def test_freeze_refuses_export_of_another_prompt_file(self):
        args = self.prepare_unbound()
        self.write_inputs(prompts={case: "8" * 64 for case in CASES})
        with self.assertRaisesRegex(SystemExit, "another prompt file"):
            campaign.freeze_reference(args)
        self.assertFalse(self.declaration.exists())

    def test_freeze_refuses_nonfinite_resident_row(self):
        args = self.prepare_unbound()
        path = self.resident / "greeting-ru/row-1.bin"
        path.write_bytes(struct.pack("<12f", *([float("nan")] * 12)))
        with self.assertRaisesRegex(SystemExit, "nonfinite"):
            campaign.freeze_reference(args)
        self.assertFalse(self.declaration.exists())

    def test_freeze_refuses_invalid_token_id(self):
        args = self.prepare_unbound()
        path = self.resident / "greeting-ru/tokens.json"
        data = campaign.read_json(path)
        data["teacher_forced_token_ids"][0] = True
        campaign.write_json(path, data)
        with self.assertRaisesRegex(SystemExit, "valid token IDs"):
            campaign.freeze_reference(args)
        self.assertFalse(self.declaration.exists())

    def test_freeze_does_not_replace_existing_declaration(self):
        args = self.prepare_unbound()
        self.declaration.write_bytes(b"frozen")
        with self.assertRaisesRegex(SystemExit, "already exists"):
            campaign.freeze_reference(args)
        self.assertEqual(self.declaration.read_bytes(), b"frozen")

    def test_freeze_refuses_preparation_with_parity_result(self):
        args = self.prepare_unbound()
        preparation = campaign.read_json(self.preparation)
        preparation["results"]["full_checkpoint_parity"] = "PASS"
        campaign.write_json(self.preparation, preparation)
        with self.assertRaisesRegex(SystemExit, "unbound"):
            campaign.freeze_reference(args)
        self.assertFalse(self.declaration.exists())

    def test_freeze_refuses_mismatched_checkpoint_hash(self):
        args = self.prepare_unbound()
        self.identity["checkpoint_sha256"] = "f" * 64
        with self.assertRaisesRegex(SystemExit, "checkpoint SHA-256"):
            campaign.freeze_reference(args)
        self.assertFalse(self.declaration.exists())

    def test_freeze_refuses_duplicate_preparation_keys(self):
        args = self.prepare_unbound()
        raw = self.preparation.read_text().replace(
            '"model_runs": 0,', '"model_runs": 1, "model_runs": 0,')
        self.preparation.write_text(raw)
        with self.assertRaisesRegex(SystemExit, "duplicate JSON key"):
            campaign.freeze_reference(args)
        self.assertFalse(self.declaration.exists())

    def test_freeze_refuses_unexpected_case_directory(self):
        args = self.prepare_unbound()
        (self.resident / "extra").mkdir()
        with self.assertRaisesRegex(SystemExit, "four declared case directories"):
            campaign.freeze_reference(args)
        self.assertFalse(self.declaration.exists())

    def test_captures_cannot_be_swapped(self):
        self.declare()
        campaign.write_json(self.root / "2/stream.json", {"cache_slots": 512})
        with self.assertRaisesRegex(SystemExit, "not the 2-slot capture"):
            self.seal()


if __name__ == "__main__":
    unittest.main()
