# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""The #778 four-column control verifier passes only on the full frozen prompt set."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/research/evidence/2026-12-01-adr0010-control-c4-q4_0"
VERIFY = EVIDENCE / "verify.py"
PROMPTS = [f"t{i:02d}" for i in range(1, 17)]
DUMP = b"\x00\x00\x80\x3f" * 2  # one position, vocab 2, fp32
LOG = "[xllama] d3d12: prefill_columns=4\n[xllama] d3d12: 1 graph_compute calls, 2 dispatches, 186 c4 dispatches\n"


class C4ControlVerifyTests(unittest.TestCase):
    def run_verify(self, ref_ids, dump_ids=PROMPTS):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        positions = d / "console-gpu-c4" / "positions"
        logs = d / "console-gpu-c4" / "logs"
        positions.mkdir(parents=True)
        logs.mkdir(parents=True)
        for pid in dump_ids:
            (positions / f"{pid}.bin.positions.bin").write_bytes(DUMP)
            (positions / f"{pid}.bin.positions.json").write_text(
                json.dumps({"positions": [0], "vocab_size": 2}))
            (logs / f"{pid}-dist.log").write_text(LOG)
        digest = hashlib.sha256(DUMP).hexdigest()
        (d / "ref-hashes.json").write_text(
            json.dumps({"console-gpu": {pid: digest for pid in ref_ids}}))
        proc = subprocess.run([sys.executable, str(VERIFY), str(d)],
                              capture_output=True, text=True)
        receipt = json.loads((d / "receipt.json").read_text())
        return proc, receipt

    def test_full_reference_passes(self):
        proc, receipt = self.run_verify(PROMPTS)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(receipt["verdict"], "PASS")
        self.assertEqual(receipt["identical"], 16)
        self.assertNotIn("reference_errors", receipt)

    def test_empty_reference_fails(self):
        proc, receipt = self.run_verify([])
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(receipt["verdict"], "FAIL")
        self.assertIn("no hash for t01", receipt["reference_errors"][0])
        self.assertIn("FAIL: reference has no hash", proc.stderr)

    def test_partial_reference_fails(self):
        proc, receipt = self.run_verify(PROMPTS[:15])
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(receipt["verdict"], "FAIL")
        self.assertEqual(len(receipt["rows"]), 16)
        self.assertIn("t16", receipt["reference_errors"][0])

    def test_unexpected_reference_prompt_fails(self):
        proc, receipt = self.run_verify(PROMPTS + ["t17"])
        self.assertEqual(proc.returncode, 1)
        self.assertIn("unexpected prompts t17", receipt["reference_errors"][0])

    def test_missing_dump_fails(self):
        proc, receipt = self.run_verify(PROMPTS, dump_ids=PROMPTS[:15])
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(receipt["identical"], 15)

    def test_committed_reference_holds_the_full_set(self):
        ref = json.loads((EVIDENCE.parent / "2026-11-30-adr0010-control-lfm25-1.2b-rerun"
                          / "dump-hashes.json").read_text())["console-gpu"]
        self.assertEqual(sorted(ref), PROMPTS)


if __name__ == "__main__":
    unittest.main()
