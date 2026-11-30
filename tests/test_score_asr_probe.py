# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Tests for scripts/score-asr-probe.py (asr.flag probe scoring)."""

import importlib.util
import json
import tempfile
import unittest
import wave
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "score_asr_probe", Path(__file__).resolve().parent.parent / "scripts" / "score-asr-probe.py"
)
sap = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sap)


def _result(clips, status="ok"):
    return {"model": "m", "status": status, "load_ms": 10.0,
            "final": {"peak_ws_mb": 700, "gpu_current_mb": 0}, "clips": clips}


def _clip(text, runs):
    return {"file": "asr-clip0.wav", "bytes": 1, "text": text,
            "runs": [{"run_index": i, "process_ms": p, "generate_ms": g, "tokens": 5}
                     for i, (p, g) in enumerate(runs)]}


class NormaliseTest(unittest.TestCase):
    def test_case_punctuation_and_honorifics(self):
        self.assertEqual(sap.normalise("Mr. Quilter's manner, Dr. No!"),
                         ["mister", "quilter's", "manner", "doctor", "no"])

    def test_quotes_and_hyphens(self):
        self.assertEqual(sap.normalise('a "up-guards" b'), ["a", "up", "guards", "b"])


class WordErrorsTest(unittest.TestCase):
    def test_identical(self):
        self.assertEqual(sap.word_errors(["a", "b"], ["a", "b"]), 0)

    def test_sub_ins_del(self):
        self.assertEqual(sap.word_errors(["a", "b", "c"], ["a", "x", "c", "d"]), 2)
        self.assertEqual(sap.word_errors(["a", "b"], []), 2)


class ScoreTest(unittest.TestCase):
    def test_warmup_run_excluded_from_rtf(self):
        # run 0 is slow (warm-up); runs 1..3 take 1 s each on a 2 s clip.
        res = _result([_clip("hello world", [(5000, 5000), (500, 500), (400, 600), (600, 400)])])
        out = sap.score(res, [2.0], ["Hello, world."])
        self.assertEqual(out["clips"][0]["measured_runs"], 3)
        self.assertAlmostEqual(out["median_rtf"], 0.5)
        self.assertEqual(out["corpus_wer"], 0.0)
        self.assertEqual(out["peak_ws_mb"], 700)

    def test_convert_time_counts_and_clip_fields_pass_through(self):
        clip = _clip("a", [(9, 9), (100, 300), (100, 300)])
        for run in clip["runs"]:
            run["convert_ms"] = 100.0
        clip.update(source_seconds=2.0, active_seconds=1.5, has_speech=True)
        out = sap.score(_result([clip]), [2.0], None)
        # (100 convert + 100 process + 300 generate) ms on 2 s of audio.
        self.assertAlmostEqual(out["median_rtf"], 0.25)
        row = out["clips"][0]
        self.assertEqual(row["has_speech"], True)
        self.assertEqual(row["active_seconds"], 1.5)
        self.assertAlmostEqual(row["median_convert_ms"], 100.0)

    def test_single_run_is_used_when_no_measured_runs(self):
        res = _result([_clip("a", [(1000, 1000)])])
        self.assertAlmostEqual(sap.score(res, [4.0], None)["median_rtf"], 0.5)

    def test_count_mismatch_is_an_error(self):
        with self.assertRaises(ValueError):
            sap.score(_result([_clip("a", [(1, 1)])]), [1.0, 2.0], None)

    def test_error_status_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            wav = d / "c.wav"
            with wave.open(str(wav), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(b"\0\0" * 16000)
            res = d / "r.json"
            res.write_text(json.dumps(_result([_clip("a", [(1, 1)])], status="error:x")))
            self.assertEqual(sap.main([str(res), "--clips", str(wav)]), 1)

    def test_partial_error_result_is_reported_not_scored(self):
        # The probe failed on the first clip: one clip entry, no runs, five
        # WAV files uploaded. The scorer reports the error instead of raising.
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            wavs = []
            for i in range(2):
                wav = d / f"c{i}.wav"
                with wave.open(str(wav), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(16000)
                    w.writeframes(b"\0\0" * 16000)
                wavs.append(str(wav))
            partial = _result([_clip("", [])], status="error:OgaCreateGenerator: x")
            partial["after_load"] = {"peak_ws_mb": 348, "gpu_current_mb": 202}
            del partial["final"]
            res = d / "r.json"
            res.write_text(json.dumps(partial))
            out = d / "s.json"
            self.assertEqual(sap.main([str(res), "--clips", *wavs, "--out", str(out)]), 1)
            scored = json.loads(out.read_text())
            self.assertEqual(scored["status"], "error:OgaCreateGenerator: x")
            self.assertEqual(scored["peak_ws_mb"], 348)
            self.assertEqual(scored["gpu_current_mb"], 202)
            self.assertNotIn("median_rtf", scored)


if __name__ == "__main__":
    unittest.main()
