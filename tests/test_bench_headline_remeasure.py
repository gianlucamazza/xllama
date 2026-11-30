#!/usr/bin/env python3
"""Release headline remeasure: protocol block -> bench-xbox-ort.sh arguments.

Every headline row must reproduce the invocation used for
bench/results/2026-11-27-v1110-remeasure, and the driver must refuse to run
without its package guard, hardware declaration or a fresh output directory.
No console is contacted.
"""

import copy
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASH = os.environ.get("BASH") or shutil.which("bash")
SPEC = importlib.util.spec_from_file_location(
    "headline_remeasure", ROOT / "scripts/headline_remeasure.py"
)
headline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(headline)

OUT = "bench/results/2026-11-27-v1110-remeasure"
PFN = "GianlucaMazza.xllama_1.11.0.2203_x64__pj67f1fcj4n14"
COMMON = ["--hardware", "xbox-series-s", "--threads", "6", "--runs", "4"]
# The v1.11.0 remeasure invocations, per row, as its driver ran them.
V1110 = {
    "lfm25-230m-qad-q40-cpu-t6-eog": [
        "lfm25-230m", *COMMON, "--ctx", "2048", "--n-predict", "512",
        "--max-length", "0", "--ignore-eog",
    ],
    "lfm25-350m-qad-q40-cpu-t6-eog": [
        "lfm25-350m", *COMMON, "--ctx", "2048", "--n-predict", "512",
        "--max-length", "0", "--ignore-eog",
    ],
    "lfm25-1.2b-qad-q40-d3d12-g99-eog": [
        "lfm25-1.2b-instruct", *COMMON, "--ctx", "2048", "--n-predict", "256",
        "--max-length", "0", "--ignore-eog", "--gpu-layers", "99",
    ],
    "lfm25-1.2b-qad-q40-cpu-t6-eog": [
        "lfm25-1.2b-instruct", *COMMON, "--ctx", "2048", "--n-predict", "256",
        "--max-length", "0", "--ignore-eog",
    ],
    "qwen25-coder-1.5b-q4km-cpu-t6-ctx4096-eog": [
        "qwen25-coder-1.5b", *COMMON, "--ctx", "4096", "--n-predict", "512",
        "--max-length", "0", "--ignore-eog",
    ],
    "lfm2-2.6b-q4km-cpu-t6-eog": [
        "lfm2-2.6b", *COMMON, "--ctx", "2048", "--n-predict", "512",
        "--max-length", "0", "--ignore-eog",
    ],
}


def load_policy() -> dict:
    return json.loads((ROOT / "bench/benchmark-summary.json").read_text(encoding="utf-8"))


class HeadlinePlanTests(unittest.TestCase):
    def test_every_headline_row_reproduces_the_v1110_invocation(self):
        planned = dict(headline.plan(load_policy(), "xbox-series-s", OUT))
        self.assertEqual(set(planned), set(V1110))
        for name, expected in V1110.items():
            with self.subTest(row=name):
                self.assertEqual(planned[name], [*expected, "--out", f"{OUT}/{name}.csv"])

    def test_headline_rows_are_the_published_selectors(self):
        # The row name is the selector's source file name, so the out-dir CSVs
        # replace the published ones by changing only the directory.
        # All headline rows come from one release remeasure directory.
        dirs = set()
        for spec in load_policy()["rows"]:
            if "protocol" in spec:
                with self.subTest(source=spec["source"]):
                    source = Path(spec["source"])
                    self.assertIn(source.stem, V1110)
                    self.assertRegex(source.parent.name, r"^\d{4}-\d{2}-\d{2}-v\d+-remeasure$")
                    dirs.add(source.parent.name)
        self.assertEqual(len(dirs), 1, dirs)

    def test_hardware_must_match_the_headline_rows(self):
        with self.assertRaisesRegex(ValueError, "differs"):
            headline.plan(load_policy(), "xbox-series-x", OUT)

    def test_malformed_protocol_blocks_are_rejected(self):
        def mutate(edit):
            policy = copy.deepcopy(load_policy())
            row = next(spec for spec in policy["rows"] if "protocol" in spec)
            edit(policy, row)
            return policy

        cases = {
            "extra key": lambda p, r: r["protocol"].update(threads=8),
            "missing key": lambda p, r: r["protocol"].pop("gpu_layers"),
            "model drift": lambda p, r: r["protocol"].update(model="lfm25-350m-x"),
            "string ctx": lambda p, r: r["protocol"].update(ctx="2048"),
            "negative gpu": lambda p, r: r["protocol"].update(gpu_layers=-1),
            "no common": lambda p, r: p.pop("headline_protocol"),
            "bool runs": lambda p, r: p["headline_protocol"].update(runs=True),
        }
        for label, edit in cases.items():
            with self.subTest(case=label), self.assertRaises(ValueError):
                headline.plan(mutate(edit), "xbox-series-s", OUT)

    def test_idle_sample_uses_cpu_and_every_gpu_engine(self):
        gate = load_policy()["headline_protocol"]["idle_gate"]
        fixture = json.loads((ROOT / "tests/fixtures/systemperf_sample.json").read_text())
        self.assertEqual(headline.idle_sample(fixture, gate), (False, 42, 0.7))
        quiet = copy.deepcopy(fixture)
        quiet["CpuLoad"] = 1
        self.assertEqual(headline.idle_sample(quiet, gate), (True, 1, 0.7))
        quiet["GPUData"]["AvailableAdapters"][0]["EnginesUtilization"][3] = 10.5
        self.assertFalse(headline.idle_sample(quiet, gate)[0])


@unittest.skipUnless(BASH, "Bash runtime unavailable on this host")
class HeadlineDriverTests(unittest.TestCase):
    def run_driver(self, *args, pfn=PFN):
        env = dict(os.environ)
        for name in ("XBOX_IP", "XBOX_USER", "XBOX_PASS", "XLLAMA_EXPECTED_PFN"):
            env.pop(name, None)
        if pfn is not None:
            env["XLLAMA_EXPECTED_PFN"] = pfn
        return subprocess.run(
            [BASH, str(ROOT / "scripts/bench-headline-remeasure.sh"), *args],
            cwd=ROOT, env=env, text=True, capture_output=True, timeout=20,
        )

    def test_dry_run_prints_the_planned_invocations(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "new")
            result = self.run_driver("--hardware", "xbox-series-s", "--dry-run", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(Path(out).exists())
        lines = [l for l in result.stdout.splitlines() if l.startswith("HEADLINE ")]
        self.assertEqual(len(lines), len(V1110))
        for name, expected in V1110.items():
            self.assertIn(
                f"HEADLINE {name} scripts/bench-xbox-ort.sh "
                + " ".join([*expected, "--out", f"{out}/{name}.csv"]),
                lines,
            )

    def test_refuses_missing_guard_hardware_or_existing_out_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            fresh = str(Path(tmp) / "new")
            cases = {
                "XLLAMA_EXPECTED_PFN": self.run_driver(
                    "--hardware", "xbox-series-s", "--dry-run", fresh, pfn=None),
                "--hardware": self.run_driver("--dry-run", fresh),
                "already exists": self.run_driver("--hardware", "xbox-series-s", "--dry-run", tmp),
                "differs": self.run_driver("--hardware", "xbox-series-x", "--dry-run", fresh),
            }
            for needle, result in cases.items():
                with self.subTest(case=needle):
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(needle, result.stderr)


if __name__ == "__main__":
    unittest.main()
