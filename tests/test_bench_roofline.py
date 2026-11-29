#!/usr/bin/env python3
"""Tests for scripts/bench_roofline.py and the hardware-peaks coherence check."""

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_roofline as rl  # noqa: E402

SPEC = importlib.util.spec_from_file_location("check_coherence", ROOT / "scripts/check-coherence.py")
COHERENCE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(COHERENCE)
GEN_SPEC = importlib.util.spec_from_file_location(
    "generate_benchmark_summary", ROOT / "scripts/generate-benchmark-summary.py"
)
GENERATOR = importlib.util.module_from_spec(GEN_SPEC)
assert GEN_SPEC.loader is not None
GEN_SPEC.loader.exec_module(GENERATOR)


MEASURED_SOURCE = "bench/results/x.csv"


def entry(value, unit, kind, source="docs/x.md"):
    if kind == "measured" and source == "docs/x.md":
        source = MEASURED_SOURCE
    return {"value": value, "unit": unit, "kind": kind, "source": source, "note": ""}


def sku(label, tag, values):
    paths = {}
    for path, (unit, kind) in rl.PATHS.items():
        value = values.get(path)
        paths[path] = (
            entry(value, unit, kind) if value is not None else entry(None, unit, "NOT_MEASURED", None)
        )
    return {"label": label, "host_tags": [tag], "paths": paths}


PEAKS = {
    "schema_version": 1,
    "skus": {
        "series-s": sku(
            "Series S",
            "xbox-series-s",
            {"dram_nominal": 200, "cpu_read_measured": 25.0, "gpu_read_measured": 100.0},
        ),
        "series-x": sku("Series X", "xbox-series-x", {}),
    },
}

SHA = "c" * 64
PINNED = "2026-09-01T00:00:00Z"
BINDING = {"catalogue": "m1", "sha256": SHA, "pinned": PINNED}
MANIFEST = {
    "models": [
        {
            "name": "m1",
            "files": [
                {"filename": "LICENSE", "role": "licence", "approx_bytes": 10, "sha256": "d" * 64},
                {"filename": "M1-QAD-Q4_0.gguf", "approx_bytes": 400_000_000, "sha256": SHA},
            ],
        },
        {"name": "onnx", "files": [{"filename": "model.onnx", "approx_bytes": 5, "sha256": SHA}]},
    ]
}


def sidecar(**over):
    data = {
        "schema_version": 1, "model": "m1", "model_bytes": 123_000_000,
        "model_sha256": SHA, "quant": "Q4_0", "build": "1.0.0.1",
        "hardware": "xbox-series-s", "n_ctx": 2048, "prompt_sha256": "b" * 64,
        "sampling": {}, "warmup_runs": 1, "recorded_runs": 3,
        "thermal_rule": "idle gate", "ambient_c": 21.0,
        "power": {"wattmeter": "w", "sample_interval_ms": 1000, "idle_w": 1.0,
                  "prefill_w": 2.0, "decode_w": 2.0},
    }
    data.update(over)
    return data


def row(**over):
    base = {
        "label": "M",
        "quant": "Q4_0",
        "backend_label": "llama.cpp CPU",
        "backend_key": "llama",
        "decode": 50.0,
        "hosts": {"xbox-series-s-t6"},
        "csv_backends": {"cpu"},
        "csv_models": {"m1"},
        "csv_quants": {"Q4_0"},
        "csv_dates": {"2026-10-01T00:00:00Z", "2026-10-01T00:05:00Z"},
        "weights": dict(BINDING),
        "sidecar": None,
    }
    base.update(over)
    return base


def derive(**over):
    return rl.roofline_row(row(**over), PEAKS, MANIFEST)


class PureFunctions(unittest.TestCase):
    def test_bytes_per_token_is_the_file_size_or_none(self):
        self.assertEqual(rl.bytes_per_token(123), 123)
        for bad in (None, 0, -1, 1.5, True, "12"):
            self.assertIsNone(rl.bytes_per_token(bad), bad)

    def test_weight_gbs_and_fraction(self):
        self.assertAlmostEqual(rl.weight_gbs(400_000_000, 50.0), 20.0)
        self.assertIsNone(rl.weight_gbs(None, 50.0))
        self.assertIsNone(rl.weight_gbs(400_000_000, 0.0))
        self.assertAlmostEqual(rl.fraction(20.0, {"value": 25.0}), 0.8)
        self.assertIsNone(rl.fraction(20.0, {"value": None}))
        self.assertIsNone(rl.fraction(None, {"value": 25.0}))

    def test_cpu_row_uses_cpu_ceiling_and_dram(self):
        out = derive()
        self.assertEqual((out["sku"], out["path"]), ("series-s", "cpu"))
        self.assertAlmostEqual(out["gbs"], 20.0)
        self.assertAlmostEqual(out["fractions"]["cpu_read_measured"], 0.8)
        self.assertAlmostEqual(out["fractions"]["dram_nominal"], 0.1)
        self.assertNotIn("gpu_read_measured", out["fractions"])
        self.assertEqual(out["reason"], "")
        self.assertEqual(out["bytes_source"], "catalogue:m1 cccccccc")

    def test_gpu_row_uses_gpu_ceiling(self):
        out = derive(csv_backends={"d3d12"})
        self.assertEqual(out["path"], "gpu")
        self.assertAlmostEqual(out["fractions"]["gpu_read_measured"], 0.2)
        dml = derive(backend_key="dml", csv_backends={"ort-genai-dml"})
        self.assertEqual(dml["path"], "gpu")

    def test_null_ceiling_leaves_dram_fraction(self):
        peaks = copy.deepcopy(PEAKS)
        peaks["skus"]["series-s"]["paths"]["cpu_read_measured"] = entry(None, "GB/s", "NOT_MEASURED", None)
        out = rl.roofline_row(row(), peaks, MANIFEST)
        self.assertIsNone(out["fractions"]["cpu_read_measured"])
        self.assertAlmostEqual(out["fractions"]["dram_nominal"], 0.1)
        self.assertEqual(out["reason"], "CPU read ceiling not measured")

    def test_fail_closed_without_bytes(self):
        out = derive(weights=None)
        self.assertIsNone(out["gbs"])
        self.assertEqual(out["fractions"], {})
        self.assertIn("no sidecar or catalogue", out["reason"])

    def test_backend_conflict_and_unknown_backend(self):
        out = derive(backend_key="dml", csv_backends={"ort-genai-cpu"})
        self.assertIsNone(out["path"])
        self.assertIn("disagrees", out["reason"])
        out = derive(csv_backends={"vulkan"})
        self.assertIn("unknown backend", out["reason"])

    def test_exclusion_reason_wins(self):
        out = derive(roofline_exclude="MoE")
        self.assertIsNone(out["gbs"])
        self.assertEqual(out["reason"], "MoE")

    def test_sku_separation(self):
        self.assertIsNone(derive(hosts={"linux-i7-1165g7"}))
        self.assertIsNone(derive(hosts=set()))
        x = derive(hosts={"xbox-series-x-declared"})
        self.assertEqual(x["sku"], "series-x")
        self.assertEqual(x["fractions"], {"cpu_read_measured": None, "dram_nominal": None})
        self.assertIn("not measured", x["reason"])
        mixed = derive(hosts={"xbox-series-s", "xbox-series-x"})
        self.assertIn("more than one SKU", mixed["reason"])
        self.assertIsNone(rl.sku_for_host("xbox-series-sx", PEAKS))

    def test_markdown_omits_host_rows_and_never_prints_zero(self):
        text = rl.roofline_markdown(
            [row(label="Console"), row(label="Host", hosts={"linux"}), row(label="NoBytes", weights=None)],
            PEAKS,
            MANIFEST,
        )
        self.assertIn("| Console |", text)
        self.assertNotIn("| Host |", text)
        self.assertIn("Weight GB/s (file bytes × tok/s)", text)
        no_bytes = next(line for line in text.splitlines() if line.startswith("| NoBytes"))
        self.assertIn("| — | — | — | — | — |", no_bytes)
        self.assertIn("80%", text)


class WeightBytes(unittest.TestCase):
    def test_catalogue_pin_gives_exact_bytes_and_provenance(self):
        size, source, reason = rl.weight_bytes(row(), "series-s", PEAKS, MANIFEST)
        self.assertEqual((size, source, reason), (400_000_000, "catalogue:m1 cccccccc", ""))

    def test_catalogue_fail_closed(self):
        cases = [
            ("not the CSV model", dict(csv_models={"m2"})),
            ("no entry", dict(csv_models={"m2"}, weights={**BINDING, "catalogue": "m2"})),
            ("single GGUF", dict(csv_models={"onnx"}, csv_quants={"int4"},
                                 weights={**BINDING, "catalogue": "onnx"})),
            ("CSV quant", dict(csv_quants={"Q4_K_M"})),
            ("sha256 differs", dict(weights={**BINDING, "sha256": "e" * 64})),
            ("no sidecar or catalogue", dict(weights=None)),
            ("no sidecar or catalogue", dict(weights={"catalogue": "m1"})),
            ("disagree", dict(csv_models={"m1", "m2"})),
            ("precedes the catalogue pin", dict(csv_dates={"2026-08-31T23:59:59Z", "2026-10-01T00:00:00Z"})),
            ("not an ISO-8601", dict(csv_dates={"2026-10-01 00:00"})),
            ("no UTC pinned", dict(weights={**BINDING, "pinned": "2026-09-01"})),
        ]
        for want, over in cases:
            size, source, reason = rl.weight_bytes(row(**over), "series-s", PEAKS, MANIFEST)
            self.assertIsNone(size, want)
            self.assertEqual(source, "", want)
            self.assertIn(want, reason)

    def test_quant_is_the_exact_file_name_suffix(self):
        self.assertTrue(rl.quant_matches_file("Q4_0", "M1-QAD-Q4_0.gguf"))
        self.assertTrue(rl.quant_matches_file("UD-IQ3_S", "LFM2.5-8B-A1B-UD-IQ3_S.gguf"))
        self.assertTrue(rl.quant_matches_file("q8_0", "nomic-embed-text-v2-moe-q8_0.gguf"))
        self.assertFalse(rl.quant_matches_file("Q4_0", "M1-Q4_0-QAD.gguf"))
        self.assertFalse(rl.quant_matches_file("Q4_0", "M1-Q4_0_4_8.gguf"))
        self.assertFalse(rl.quant_matches_file("Q4_K", "M1-Q4_K_M.gguf"))
        self.assertFalse(rl.quant_matches_file("", "M1-Q4_0.gguf"))

    def test_pin_time_is_inclusive_and_offset_aware(self):
        same = row(csv_dates={PINNED})
        self.assertIsNotNone(rl.weight_bytes(same, "series-s", PEAKS, MANIFEST)[0])
        self.assertEqual(rl.parse_utc("2026-09-01T02:00:00+02:00"), rl.parse_utc(PINNED))
        self.assertIsNone(rl.parse_utc("2026-09-01T00:00:00"))

    def test_matching_sidecar_takes_precedence(self):
        size, source, _ = rl.weight_bytes(row(sidecar=sidecar()), "series-s", PEAKS, MANIFEST)
        self.assertEqual((size, source), (123_000_000, "sidecar"))
        size, source, _ = rl.weight_bytes(
            row(sidecar=sidecar(), weights=None), "series-s", PEAKS, MANIFEST
        )
        self.assertEqual((size, source), (123_000_000, "sidecar"))

    def test_mismatched_sidecar_fails_closed_without_fallback(self):
        cases = [
            ("sidecar model", sidecar(model="m2")),
            ("sidecar quant", sidecar(quant="Q4_K_M")),
            ("sidecar hardware", sidecar(hardware="xbox-series-x")),
            ("sidecar hardware", sidecar(hardware="linux-host")),
            ("model_sha256 differs", sidecar(model_sha256="e" * 64)),
        ]
        for want, data in cases:
            size, source, reason = rl.weight_bytes(row(sidecar=data), "series-s", PEAKS, MANIFEST)
            self.assertIsNone(size, want)
            self.assertEqual(source, "", want)
            self.assertIn(want, reason)


class Sidecar(unittest.TestCase):
    def test_no_sidecar_is_none_and_invalid_sidecar_raises(self):
        self.assertIsNone(GENERATOR.load_sidecar({"source": "a.csv"}))
        with tempfile.TemporaryDirectory() as tmp:
            old = GENERATOR.RESULTS
            GENERATOR.RESULTS = Path(tmp)
            try:
                (Path(tmp) / "s.json").write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    GENERATOR.load_sidecar({"source": "a.csv", "sidecar": "s.json"})
                (Path(tmp) / "g.json").write_text(json.dumps(sidecar()), encoding="utf-8")
                loaded = GENERATOR.load_sidecar({"source": "a.csv", "sidecar": "g.json"})
                self.assertEqual(loaded["model_bytes"], 123_000_000)
            finally:
                GENERATOR.RESULTS = old


class Schema(unittest.TestCase):
    def test_repo_peaks_file_validates(self):
        peaks = rl.load_peaks(ROOT / "bench/hardware-peaks.json", ROOT)
        x = peaks["skus"]["series-x"]["paths"]
        for path in ("cpu_read_measured", "gpu_read_measured"):
            self.assertIsNone(x[path]["value"])
            self.assertEqual(x[path]["kind"], "NOT_MEASURED")
        self.assertEqual((x["dram_nominal"]["value"], x["dram_nominal"]["kind"]), (560, "nominal"))
        self.assertEqual((x["int8_compute"]["value"], x["int8_compute"]["kind"]), (48.0, "derived"))
        self.assertEqual((x["fp16_compute"]["value"], x["fp16_compute"]["kind"]), (24.0, "derived"))

    def test_heading_anchors(self):
        text = "# Top\n## 1. The machine, as seen\n## CPU bandwidth — the denominator\n"
        text += "```\n# not a heading\n```\n### §14d — Peaks (roofline)\n"
        self.assertEqual(
            rl.heading_anchors(text),
            {"top", "1-the-machine-as-seen", "cpu-bandwidth--the-denominator",
             "14d--peaks-roofline"},
        )

    def test_source_anchor_must_resolve(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            (root / "docs/x.md").write_text("## Real heading\n", encoding="utf-8")
            (root / "bench/results").mkdir(parents=True)
            (root / MEASURED_SOURCE).write_text("x", encoding="utf-8")
            data = copy.deepcopy(PEAKS)
            dram = data["skus"]["series-s"]["paths"]["dram_nominal"]
            dram["source"] = "docs/x.md#real-heading"
            rl.validate_peaks(data, root)
            dram["source"] = "docs/x.md#missing"
            with self.assertRaises(ValueError):
                rl.validate_peaks(data, root)

    def assert_invalid(self, mutate):
        data = copy.deepcopy(PEAKS)
        mutate(data)
        with self.assertRaises(ValueError):
            rl.validate_peaks(data)

    def test_rejects_bad_files(self):
        paths = lambda d: d["skus"]["series-s"]["paths"]  # noqa: E731
        self.assert_invalid(lambda d: d.update(schema_version=2))
        self.assert_invalid(lambda d: paths(d)["dram_nominal"].update(value=0))
        self.assert_invalid(lambda d: paths(d)["dram_nominal"].update(value=True))
        self.assert_invalid(lambda d: paths(d)["dram_nominal"].update(unit="GiB/s"))
        self.assert_invalid(lambda d: paths(d)["dram_nominal"].update(kind="measured"))
        self.assert_invalid(lambda d: paths(d)["cpu_read_measured"].update(source=None))
        self.assert_invalid(lambda d: paths(d)["cpu_read_measured"].update(value=None))
        self.assert_invalid(lambda d: paths(d).pop("fp16_compute"))
        self.assert_invalid(lambda d: paths(d).update(extra=entry(1, "GB/s", "measured")))
        self.assert_invalid(lambda d: d["skus"]["series-x"].update(host_tags=["xbox-series-s"]))

    def test_derived_kind(self):
        def set_int8(kind, note):
            return lambda d: d["skus"]["series-s"]["paths"].update(
                int8_compute={**entry(16.0, "TOPS", kind), "note": note}
            )

        data = copy.deepcopy(PEAKS)
        set_int8("derived", "4 x fp32")(data)
        rl.validate_peaks(data)
        self.assert_invalid(set_int8("derived", ""))  # derivation note required
        self.assert_invalid(set_int8("nominal", "4 x fp32"))  # nominal = cited spec only
        repo = rl.load_peaks(ROOT / "bench/hardware-peaks.json", ROOT)
        for path in ("int8_compute", "fp16_compute"):
            self.assertEqual(repo["skus"]["series-s"]["paths"][path]["kind"], "derived")

    def test_measured_source_must_be_raw_evidence(self):
        paths = lambda d: d["skus"]["series-s"]["paths"]  # noqa: E731
        self.assert_invalid(lambda d: paths(d)["cpu_read_measured"].update(source="docs/benchmarks.md"))
        for good in ("bench/results/a.csv", "docs/research/evidence/x/README.md"):
            data = copy.deepcopy(PEAKS)
            paths(data)["cpu_read_measured"]["source"] = good
            rl.validate_peaks(data)
        repo = rl.load_peaks(ROOT / "bench/hardware-peaks.json", ROOT)
        self.assertEqual(repo["skus"]["series-s"]["paths"]["cpu_read_measured"]["kind"], "NOT_MEASURED")

    def test_source_must_exist_under_root(self):
        with self.assertRaises(ValueError):
            rl.validate_peaks(PEAKS, ROOT)


class Coherence(unittest.TestCase):
    def run_check(self, doc_text):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bench").mkdir()
            (root / "docs").mkdir()
            (root / "docs/x.md").write_text("x", encoding="utf-8")
            (root / "bench/results").mkdir()
            (root / MEASURED_SOURCE).write_text("x", encoding="utf-8")
            (root / "bench/hardware-peaks.json").write_text(json.dumps(PEAKS), encoding="utf-8")
            (root / "docs/uwp-constraints.md").write_text(doc_text, encoding="utf-8")
            errors, oks = [], []
            COHERENCE.check_hardware_peaks(errors.append, oks.append, root)
            return errors, oks

    def test_matching_table_passes(self):
        errors, oks = self.run_check("intro\n" + rl.peaks_markdown(PEAKS) + "\n")
        self.assertEqual(errors, [])
        self.assertEqual(len(oks), 1)

    def test_drift_fails(self):
        drifted = rl.peaks_markdown(PEAKS).replace("25 GB/s", "26 GB/s")
        self.assertNotEqual(drifted, rl.peaks_markdown(PEAKS))
        errors, _ = self.run_check(drifted)
        self.assertEqual(len(errors), 1)
        self.assertIn("differs", errors[0])

    def test_weight_pins_checked_against_git(self):
        errors, warnings, oks = [], [], []
        COHERENCE.check_weight_pins(errors.append, warnings.append, oks.append, ROOT, {})
        self.assertEqual(errors, [])
        self.assertEqual(len(oks) + len(warnings), 1)  # warns only in a shallow clone

    def test_missing_history_is_an_error_under_ci_only(self):
        policy = {"rows": [{"weights": dict(BINDING)}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)  # not a git repository: no history to check
            (root / "bench").mkdir()
            (root / "bench/benchmark-summary.json").write_text(json.dumps(policy), encoding="utf-8")
            for env, errs, warns in (
                ({"CI": "true"}, 1, 0),
                ({"GITHUB_ACTIONS": "true"}, 1, 0),
                ({}, 0, 1),
            ):
                errors, warnings, oks = [], [], []
                COHERENCE.check_weight_pins(errors.append, warnings.append, oks.append, root, env)
                self.assertEqual((len(errors), len(warnings), oks), (errs, warns, []), env)
                if errors:
                    self.assertIn("unshallow", errors[0])

    def test_missing_block_fails(self):
        errors, _ = self.run_check("no table")
        self.assertIn("no hardware peaks block", errors[0])


if __name__ == "__main__":
    unittest.main()
