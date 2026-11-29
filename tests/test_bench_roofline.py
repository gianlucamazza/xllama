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


def entry(value, unit, kind, source="docs/x.md"):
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


def row(**over):
    base = {
        "label": "M",
        "quant": "Q4_0",
        "backend_label": "llama.cpp CPU",
        "backend_key": "llama",
        "decode": 50.0,
        "hosts": {"xbox-series-s-t6"},
        "csv_backends": {"cpu"},
        "model_bytes": 400_000_000,
    }
    base.update(over)
    return base


class PureFunctions(unittest.TestCase):
    def test_bytes_per_token_is_the_file_size_or_none(self):
        self.assertEqual(rl.bytes_per_token(123), 123)
        for bad in (None, 0, -1, 1.5, True, "12"):
            self.assertIsNone(rl.bytes_per_token(bad), bad)

    def test_achieved_gbs_and_fraction(self):
        self.assertAlmostEqual(rl.achieved_gbs(400_000_000, 50.0), 20.0)
        self.assertIsNone(rl.achieved_gbs(None, 50.0))
        self.assertIsNone(rl.achieved_gbs(400_000_000, 0.0))
        self.assertAlmostEqual(rl.fraction(20.0, {"value": 25.0}), 0.8)
        self.assertIsNone(rl.fraction(20.0, {"value": None}))
        self.assertIsNone(rl.fraction(None, {"value": 25.0}))

    def test_cpu_row_uses_cpu_ceiling_and_dram(self):
        out = rl.roofline_row(row(), PEAKS)
        self.assertEqual((out["sku"], out["path"]), ("series-s", "cpu"))
        self.assertAlmostEqual(out["gbs"], 20.0)
        self.assertAlmostEqual(out["fractions"]["cpu_read_measured"], 0.8)
        self.assertAlmostEqual(out["fractions"]["dram_nominal"], 0.1)
        self.assertNotIn("gpu_read_measured", out["fractions"])
        self.assertEqual(out["reason"], "")

    def test_gpu_row_uses_gpu_ceiling(self):
        out = rl.roofline_row(row(csv_backends={"d3d12"}), PEAKS)
        self.assertEqual(out["path"], "gpu")
        self.assertAlmostEqual(out["fractions"]["gpu_read_measured"], 0.2)
        dml = rl.roofline_row(row(backend_key="dml", csv_backends={"ort-genai-dml"}), PEAKS)
        self.assertEqual(dml["path"], "gpu")

    def test_fail_closed_without_bytes(self):
        out = rl.roofline_row(row(model_bytes=None), PEAKS)
        self.assertIsNone(out["gbs"])
        self.assertEqual(out["fractions"], {})
        self.assertIn("sidecar", out["reason"])

    def test_backend_conflict_and_unknown_backend(self):
        out = rl.roofline_row(row(backend_key="dml", csv_backends={"ort-genai-cpu"}), PEAKS)
        self.assertIsNone(out["path"])
        self.assertIn("disagrees", out["reason"])
        out = rl.roofline_row(row(csv_backends={"vulkan"}), PEAKS)
        self.assertIn("unknown backend", out["reason"])

    def test_exclusion_reason_wins(self):
        out = rl.roofline_row(row(roofline_exclude="MoE"), PEAKS)
        self.assertIsNone(out["gbs"])
        self.assertEqual(out["reason"], "MoE")

    def test_sku_separation(self):
        self.assertIsNone(rl.roofline_row(row(hosts={"linux-i7-1165g7"}), PEAKS))
        self.assertIsNone(rl.roofline_row(row(hosts=set()), PEAKS))
        x = rl.roofline_row(row(hosts={"xbox-series-x-declared"}), PEAKS)
        self.assertEqual(x["sku"], "series-x")
        self.assertEqual(x["fractions"], {"cpu_read_measured": None, "dram_nominal": None})
        self.assertIn("not measured", x["reason"])
        mixed = rl.roofline_row(row(hosts={"xbox-series-s", "xbox-series-x"}), PEAKS)
        self.assertIn("more than one SKU", mixed["reason"])
        self.assertIsNone(rl.sku_for_host("xbox-series-sx", PEAKS))

    def test_markdown_omits_host_rows_and_never_prints_zero(self):
        text = rl.roofline_markdown(
            [row(label="Console"), row(label="Host", hosts={"linux"}), row(label="NoBytes", model_bytes=None)],
            PEAKS,
        )
        self.assertIn("| Console |", text)
        self.assertNotIn("| Host |", text)
        no_bytes = next(line for line in text.splitlines() if line.startswith("| NoBytes"))
        self.assertIn("| — | — | — | — |", no_bytes)
        self.assertIn("80%", text)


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

    def test_source_must_exist_under_root(self):
        with self.assertRaises(ValueError):
            rl.validate_peaks(PEAKS, ROOT)


SHA = "c" * 64
MANIFEST = {
    "models": [
        {
            "name": "m1",
            "files": [
                {"filename": "LICENSE", "role": "licence", "approx_bytes": 10, "sha256": "d" * 64},
                {"filename": "M1-QAD-Q4_0.gguf", "approx_bytes": 696_000_000, "sha256": SHA},
            ],
        },
        {"name": "onnx", "files": [{"filename": "model.onnx", "approx_bytes": 5, "sha256": SHA}]},
    ]
}


class WeightBytes(unittest.TestCase):
    def weights(self, binding, model="m1", quant="Q4_0", sidecar=None):
        return rl.weight_bytes(sidecar, binding, {model}, {quant}, MANIFEST)

    def test_catalogue_pin_gives_exact_bytes_and_provenance(self):
        size, source, reason = self.weights({"catalogue": "m1", "sha256": SHA})
        self.assertEqual((size, reason), (696_000_000, ""))
        self.assertEqual(source, "catalogue:m1 cccccccc")

    def test_sidecar_takes_precedence(self):
        size, source, _ = self.weights({"catalogue": "m1", "sha256": SHA}, sidecar=123)
        self.assertEqual((size, source), (123, "sidecar"))
        self.assertEqual(self.weights(None, sidecar=123)[:2], (123, "sidecar"))

    def test_fail_closed_on_mismatch(self):
        cases = [
            ("not the CSV model", {"catalogue": "m1", "sha256": SHA}, "m2", "Q4_0"),
            ("no entry", {"catalogue": "m2", "sha256": SHA}, "m2", "Q4_0"),
            ("single GGUF", {"catalogue": "onnx", "sha256": SHA}, "onnx", "int4"),
            ("CSV quant", {"catalogue": "m1", "sha256": SHA}, "m1", "Q4_K_M"),
            ("sha256 differs", {"catalogue": "m1", "sha256": "e" * 64}, "m1", "Q4_0"),
            ("no sidecar or catalogue", None, "m1", "Q4_0"),
            ("no sidecar or catalogue", {"catalogue": "m1"}, "m1", "Q4_0"),
        ]
        for want, binding, model, quant in cases:
            size, source, reason = self.weights(binding, model, quant)
            self.assertIsNone(size, want)
            self.assertEqual(source, "", want)
            self.assertIn(want, reason)

    def test_mixed_csv_rows_fail_closed(self):
        size, _, reason = rl.weight_bytes(
            None, {"catalogue": "m1", "sha256": SHA}, {"m1", "m2"}, {"Q4_0"}, MANIFEST
        )
        self.assertIsNone(size)
        self.assertIn("disagree", reason)

    def test_roofline_row_carries_source_and_reason(self):
        out = rl.roofline_row(row(model_bytes_source="catalogue:m1 cccccccc"), PEAKS)
        self.assertEqual(out["bytes_source"], "catalogue:m1 cccccccc")
        out = rl.roofline_row(row(model_bytes=None, model_bytes_reason="CSV quant X"), PEAKS)
        self.assertEqual(out["reason"], "CSV quant X")


class Sidecar(unittest.TestCase):
    def test_no_sidecar_is_none_and_invalid_sidecar_raises(self):
        self.assertIsNone(GENERATOR.sidecar_model_bytes({"source": "a.csv"}))
        with tempfile.TemporaryDirectory() as tmp:
            old = GENERATOR.RESULTS
            GENERATOR.RESULTS = Path(tmp)
            try:
                (Path(tmp) / "s.json").write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    GENERATOR.sidecar_model_bytes({"source": "a.csv", "sidecar": "s.json"})
                good = {
                    "schema_version": 1, "model": "m.gguf", "model_bytes": 4096,
                    "model_sha256": "a" * 64, "quant": "Q4_0", "build": "1.0.0.1",
                    "hardware": "xbox-series-s", "n_ctx": 2048, "prompt_sha256": "b" * 64,
                    "sampling": {}, "warmup_runs": 1, "recorded_runs": 3,
                    "thermal_rule": "idle gate", "ambient_c": 21.0,
                    "power": {"wattmeter": "w", "sample_interval_ms": 1000, "idle_w": 1.0,
                              "prefill_w": 2.0, "decode_w": 2.0},
                }
                (Path(tmp) / "g.json").write_text(json.dumps(good), encoding="utf-8")
                self.assertEqual(
                    GENERATOR.sidecar_model_bytes({"source": "a.csv", "sidecar": "g.json"}), 4096
                )
            finally:
                GENERATOR.RESULTS = old


class Coherence(unittest.TestCase):
    def run_check(self, doc_text):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bench").mkdir()
            (root / "docs").mkdir()
            (root / "docs/x.md").write_text("x", encoding="utf-8")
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

    def test_missing_block_fails(self):
        errors, _ = self.run_check("no table")
        self.assertIn("no hardware peaks block", errors[0])


if __name__ == "__main__":
    unittest.main()
