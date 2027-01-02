#!/usr/bin/env python3
"""Tests for scripts/scout-desk.py, the T0 desk funnel (offline)."""

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("scout_desk", ROOT / "scripts/scout-desk.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

MIB = 1024 * 1024

ARCH_CPP = """
static const std::map<llm_arch, const char *> LLM_ARCH_NAMES = {
    { LLM_ARCH_LLAMA,            "llama"            },
    { LLM_ARCH_GRANITE_HYBRID,   "granitehybrid"    },
    { LLM_ARCH_NAMED_ONLY,       "namedonly"        },
    { LLM_ARCH_UNKNOWN,          "(unknown)"        },
};
"""
MODEL_CPP = """
static llama_model * llama_model_mapping(llm_arch arch, const llama_model_params & params) {
    switch (arch) {
        case LLM_ARCH_LLAMA:
            return new llama_model_llama(params);
        case LLM_ARCH_GRANITE_HYBRID:
            return new llama_model_granite_hybrid(params);
        default:
            return nullptr;
    }
}
"""
PIN = MODULE.pin_architectures(ARCH_CPP, MODEL_CPP)


def context(docs=None, manifest_text='{"models": []}'):
    return {"docs": docs or {}, "manifest_text": manifest_text, "gate_mib": 3584,
            "factor": 1.12, "pin": PIN}


class OwningDocs(unittest.TestCase):
    """The script reads its numbers from the docs that own them."""

    def test_gate_and_factor_parse_from_the_repository_docs(self):
        ctx = MODULE.load_context(ROOT)
        self.assertGreater(ctx["gate_mib"], 0)
        self.assertGreater(ctx["factor"], 1.0)
        self.assertIn('"models"', ctx["manifest_text"])

    def test_pin_table_builds_the_catalogue_architectures(self):
        ctx = MODULE.load_context(ROOT)
        for arch in ("llama", "qwen3", "lfm2", "granitehybrid"):
            self.assertTrue(ctx["pin"].get(arch), arch)

    def test_missing_heading_is_an_error(self):
        with self.assertRaises(ValueError):
            MODULE.peak_gate_mib("### §14a — something else: 1 MiB")
        with self.assertRaises(ValueError):
            MODULE.load_factor("no formula here")

    def test_gate_heading_shape(self):
        self.assertEqual(MODULE.peak_gate_mib("### §14b — Product peak gate: 3,584 MiB (policy)"),
                         3584)


class PinArchitectures(unittest.TestCase):
    def test_factory_case_decides_built_not_file_name(self):
        self.assertEqual(PIN, {"llama": True, "granitehybrid": True, "namedonly": False})


class Funnel(unittest.TestCase):
    def test_f0_hit_in_docs_or_manifest_is_review(self):
        ctx = context(docs={"docs/model-matrix.md": "intro\n| foo-3b | rejected |\n"})
        self.assertEqual(MODULE.f0_dedup("org/Foo-3B-GGUF", ctx["docs"], "{}")["verdict"], "REVIEW")
        self.assertIn("model-matrix.md:2",
                      MODULE.f0_dedup("org/Foo-3B-GGUF", ctx["docs"], "{}")["why"])
        self.assertEqual(MODULE.f0_dedup("org/Bar-1B", ctx["docs"], "{}")["verdict"], "PASS")

    def test_f1_reject_pass_and_projector_ignored(self):
        tree = [{"type": "file", "path": "m-Q8_0.gguf", "size": 4000 * MIB},
                {"type": "file", "path": "m-Q4_K_M.gguf", "lfs": {"size": 2000 * MIB}},
                {"type": "file", "path": "mmproj-F16.gguf", "size": 100 * MIB},
                {"type": "file", "path": "README.md", "size": 10}]
        files = MODULE.gguf_files(tree)
        self.assertEqual(len(files), 3)
        ok = MODULE.f1_size(files, 3584, 1.12, None, 2048)
        self.assertEqual(ok["verdict"], "PASS")
        self.assertIn("m-Q4_K_M.gguf at 2240 MiB", ok["why"])
        bad = MODULE.f1_size([("big.gguf", 4000 * MIB)], 3584, 1.12, None, 2048)
        self.assertEqual(bad["verdict"], "REJECT")
        self.assertEqual(MODULE.f1_size([], 3584, 1.12, None, 2048)["verdict"], "REVIEW")

    def test_f1_kv_term_is_reported_and_reviews_when_nothing_fits(self):
        files = [("a.gguf", 3000 * MIB)]  # 3360 MiB estimated
        kv = 128 * 1024  # 128 KiB per token
        fits = MODULE.f1_size(files, 3584, 1.12, kv, 1024)  # +128 MiB
        self.assertEqual(fits["verdict"], "PASS")
        self.assertIn("largest that fits with it: a.gguf at 3488 MiB", fits["why"])
        over = MODULE.f1_size(files, 3584, 1.12, kv, 4096)  # +512 MiB
        self.assertEqual(over["verdict"], "REVIEW")
        self.assertIn("no file fits with it", over["why"])

    def test_kv_bytes_per_token(self):
        # Nanbeige4.3-3B config values: 22 layers, 8 KV heads, head_dim 128.
        cfg = {"num_hidden_layers": 22, "num_attention_heads": 16,
               "num_key_value_heads": 8, "head_dim": 128}
        self.assertEqual(MODULE.kv_bytes_per_token(cfg), 88 * 1024)
        self.assertIsNone(MODULE.kv_bytes_per_token({**cfg, "layer_types": ["conv"]}))
        self.assertIsNone(MODULE.kv_bytes_per_token({}))
        self.assertEqual(MODULE.kv_bytes_per_token({"text_config": cfg}), 88 * 1024)

    def test_f2(self):
        self.assertEqual(MODULE.f2_arch("llama", None, PIN)["verdict"], "PASS")
        self.assertEqual(MODULE.f2_arch("namedonly", None, PIN)["verdict"], "REJECT")
        self.assertEqual(MODULE.f2_arch("newarch", None, PIN)["verdict"], "REJECT")
        guess = MODULE.f2_arch(None, "granite_hybrid", PIN)
        self.assertEqual((guess["verdict"], guess["arch"]), ("REVIEW", "granitehybrid"))
        self.assertEqual(MODULE.f2_arch(None, None, PIN)["verdict"], "REVIEW")

    def test_f3_families_and_flags(self):
        chatml = MODULE.f3_template("{{'<|im_start|>' + m.role}}{% if tools %}<think>{% endif %}")
        self.assertEqual(chatml["verdict"], "REVIEW")
        self.assertTrue(chatml["family"].startswith("ChatML"))
        self.assertTrue(chatml["thinking"] and chatml["tools"])
        self.assertEqual(MODULE.f3_template("<|start_header_id|>user")["family"], "Llama3")
        self.assertEqual(MODULE.f3_template("<start_of_turn>user")["family"], "Gemma")
        self.assertIsNone(MODULE.f3_template("[INST] x [/INST]")["family"])
        self.assertIn("new renderer", MODULE.f3_template("[INST]")["why"])

    def test_f4(self):
        self.assertEqual(MODULE.f4_licence({"license": "apache-2.0"}, False)["verdict"], "PASS")
        self.assertEqual(MODULE.f4_licence({"license": "apache-2.0"}, "auto")["verdict"], "REJECT")
        self.assertEqual(MODULE.f4_licence({"license": "cc-by-nc-4.0"}, False)["verdict"], "REJECT")
        self.assertEqual(MODULE.f4_licence({"license": "other", "license_name": "lfm1.0"},
                                           False)["verdict"], "REVIEW")
        self.assertEqual(MODULE.f4_licence({}, False)["licence"], "not stated")


class LocalLookup(unittest.TestCase):
    def test_streaming_candidate_is_a_reference_not_a_catalogue_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in MODULE.F0_DOCS:
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text("", encoding="utf-8")
            path = "docs/research/moe-streaming-candidates.md"
            (root / path).write_text("# Screening\nQwen3.5-35B-A3B", encoding="utf-8")
            manifest = root / "uwp/models/manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text('{"models":[{"name":"qwen35-0.8b"}]}', encoding="utf-8")
            repo = "Qwen/Qwen3.5-35B-A3B-GGUF"
            out = io.StringIO()
            with redirect_stdout(out):
                code = MODULE.main(["--root", tmp, "--lookup", "--format", "json",
                                    repo, "QWEN35-0.8B", "unknown-model"])
            self.assertEqual(code, 0)
            candidate, shipped, unknown = json.loads(out.getvalue())
            self.assertIsNone(candidate["catalogue_id"])
            self.assertEqual(candidate["references"], [path + ":2"])
            self.assertEqual(shipped["catalogue_id"], "qwen35-0.8b")
            self.assertEqual(unknown["references"], [])
            self.assertEqual(MODULE.f0_dedup(repo, *MODULE.local_sources(root))["verdict"], "REVIEW")

    def test_incomplete_lookup_does_not_claim_no_matches(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            self.assertEqual(MODULE.main(["--root", tmp, "--lookup", "unknown"]), 1)

    def test_markdown_explains_scope(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(MODULE.main(["--lookup", "Qwen3.5-35B-A3B"]), 0)
        self.assertIn("does not establish runtime support", out.getvalue())
        self.assertIn("moe-streaming-candidates.md:", out.getvalue())


class EndToEnd(unittest.TestCase):
    def test_offline_metadata_dir_markdown_and_json(self):
        info = {"sha": "0123456789abcdef", "gated": False,
                "cardData": {"license": "apache-2.0"},
                "gguf": {"architecture": "llama", "chat_template": "<|start_header_id|>"}}
        tree = [{"type": "file", "path": "x-Q4_K_M.gguf", "size": 1000 * MIB}]
        config = {"num_hidden_layers": 16, "num_attention_heads": 32,
                  "num_key_value_heads": 8, "head_dim": 64}
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "org__X-1B-GGUF.info.json").write_text(json.dumps(info))
            (d / "org__X-1B-GGUF.tree.json").write_text(json.dumps(tree))
            (d / "org__X-1B-GGUF.config.json").write_text(json.dumps(config))
            out = io.StringIO()
            with redirect_stdout(out):
                code = MODULE.main(["--metadata-dir", tmp, "--format", "json", "org/X-1B-GGUF"])
            self.assertEqual(code, 0)
            row = json.loads(out.getvalue())[0]
            self.assertEqual(row["revision"], "01234567")
            self.assertEqual(row["F1"]["verdict"], "PASS")
            self.assertEqual(row["F2"]["verdict"], "PASS")
            self.assertEqual(row["desk"], "REVIEW")  # F3 is always a reviewer call
            out = io.StringIO()
            with redirect_stdout(out):
                MODULE.main(["--metadata-dir", tmp, "org/X-1B-GGUF"])
            self.assertIn("| [org/X-1B-GGUF](https://huggingface.co/org/X-1B-GGUF) @ `01234567`",
                          out.getvalue())

    def test_rejects_a_non_repo_argument(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(MODULE.main(["--metadata-dir", tmp, "../etc/passwd"]), 2)


if __name__ == "__main__":
    unittest.main()
