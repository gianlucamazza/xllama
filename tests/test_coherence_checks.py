#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""check-coherence.py checks that used to be sections of main() (#922): each
one passes on a coherent tree and fails on a temporary tree that breaks it."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_coherence", ROOT / "scripts/check-coherence.py")
COHERENCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COHERENCE)


class Tree(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.errors, self.oks = [], []

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, files: dict[str, str]) -> None:
        for rel, text in files.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")


PINS = {
    "Microsoft.ML.OnnxRuntimeGenAI.DirectML": "0.14.1",
    "Microsoft.ML.OnnxRuntime.DirectML": "1.24.4",
    "Microsoft.AI.DirectML": "1.15.4",
}


def packages_config(pins: dict[str, str]) -> str:
    rows = "".join(f'  <package id="{k}" version="{v}" />\n' for k, v in pins.items())
    return f"<packages>\n{rows}</packages>\n"


class NugetPinTests(Tree):
    def files(self, pins=PINS, vendor="GenAI 0.14.1, ORT 1.24.4"):
        self.write({
            "uwp/packages.config": packages_config(pins),
            "docs/recommended-config.md": "pins 0.14.1 1.24.4 1.15.4\n",
            "docs/vendor-lifecycle-plan.md": vendor + "\n",
        })

    def test_matching_pins_pass(self):
        self.files()
        COHERENCE.check_nuget_pins(self.errors.append, self.oks.append, self.root)
        self.assertEqual(self.errors, [])
        self.assertIn("docs pin tables agree with packages.config", self.oks)

    def test_a_moved_pin_and_a_stale_doc_fail(self):
        self.files(pins={**PINS, "Microsoft.ML.OnnxRuntime.DirectML": "1.25.0"}, vendor="GenAI only")
        COHERENCE.check_nuget_pins(self.errors.append, self.oks.append, self.root)
        self.assertIn("packages.config Microsoft.ML.OnnxRuntime.DirectML=1.25.0 expected 1.24.4",
                      self.errors)
        self.assertIn("vendor-lifecycle missing GenAI/ORT pins", self.errors)


class BuildWiringTests(Tree):
    def files(self, vcxproj="personalize.cpp XLLAMA_DEVICE_TRAIN"):
        self.write({
            "CMakeLists.txt": "personalize.cpp XLLAMA_DEVICE_TRAIN=1\n",
            "uwp/xllama.vcxproj": vcxproj + "\n",
            "tests/CMakeLists.txt": "test_personalize.cpp\n",
        })

    def test_wired_build_passes(self):
        self.files()
        COHERENCE.check_build_wiring(self.errors.append, self.oks.append, self.root)
        self.assertEqual(self.errors, [])
        self.assertEqual(len(self.oks), 5)

    def test_a_source_missing_from_the_vcxproj_fails(self):
        self.files(vcxproj="XLLAMA_DEVICE_TRAIN")
        COHERENCE.check_build_wiring(self.errors.append, self.oks.append, self.root)
        self.assertEqual(self.errors, ["vcxproj missing personalize.cpp"])


class AutopilotTests(Tree):
    def test_dispatch_uses_only_the_requested_tree(self):
        self.write({
            "src/bridge/autopilot.cpp": 'kOps = {"first", "second"};',
            "uwp/MainPage.cpp": 'if (a.op == "first") {}',
            "uwp/mainpage-actions.cpp": 'if (a.op == "second") {}',
        })
        COHERENCE.check_autopilot_ops(self.errors.append, self.oks.append, self.root)
        self.assertEqual(self.errors, [])
        self.write({"uwp/mainpage-actions.cpp": 'if (a.op == "other") {}'})
        COHERENCE.check_autopilot_ops(self.errors.append, self.oks.append, self.root)
        self.assertEqual(self.errors, [
            "autopilot op second is accepted by the validator but ApRun has no branch",
            "ApRun has a branch for 'other', which validate_autopilot_script rejects",
        ])


class CodeDefaultTests(Tree):
    def files(self, extra=None):
        self.write({
            "uwp/MainPage.cpp": "",
            "uwp/MainPage.h": "class MainPage {};\n",
            "include/xllama/app_settings.h": 'inline constexpr char kDefaultGpuModel[] = "gpu-m";\n',
            "include/xllama/routing_policy.h":
                'bool ok = gpu_model == "smollm2-360m-dml-fp16-v2";\nint token_threshold = 1550;\n',
            **(extra or {}),
        })
        (self.root / "LICENSES").mkdir()

    def run_check(self):
        return COHERENCE.check_code_defaults({"gpu-m": {}}, self.root / "LICENSES",
                                             self.errors.append, self.oks.append, self.root)

    def test_overlay_pin_uses_the_fixture_sources(self):
        self.files()
        self.write({"LICENSES/madebyollin-taesd-LICENSE": "fixture"})
        self.run_check()
        self.assertEqual(self.errors, ["MainPage.cpp TAESD overlay missing pinned MIT licence download"])

    def test_no_default_model_passes_and_returns_mainpage_h(self):
        self.files()
        self.assertEqual(self.run_check(), "class MainPage {};\n")
        self.assertEqual(self.errors, [])
        self.assertIn("no default chat model in uwp/ or include/xllama/", self.oks)

    def test_a_default_chat_model_is_refused(self):
        # #1064: the app must not name a chat model to set up on its own.
        self.files({"uwp/mainpage-model.cpp": 'const char* DefaultChatModelId = "x";\n'})
        self.run_check()
        self.assertEqual(self.errors,
                         ["DefaultChatModelId is back (no model is a default): uwp/mainpage-model.cpp"])

    def test_a_threshold_drift_and_an_unknown_gpu_model_fail(self):
        self.files({
            "include/xllama/app_settings.h": 'inline constexpr char kDefaultGpuModel[] = "gone";\n',
            "include/xllama/routing_policy.h":
                'bool ok = gpu_model == "smollm2-360m-dml-fp16-v2";\nint token_threshold = 2000;\n',
        })
        self.run_check()
        self.assertIn("kDefaultGpuModel gone not in manifest", self.errors)
        self.assertIn("token_threshold expected 1550, got 2000", self.errors)



class VendoredSourceTests(Tree):
    """#851: vendored C sources match vendor/*/SHA256SUMS."""

    def files(self, source="int md(void);\n"):
        import hashlib
        pin = hashlib.sha256(b"int md(void);\n").hexdigest()
        self.write({
            "vendor/md4c/md4c.c": source,
            "vendor/md4c/SHA256SUMS": f"# md4c\n{pin}  md4c.c\n",
            # A download pin: the DLL is not in the tree.
            "vendor/ort/SHA256SUMS": f"{'0' * 64}  win-x64/onnxruntime.dll\n",
        })

    def run_check(self):
        COHERENCE.check_vendored_sources(self.errors.append, self.oks.append, self.root)

    def test_pinned_sources_pass_and_download_pins_are_skipped(self):
        self.files()
        self.run_check()
        self.assertEqual(self.errors, [])
        self.assertIn("vendored sources match their SHA256SUMS pins (1 files)", self.oks)

    def test_an_edited_source_fails(self):
        self.files(source="int md(void); /* edited */\n")
        self.run_check()
        self.assertEqual(len(self.errors), 1)
        self.assertIn("vendor/md4c/md4c.c: sha256", self.errors[0])

    def test_an_unpinned_source_fails(self):
        self.files()
        self.write({"vendor/md4c/extra.h": "#pragma once\n", "vendor/loose/x.c": "int x;\n"})
        self.run_check()
        self.assertIn("vendor/md4c/extra.h: vendored source not pinned in vendor/md4c/SHA256SUMS",
                      self.errors)
        self.assertIn("vendor/loose/x.c: vendored source with no SHA256SUMS beside it", self.errors)


if __name__ == "__main__":
    unittest.main()
