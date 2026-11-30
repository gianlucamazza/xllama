"""#885: the patched-lane package must carry the shipping ORT and the rebuilt GenAI."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_msix_runtime_dlls as check

ORT = b"patched onnxruntime"
GENAI = b"rebuilt onnxruntime-genai"


class CheckMsixRuntimeDllsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        sums = self.root / "vendor/onnxruntime-patched/SHA256SUMS"
        sums.parent.mkdir(parents=True)
        sums.write_text(
            "# Console-validated patched onnxruntime.dll (DirectML, ORT 1.24.4).\n"
            f"{hashlib.sha256(ORT).hexdigest()}  onnxruntime.dll\n",
            encoding="utf-8",
        )
        self.genai = self.root / "onnxruntime-genai.dll"
        self.genai.write_bytes(GENAI)
        self.msix = self.root / "app.msix"

    def pack(self, members):
        with ZipFile(self.msix, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, data)

    def run_check(self):
        return check.main([str(self.msix), "--genai", str(self.genai), "--root", str(self.root)])

    def test_shipping_ort_and_rebuilt_genai_pass(self):
        self.pack({"onnxruntime.dll": ORT, "onnxruntime-genai.dll": GENAI})
        self.assertEqual(self.run_check(), 0)

    def test_stock_ort_fails(self):
        self.pack({"onnxruntime.dll": b"stock NuGet onnxruntime", "onnxruntime-genai.dll": GENAI})
        errors, _, _ = check.check(self.msix, self.genai, self.root)
        self.assertEqual(len(errors), 1)
        self.assertIn("not the shipping pin", errors[0])
        self.assertEqual(self.run_check(), 1)

    def test_other_genai_fails(self):
        self.pack({"onnxruntime.dll": ORT, "onnxruntime-genai.dll": b"NuGet onnxruntime-genai"})
        errors, _, _ = check.check(self.msix, self.genai, self.root)
        self.assertEqual(len(errors), 1)
        self.assertIn("not the rebuilt DLL", errors[0])

    def test_dll_outside_the_package_root_is_missing(self):
        self.pack({"sub/onnxruntime.dll": ORT, "onnxruntime-genai.dll": GENAI})
        self.assertEqual(self.run_check(), 1)

    def test_missing_pin_fails(self):
        (self.root / "vendor/onnxruntime-patched/SHA256SUMS").write_text("# no pin\n", encoding="utf-8")
        self.pack({"onnxruntime.dll": ORT, "onnxruntime-genai.dll": GENAI})
        self.assertEqual(self.run_check(), 1)


if __name__ == "__main__":
    unittest.main()
