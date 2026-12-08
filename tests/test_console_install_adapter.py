#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""scripts/console-install-adapter.sh: an adapter goes on the console only on
its pinned base, never over another, with .complete last (and removed first)."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "console-install-adapter.sh"

# deploy.sh over a local directory standing in for LocalState. Each call is
# journaled; FAIL_UPLOAD=<name> makes that upload fail.
DEPLOY = r'''#!/usr/bin/env python3
import json, os, shutil, sys
from pathlib import Path
state = Path(os.environ["LOCALSTATE"])
with open(os.environ["CALLS"], "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\n")
def at(sub):
    return state.joinpath(*[p for p in sub.split("\\") if p])
cmd, args = sys.argv[1], sys.argv[2:]
if cmd == "pfn":
    print("package")
elif cmd == "list-localstate":
    d = at(args[1] if len(args) > 1 else "")
    if not d.is_dir():
        sys.exit(22)
    print(json.dumps({"Items": [{"Name": p.name, "FileSize": p.stat().st_size if p.is_file() else 0}
                                for p in sorted(d.iterdir())]}))
elif cmd == "fetch-file":
    shutil.copy(at(args[3]) / args[1], args[2])
elif cmd == "upload-file":
    local, _, sub, name = args
    if os.environ.get("FAIL_UPLOAD") == name:
        sys.exit(1)
    at(sub).mkdir(parents=True, exist_ok=True)
    shutil.copy(local, at(sub) / name)
elif cmd == "delete-file":
    p = at(args[2]) / args[1]
    if not p.exists():
        sys.exit(22)
    p.unlink()
elif cmd == "stop-app":
    pass
else:
    sys.exit(2)
'''

BASE_BYTES = b"GGUF base weights"


class InstallAdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        scripts = self.tmp / "scripts"
        scripts.mkdir()
        shutil.copy(SCRIPT, scripts / SCRIPT.name)
        (scripts / "deploy.sh").write_text(DEPLOY)
        (scripts / "deploy.sh").chmod(0o755)
        self.state = self.tmp / "localstate"
        (self.state / "models" / "base-1b").mkdir(parents=True)
        (self.state / "models" / "base-1b" / "base.gguf").write_bytes(BASE_BYTES)
        self.manifest = self.tmp / "manifest.json"
        self.pin(hashlib.sha256(BASE_BYTES).hexdigest(), len(BASE_BYTES))
        self.adapter = self.tmp / "staged" / "my-lora"
        self.adapter.mkdir(parents=True)
        (self.adapter / "adapter.gguf").write_bytes(b"GGUF lora")
        (self.adapter / "provenance.json").write_text(json.dumps({
            "schema": 2, "id": "my-lora", "base": {"id": "base-1b"},
            "adapter": {"file": "adapter.gguf", "scale": 1.0}}))
        self.calls = self.tmp / "calls"

    def pin(self, sha, size):
        self.manifest.write_text(json.dumps({"models": [{"name": "base-1b", "files": [
            {"filename": "base.gguf", "approx_bytes": size, "sha256": sha}]}]}))

    def run_script(self, *args, **env):
        self.calls.write_text("")
        result = subprocess.run(
            ["bash", str(self.tmp / "scripts" / SCRIPT.name), *args], capture_output=True, text=True,
            env=dict(os.environ, XBOX_IP="192.0.2.1", LOCALSTATE=str(self.state),
                     CALLS=str(self.calls), MANIFEST=str(self.manifest), **env))
        return result, self.calls.read_text().splitlines()

    def trained(self):
        d = self.state / "trained" / "my-lora"
        return sorted(p.name for p in d.iterdir()) if d.is_dir() else []

    def test_install_puts_complete_last_then_remove_takes_it_first(self):
        result, calls = self.run_script("install", str(self.adapter))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.trained(), [".complete", "adapter.gguf", "provenance.json"])
        uploads = [c.split()[-1] for c in calls if c.startswith("upload-file")]
        self.assertEqual(uploads, ["adapter.gguf", "provenance.json", ".complete"])
        self.assertLess(calls.index("stop-app package"),
                        next(i for i, c in enumerate(calls) if c.startswith("upload-file")))

        result, calls = self.run_script("remove", "my-lora")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.trained(), [])
        deletes = [c.split()[2] for c in calls if c.startswith("delete-file")]
        self.assertEqual(deletes[0], ".complete")

        # The empty directory a removal leaves is not an adapter to protect.
        result, _ = self.run_script("install", str(self.adapter))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_an_adapter_already_there_is_not_replaced(self):
        self.run_script("install", str(self.adapter))
        (self.adapter / "adapter.gguf").write_bytes(b"GGUF other lora")
        result, calls = self.run_script("install", str(self.adapter))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already on the console", result.stderr)
        self.assertFalse(any(c.startswith(("upload-file", "stop-app")) for c in calls))
        self.assertEqual((self.state / "trained" / "my-lora" / "adapter.gguf").read_bytes(),
                         b"GGUF lora")

    def test_a_base_that_is_not_its_pin_refuses_before_any_change(self):
        for sha, size, said in ((hashlib.sha256(b"x").hexdigest(), len(BASE_BYTES), "sha256"),
                                (None, len(BASE_BYTES) + 1, "unfinished download")):
            self.pin(sha, size)
            result, calls = self.run_script("install", str(self.adapter))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(said, result.stderr)
            self.assertFalse(any(c.startswith(("upload-file", "stop-app")) for c in calls))
        (self.state / "models" / "base-1b" / "base.gguf").unlink()
        self.pin(None, 0)
        result, _ = self.run_script("install", str(self.adapter))
        self.assertIn("not on the console", result.stderr)
        self.assertEqual(self.trained(), [])

    def test_a_failed_upload_leaves_no_complete_adapter(self):
        result, _ = self.run_script("install", str(self.adapter), FAIL_UPLOAD="provenance.json")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(".complete", self.trained())
        self.assertNotIn("adapter.gguf", self.trained())

    def test_a_provenance_without_an_adapter_is_refused(self):
        (self.adapter / "provenance.json").write_text(json.dumps(
            {"schema": 1, "id": "my-lora", "base": {"id": "base-1b"}}))
        result, calls = self.run_script("install", str(self.adapter))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not an adapter provenance", result.stderr)
        self.assertEqual([c for c in calls if c != "pfn"], [])


if __name__ == "__main__":
    unittest.main()
