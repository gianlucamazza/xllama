#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""scripts/provision-models.sh against a fake console (#1108).

The catalogue pin is the source of truth, as for the app: a download that does
not match its pin is not uploaded, a file on the console is skipped only when
its size matches, and .complete is written only when every file matches its pin
and no other GGUF sits in the directory."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/provision-models.sh"

WEIGHTS = b"gguf weights" * 100
LICENSE = b"licence text"

# The four transport functions, on a local LocalState tree ($REMOTE) and a local
# download source ($HUB). Every upload and fetch is logged to $LOG.
FAKE = r"""
dev_list() {
    local d="$REMOTE/${1//\\//}"
    python3 - "$d" <<'PY'
import json, os, sys
d = sys.argv[1]
items = []
if os.path.isdir(d):
    for n in sorted(os.listdir(d)):
        p = os.path.join(d, n)
        items.append({"Name": n, "Type": 16 if os.path.isdir(p) else 32,
                      "FileSize": 0 if os.path.isdir(p) else os.path.getsize(p)})
print(json.dumps({"Items": items}))
PY
}
dev_upload() {
    local d="$REMOTE/${2//\\//}"
    mkdir -p "$d"
    cp "$1" "$d/$(basename "$1")"
    echo "upload ${2//\\//}/$(basename "$1")" >>"$LOG"
}
dev_fetch() {
    echo "fetch ${3//\\//}/$1" >>"$LOG"
    cp "$REMOTE/${3//\\//}/$1" "$2" 2>/dev/null
}
http_get() {
    cp "$HUB/${1##*/}" "$2" 2>/dev/null
}
"""


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ProvisionTests(unittest.TestCase):
    def run_provision(self, *, remote_files=None, hub=None, pins=None, force=False):
        """provision_one on model "m" (files model.gguf and LICENSE)."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            remote, hub_dir, work = t / "remote", t / "hub", t / "work"
            for d in (remote, hub_dir, work):
                d.mkdir()
            for rel, data in (remote_files or {}).items():
                (remote / rel).parent.mkdir(parents=True, exist_ok=True)
                (remote / rel).write_bytes(data)
            for name, data in (hub if hub is not None else
                               {"model.gguf": WEIGHTS, "LICENSE": LICENSE}).items():
                (hub_dir / name).write_bytes(data)
            files = pins or [
                {"filename": "model.gguf", "approx_bytes": len(WEIGHTS), "sha256": sha(WEIGHTS)},
                {"filename": "LICENSE", "approx_bytes": len(LICENSE)},
            ]
            manifest = t / "manifest.json"
            manifest.write_text(json.dumps({"models": [
                {"name": "m", "kind": "gguf", "hf_base_url": "https://hub.example/m", "files": files},
            ]}))
            log = t / "log"
            log.touch()
            env = dict(os.environ, MANIFEST=str(manifest), REMOTE=str(remote), HUB=str(hub_dir),
                       LOG=str(log))
            body = (f'source "{SCRIPT}"\n{FAKE}\nWORK_DIR="{work}"\n'
                    f'FORCE={"true" if force else "false"}\n'
                    'rc=0; provision_one m || rc=$?; exit "$rc"\n')
            result = subprocess.run(["bash", "-c", body], env=env, capture_output=True,
                                    text=True, timeout=60)
            after = {str(p.relative_to(remote)): p.read_bytes()
                     for p in remote.rglob("*") if p.is_file()}
            return result, after, log.read_text().splitlines()

    def test_fresh_model_is_verified_uploaded_and_marked(self):
        result, after, log = self.run_provision()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(after["models/m/model.gguf"], WEIGHTS)
        self.assertEqual(after["models/m/LICENSE"], LICENSE)
        self.assertEqual(after["models/m/.complete"], b"ok")
        self.assertEqual(log[-1], "upload models/m/.complete")
        self.assertIn("every file matches its catalogue pin", result.stdout)

    def test_a_download_that_does_not_match_its_pin_is_not_uploaded(self):
        result, after, log = self.run_provision(
            hub={"model.gguf": b"X" * len(WEIGHTS), "LICENSE": LICENSE})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not match its pin: sha256", result.stderr)
        self.assertNotIn("models/m/model.gguf", after)
        self.assertNotIn("models/m/.complete", after)
        result, after, _ = self.run_provision(hub={"model.gguf": WEIGHTS[:-1], "LICENSE": LICENSE})
        self.assertIn(f"size {len(WEIGHTS) - 1}, the catalogue pins {len(WEIGHTS)}", result.stderr)
        self.assertNotIn("models/m/model.gguf", after)

    def test_a_file_already_there_is_hashed_once_before_the_marker(self):
        # What #1108 found on the Series S: the files, no marker.
        result, after, log = self.run_provision(
            remote_files={"models/m/model.gguf": WEIGHTS, "models/m/LICENSE": LICENSE}, hub={})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(log, ["fetch models/m/model.gguf", "upload models/m/.complete"])
        self.assertEqual(after["models/m/.complete"], b"ok")

    def test_same_size_different_bytes_gets_no_marker(self):
        result, after, _ = self.run_provision(
            remote_files={"models/m/model.gguf": b"Y" * len(WEIGHTS), "models/m/LICENSE": LICENSE},
            hub={})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("model.gguf on the device does not match its pin: sha256", result.stderr)
        self.assertIn("--force", result.stderr)
        self.assertNotIn("models/m/.complete", after)

    def test_a_truncated_file_on_the_device_is_uploaded_again(self):
        result, after, log = self.run_provision(
            remote_files={"models/m/model.gguf": WEIGHTS[:10], "models/m/LICENSE": LICENSE})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("[stale] model.gguf on device is 10 bytes", result.stdout)
        self.assertEqual(after["models/m/model.gguf"], WEIGHTS)
        self.assertIn("upload models/m/model.gguf", log)
        self.assertNotIn("upload models/m/LICENSE", log)

    def test_another_gguf_in_the_directory_blocks_the_marker_and_stays(self):
        result, after, _ = self.run_provision(remote_files={"models/m/old-Q4_0.gguf": b"old"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("also holds old-Q4_0.gguf", result.stderr)
        self.assertIn("delete-file", result.stderr)
        self.assertNotIn("models/m/.complete", after)
        self.assertEqual(after["models/m/old-Q4_0.gguf"], b"old")  # never deleted here

    def test_an_existing_marker_is_not_rehashed(self):
        result, after, log = self.run_provision(
            remote_files={"models/m/model.gguf": WEIGHTS, "models/m/LICENSE": LICENSE,
                          "models/m/.complete": b"ok"}, hub={})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(log, [])
        self.assertIn(".complete already there", result.stdout)

    def test_force_uploads_again_and_an_unpinned_size_accepts_any_file(self):
        pins = [{"filename": "model.gguf", "approx_bytes": 0}, {"filename": "LICENSE"}]
        result, after, log = self.run_provision(
            remote_files={"models/m/model.gguf": WEIGHTS, "models/m/LICENSE": LICENSE},
            pins=pins, force=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("upload models/m/model.gguf", log)
        self.assertIn("upload models/m/LICENSE", log)
        self.assertEqual(after["models/m/.complete"], b"ok")


if __name__ == "__main__":
    unittest.main()
