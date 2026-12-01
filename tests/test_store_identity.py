#!/usr/bin/env python3
"""Store SKU identity: placeholders in the repo, injection from env, fail-closed."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/inject-store-identity.py"
STORE_MANIFEST = ROOT / "uwp/AppxManifest.store.xml"
DEV_MANIFEST = ROOT / "uwp/AppxManifest.xml"
SPEC = importlib.util.spec_from_file_location("inject_store_identity", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

# Distinctive fakes so a leak is unambiguous. Not Partner Center values.
FAKE_NAME = "Contoso.ExampleApp.NotARealStoreId"
FAKE_PUBLISHER = "CN=Example-Publisher-Not-A-Real-CN"
FAKE_DISPLAY = "Example Publisher Display"

STORE_TEMPLATE = """<?xml version="1.0" encoding="utf-8"?>
<Package xmlns="http://schemas.microsoft.com/appx/manifest/foundation/windows10">
  <Identity
    Name="{name}"
    Publisher="{publisher}"
    Version="1.12.0.0"
    ProcessorArchitecture="x64" />
  <Properties>
    <DisplayName>xllama</DisplayName>
    <PublisherDisplayName>{display}</PublisherDisplayName>
  </Properties>
</Package>
"""


def _run(path: Path, env: dict[str, str] | None = None, extra_args: list[str] | None = None):
    cmd = [sys.executable, str(SCRIPT)]
    if extra_args:
        cmd.extend(extra_args)
    cmd.append(str(path))
    merged = os.environ.copy()
    for key in (MODULE.ENV_NAME, MODULE.ENV_PUBLISHER, MODULE.ENV_DISPLAY):
        merged.pop(key, None)
    if env:
        merged.update(env)
    return subprocess.run(cmd, capture_output=True, text=True, check=False, env=merged)


class StoreIdentityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write(self, name: str, publisher: str, display: str) -> Path:
        path = self.dir / "AppxManifest.store.xml"
        path.write_text(
            STORE_TEMPLATE.format(name=name, publisher=publisher, display=display),
            encoding="utf-8",
        )
        return path

    def test_committed_store_manifest_is_placeholders_only(self) -> None:
        text = STORE_MANIFEST.read_text(encoding="utf-8")
        self.assertEqual(MODULE.check_committed_store_manifest(text), [])
        self.assertNotIn(MODULE.TEST_IDENTITY_NAME, text)
        self.assertNotIn(MODULE.TEST_PUBLISHER, text)
        identity_pub = MODULE._IDENTITY_PUBLISHER.search(text)
        self.assertIsNotNone(identity_pub)
        assert identity_pub is not None
        self.assertNotIn('Publisher="CN=', identity_pub.group(0))

    def test_check_cli_accepts_the_committed_file(self) -> None:
        result = _run(STORE_MANIFEST, extra_args=["--check"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_check_rejects_the_test_identity(self) -> None:
        path = self._write(
            MODULE.TEST_IDENTITY_NAME, MODULE.TEST_PUBLISHER, MODULE.TEST_DISPLAY
        )
        errors = MODULE.check_committed_store_manifest(path.read_text(encoding="utf-8"))
        self.assertTrue(errors)
        result = _run(path, extra_args=["--check"])
        self.assertEqual(result.returncode, 1)
        self.assertIn("test", result.stderr.lower())
        self.assertNotIn(MODULE.TEST_PUBLISHER, result.stdout)

    def test_check_rejects_a_real_publisher_cn(self) -> None:
        path = self._write(FAKE_NAME, FAKE_PUBLISHER, FAKE_DISPLAY)
        errors = MODULE.check_committed_store_manifest(path.read_text(encoding="utf-8"))
        self.assertTrue(any("Publisher CN" in e or "placeholder" in e for e in errors))

    def test_missing_secrets_fail_closed_and_leave_the_file(self) -> None:
        path = self._write(
            MODULE.PLACEHOLDER_NAME, MODULE.PLACEHOLDER_PUBLISHER, MODULE.PLACEHOLDER_DISPLAY
        )
        before = path.read_text(encoding="utf-8")
        result = _run(path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing", result.stderr.lower())
        self.assertEqual(path.read_text(encoding="utf-8"), before)
        self.assertNotIn(FAKE_PUBLISHER, result.stdout + result.stderr)

    def test_test_identity_as_secret_is_refused(self) -> None:
        path = self._write(
            MODULE.PLACEHOLDER_NAME, MODULE.PLACEHOLDER_PUBLISHER, MODULE.PLACEHOLDER_DISPLAY
        )
        result = _run(
            path,
            {
                MODULE.ENV_NAME: MODULE.TEST_IDENTITY_NAME,
                MODULE.ENV_PUBLISHER: MODULE.TEST_PUBLISHER,
                MODULE.ENV_DISPLAY: MODULE.TEST_DISPLAY,
            },
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("test identity", result.stderr.lower())
        self.assertIn(MODULE.PLACEHOLDER_NAME, path.read_text(encoding="utf-8"))

    def test_injection_replaces_placeholders_without_logging_values(self) -> None:
        path = self._write(
            MODULE.PLACEHOLDER_NAME, MODULE.PLACEHOLDER_PUBLISHER, MODULE.PLACEHOLDER_DISPLAY
        )
        result = _run(
            path,
            {
                MODULE.ENV_NAME: FAKE_NAME,
                MODULE.ENV_PUBLISHER: FAKE_PUBLISHER,
                MODULE.ENV_DISPLAY: FAKE_DISPLAY,
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        text = path.read_text(encoding="utf-8")
        self.assertIn(f'Name="{FAKE_NAME}"', text)
        self.assertIn(f'Publisher="{FAKE_PUBLISHER}"', text)
        self.assertIn(f"<PublisherDisplayName>{FAKE_DISPLAY}</PublisherDisplayName>", text)
        self.assertNotIn(MODULE.PLACEHOLDER_NAME, text)
        combined = result.stdout + result.stderr
        self.assertNotIn(FAKE_NAME, combined)
        self.assertNotIn(FAKE_PUBLISHER, combined)
        self.assertNotIn(FAKE_DISPLAY, combined)
        argv = " ".join(map(str, result.args))
        self.assertNotIn(FAKE_NAME, argv)
        self.assertNotIn(FAKE_PUBLISHER, argv)

    def test_injection_refuses_to_rewrite_the_committed_manifest(self) -> None:
        before = STORE_MANIFEST.read_text(encoding="utf-8")
        result = _run(
            STORE_MANIFEST,
            {
                MODULE.ENV_NAME: FAKE_NAME,
                MODULE.ENV_PUBLISHER: FAKE_PUBLISHER,
                MODULE.ENV_DISPLAY: FAKE_DISPLAY,
            },
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("in place", result.stderr.lower())
        self.assertEqual(STORE_MANIFEST.read_text(encoding="utf-8"), before)
        self.assertIn(MODULE.PLACEHOLDER_NAME, before)

    def test_injection_writes_output_and_leaves_the_source(self) -> None:
        path = self._write(
            MODULE.PLACEHOLDER_NAME, MODULE.PLACEHOLDER_PUBLISHER, MODULE.PLACEHOLDER_DISPLAY
        )
        dest = self.dir / "injected.xml"
        before = path.read_text(encoding="utf-8")
        result = _run(
            path,
            {
                MODULE.ENV_NAME: FAKE_NAME,
                MODULE.ENV_PUBLISHER: FAKE_PUBLISHER,
                MODULE.ENV_DISPLAY: FAKE_DISPLAY,
            },
            extra_args=["--output", str(dest)],
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(path.read_text(encoding="utf-8"), before)
        text = dest.read_text(encoding="utf-8")
        self.assertIn(f'Name="{FAKE_NAME}"', text)
        self.assertIn(f'Publisher="{FAKE_PUBLISHER}"', text)
        combined = result.stdout + result.stderr
        self.assertNotIn(FAKE_NAME, combined)
        self.assertNotIn(FAKE_PUBLISHER, combined)

    def test_injection_is_idempotent_when_values_already_match(self) -> None:
        path = self._write(FAKE_NAME, FAKE_PUBLISHER, FAKE_DISPLAY)
        result = _run(
            path,
            {
                MODULE.ENV_NAME: FAKE_NAME,
                MODULE.ENV_PUBLISHER: FAKE_PUBLISHER,
                MODULE.ENV_DISPLAY: FAKE_DISPLAY,
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_store_title_is_xllama_only_and_tdf_is_xbox(self) -> None:
        text = STORE_MANIFEST.read_text(encoding="utf-8")
        self.assertRegex(text, r"<DisplayName>xllama</DisplayName>")
        self.assertIn('DisplayName="xllama"', text)
        self.assertIn('ShortName="xllama"', text)
        # Title / DisplayName only. Comments and Description may mention Xbox.
        self.assertNotRegex(text, r"<DisplayName>[^<]*Xbox")
        self.assertNotRegex(text, r'DisplayName="[^"]*Xbox')
        self.assertNotRegex(text, r'ShortName="[^"]*Xbox')
        self.assertIn('Name="Windows.Xbox"', text)
        self.assertNotRegex(text, r'<TargetDeviceFamily\s+Name="Windows.Desktop"')
        dev = DEV_MANIFEST.read_text(encoding="utf-8")
        self.assertIn("Windows.Desktop", dev)

    def test_store_and_dev_share_the_semantic_version_triple(self) -> None:
        def triple(path: Path) -> tuple[str, str, str]:
            text = path.read_text(encoding="utf-8")
            match = MODULE._IDENTITY_VERSION.search(text)
            self.assertIsNotNone(match, path)
            assert match is not None
            return match.group(2), match.group(3), match.group(4)

        self.assertEqual(triple(STORE_MANIFEST), triple(DEV_MANIFEST))
        store_rev = MODULE._IDENTITY_VERSION.search(STORE_MANIFEST.read_text(encoding="utf-8"))
        self.assertIsNotNone(store_rev)
        assert store_rev is not None
        self.assertEqual(store_rev.group(5), "0")

    def test_store_manifest_declares_vclibs(self) -> None:
        # Same Name / MinVersion / Publisher as AppxManifest.xml. The Store
        # installs Microsoft.VCLibs.140.00 from this declaration.
        ns = {"m": "http://schemas.microsoft.com/appx/manifest/foundation/windows10"}
        store = ET.parse(STORE_MANIFEST).getroot()
        deps = store.findall("m:Dependencies/m:PackageDependency", ns)
        vclibs = [d for d in deps if d.get("Name") == "Microsoft.VCLibs.140.00"]
        self.assertEqual(len(vclibs), 1, deps)
        self.assertEqual(vclibs[0].get("MinVersion"), "14.0.0.0")
        self.assertEqual(
            vclibs[0].get("Publisher"),
            "CN=Microsoft Corporation, O=Microsoft Corporation, L=Redmond, "
            "S=Washington, C=US",
        )
        dev = ET.parse(DEV_MANIFEST).getroot()
        dev_deps = [
            d
            for d in dev.findall("m:Dependencies/m:PackageDependency", ns)
            if d.get("Name") == "Microsoft.VCLibs.140.00"
        ]
        self.assertEqual(len(dev_deps), 1)
        self.assertEqual(dev_deps[0].get("MinVersion"), vclibs[0].get("MinVersion"))
        self.assertEqual(dev_deps[0].get("Publisher"), vclibs[0].get("Publisher"))

    def test_committed_store_xml_is_well_formed(self) -> None:
        # XML comments cannot contain "--"; a flag like --output in a comment
        # breaks MSBuild and every ElementTree parse of the vcxproj.
        ET.parse(STORE_MANIFEST)
        ET.parse(DEV_MANIFEST)
        ET.parse(ROOT / "uwp/xllama.vcxproj")


if __name__ == "__main__":
    unittest.main()
