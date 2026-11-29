#!/usr/bin/env python3
"""Device Portal curl helper must not put credentials on process argv."""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "scripts/wdp-curl-auth.sh"

# Distinctive values so a leak is unambiguous. Not a real account.
USER = "wdp-test-user"
PASS = r'wdp-test-pass-NOT-ON-ARGV-"quote\slash'


STUB_CURL = r"""#!/bin/sh
# Record argv (NUL-separated) and copy the curl -K config, if any.
: >"$WDP_ARGV_LOG"
printf '%s\0' "$0" "$@" >>"$WDP_ARGV_LOG"
prev=
for a in "$@"; do
	if [ "$prev" = "-K" ]; then
		cp "$a" "$WDP_CFG_COPY"
		stat -c '%a' "$a" >"$WDP_CFG_MODE"
		break
	fi
	prev=$a
done
exit 0
"""

DRIVER = r"""
set -euo pipefail
# shellcheck disable=SC1091
source "$HELPER"
wdp_setup_curl_auth
printf '%s\n' "${WDP_CURL_CONFIG_DIR}" >"$DIR_OUT"
curl "${CURL_AUTH[@]}" --fail "https://example.invalid/api/app/packagemanager/packages"
"""


class WdpCurlAuthTests(unittest.TestCase):
    def _run_helper(self, extra_env=None, bash_args=None, driver=DRIVER, keep_marker=False):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stub_dir = tmp_path / "bin"
            stub_dir.mkdir()
            stub = stub_dir / "curl"
            stub.write_text(STUB_CURL, encoding="utf-8")
            stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
            argv_log = tmp_path / "argv.bin"
            cfg_copy = tmp_path / "curl.cfg.copy"
            cfg_mode = tmp_path / "curl.cfg.mode"
            dir_out = tmp_path / "config.dir"
            env = os.environ.copy()
            env["PATH"] = str(stub_dir) + os.pathsep + env.get("PATH", "")
            env["TMPDIR"] = str(tmp_path)
            env["XBOX_USER"] = USER
            env["XBOX_PASS"] = PASS
            env["HELPER"] = str(HELPER)
            env["WDP_ARGV_LOG"] = str(argv_log)
            env["WDP_CFG_COPY"] = str(cfg_copy)
            env["WDP_CFG_MODE"] = str(cfg_mode)
            env["DIR_OUT"] = str(dir_out)
            if extra_env:
                env.update(extra_env)
            cmd = ["bash"]
            if bash_args:
                cmd.extend(bash_args)
            cmd.extend(["-c", driver])
            result = subprocess.run(
                cmd,
                cwd=str(tmp_path),
                env=env,
                capture_output=True,
                text=True,
            )
            recorded = argv_log.read_bytes() if argv_log.is_file() else b""
            cfg = cfg_copy.read_bytes() if cfg_copy.is_file() else b""
            mode = cfg_mode.read_text(encoding="utf-8").strip() if cfg_mode.is_file() else ""
            config_dir = dir_out.read_text(encoding="utf-8").strip() if dir_out.is_file() else ""
            config_gone = bool(config_dir) and not Path(config_dir).exists()
            if keep_marker:
                marker = Path(str(dir_out) + ".prev")
                self.prev_marker = marker.read_text(encoding="utf-8") if marker.is_file() else ""
            return result, recorded, cfg, mode, config_dir, config_gone

    def test_password_not_on_curl_argv_and_temp_gone(self):
        result, recorded, cfg, mode, config_dir, config_gone = self._run_helper()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(recorded, "stub curl did not record argv")
        self.assertNotIn(PASS.encode(), recorded)
        self.assertNotIn(USER.encode(), recorded)
        args = recorded.split(b"\0")
        self.assertIn(b"-K", args)
        self.assertNotIn(b"-u", args)
        self.assertIn(b"--basic", args)
        self.assertIn(b"-k", args)
        self.assertIn(b"-sS", args)
        self.assertTrue(cfg, "stub curl did not copy the -K config")
        self.assertEqual(mode, "600")
        self.assertTrue(config_dir, "helper did not report its temp dir")
        self.assertTrue(config_gone, "curl -K temp dir was not removed on EXIT")

    def test_prior_exit_trap_still_runs(self):
        # A caller that sets its own EXIT trap before setup (install-latest-build.sh)
        # must keep it: the helper chains it after removing the curl config.
        driver = (
            "set -euo pipefail\n"
            "cleanup() { printf 'prev ran\\n' >\"$DIR_OUT.prev\"; }\n"
            "trap cleanup EXIT\n" + DRIVER.split("set -euo pipefail\n", 1)[1]
        )
        result, *_rest, config_gone = self._run_helper(driver=driver, keep_marker=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(config_gone, "curl -K temp dir was not removed on EXIT")
        self.assertEqual(self.prev_marker, "prev ran\n", result.stderr)

    def test_prior_exit_trap_with_quotes_still_runs(self):
        # trap -p re-quotes embedded single quotes as '\''; the chained body must
        # survive that round trip.
        driver = (
            "set -euo pipefail\n"
            "trap \"printf '%s\\n' 'it'\\''s here' >\\\"\\$DIR_OUT.prev\\\"\" EXIT\n"
            + DRIVER.split("set -euo pipefail\n", 1)[1]
        )
        result, *_ = self._run_helper(driver=driver, keep_marker=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.prev_marker, "it's here\n", result.stderr)

    def test_set_x_does_not_echo_credentials(self):
        result, recorded, *_ = self._run_helper(bash_args=["-x"])
        self.assertEqual(result.returncode, 0, result.stderr)
        combined = result.stdout + result.stderr
        self.assertNotIn(PASS, combined)
        self.assertNotIn(USER, combined)
        self.assertTrue(recorded, "stub curl did not record argv")
        self.assertNotIn(PASS.encode(), recorded)


class WdpBaseUrlTests(unittest.TestCase):
    """wdp_base_url is the one place console scripts build the portal URL."""

    def _base_url(self, extra_env):
        env = {k: v for k, v in os.environ.items() if k != "WDP_PORT"}
        env.update({"XBOX_IP": "192.0.2.7", **extra_env})
        return subprocess.run(
            ["bash", "-c", f'source "{HELPER}"; wdp_base_url'],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

    def test_default_port(self):
        result = self._base_url({})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "https://192.0.2.7:11443")

    def test_wdp_port_overrides(self):
        result = self._base_url({"WDP_PORT": "8443"})
        self.assertEqual(result.stdout, "https://192.0.2.7:8443")

    def test_missing_ip_fails(self):
        env = {k: v for k, v in os.environ.items() if k not in ("XBOX_IP", "WDP_PORT")}
        result = subprocess.run(
            ["bash", "-c", f'source "{HELPER}"; wdp_base_url'],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("XBOX_IP not set", result.stderr)

    def test_python_harness_reads_the_helper_default(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "console_test", ROOT / "scripts/console_test.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        old = {k: os.environ.get(k) for k in ("XBOX_IP", "WDP_PORT")}
        try:
            os.environ["XBOX_IP"] = "192.0.2.7"
            os.environ.pop("WDP_PORT", None)
            self.assertEqual(module.wdp_base_url(), "https://192.0.2.7:11443")
            os.environ["WDP_PORT"] = "8443"
            self.assertEqual(module.wdp_base_url(), "https://192.0.2.7:8443")
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
