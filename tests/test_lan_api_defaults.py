# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""scripts/lan_api_defaults.py: LAN harness defaults come from the core headers."""

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lan_api_defaults as lad  # noqa: E402


def header_int(rel, pattern):
    return int(re.search(pattern, (ROOT / rel).read_text(encoding="utf-8")).group(1))


class HeaderValues(unittest.TestCase):
    def test_port_is_the_header_constant(self):
        self.assertEqual(lad.DEFAULT_API_PORT,
                         header_int("include/xllama/api_port.h", r"kDefaultApiPort = (\d+);"))

    def test_recovery_limit_is_intervals_times_keepalive(self):
        intervals = header_int("include/xllama/sse.h", r"kClientGoneRecoveryIntervals = (\d+);")
        keepalive_ms = header_int("include/xllama/sse.h", r"kSseKeepaliveInterval\{(\d+)\}")
        self.assertEqual(lad.RECOVERY_LIMIT_S * 1000, intervals * keepalive_ms)

    def test_non_chat_roles_are_the_ones_role_is_chat_excludes(self):
        self.assertEqual(lad.NON_CHAT_ROLES, ("embedding", "transcription", "rerank"))
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / "routing_policy.h"
            base = ('inline bool role_is_a(std::string_view role) {\n    return role_equals(role, "a");\n}\n'
                    'inline bool role_is_b(std::string_view role) {\n    return role_equals(role, "b");\n}\n')
            header.write_text(base + "inline bool role_is_chat(std::string_view role) {\n"
                              "    return !role_is_a(role) && !role_is_b(role);\n}\n")
            self.assertEqual(lad.non_chat_roles(header), ("a", "b"))
            # A predicate this parser cannot read fails loudly instead of guessing.
            header.write_text(base + "inline bool role_is_chat(std::string_view role) {\n"
                              "    return role == \"chat\";\n}\n")
            with self.assertRaises(RuntimeError):
                lad.non_chat_roles(header)

    def test_missing_constant_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / "api_port.h"
            header.write_text("// no constant here\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                lad.default_api_port(header)


class PortOverride(unittest.TestCase):
    def test_default_without_api_port(self):
        self.assertEqual(lad.api_port({}), lad.DEFAULT_API_PORT)
        self.assertEqual(lad.api_port({"API_PORT": ""}), lad.DEFAULT_API_PORT)

    def test_api_port_overrides(self):
        self.assertEqual(lad.api_port({"API_PORT": "8080"}), 8080)
        self.assertEqual(lad.api_origin("10.0.0.2", {"API_PORT": "8080"}), "http://10.0.0.2:8080")
        self.assertEqual(lad.api_origin(environ={"XBOX_IP": "10.0.0.3"}),
                         f"http://10.0.0.3:{lad.DEFAULT_API_PORT}")

    def test_invalid_api_port_is_refused(self):
        for bad in ("port", "0", "65536", "-1", "80x"):
            with self.assertRaises(ValueError, msg=bad):
                lad.api_port({"API_PORT": bad})


class ShellHelper(unittest.TestCase):
    def run_shell(self, env):
        script = 'source scripts/lan-api-defaults.sh && echo "$API_PORT $XLLAMA_CLIENT_GONE_LIMIT_S"'
        full = {k: v for k, v in os.environ.items() if k != "API_PORT"}
        full.update(env)
        return subprocess.run(["bash", "-c", script], cwd=ROOT, env=full,
                              capture_output=True, text=True, check=False)

    def test_shell_reads_the_same_values(self):
        r = self.run_shell({})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split(), [str(lad.DEFAULT_API_PORT), str(lad.RECOVERY_LIMIT_S)])

    def test_shell_honours_api_port(self):
        r = self.run_shell({"API_PORT": "8080"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split()[0], "8080")

    def test_shell_refuses_a_non_numeric_port(self):
        r = self.run_shell({"API_PORT": "port"})
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
