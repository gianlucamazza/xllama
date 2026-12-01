#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""scripts/d3d12_selftest_contract.py: the selftest verifier reads its case
table, tolerances and throughput floors from the C++ sources that produce the
receipt, so a retune there reaches the verifier without a second literal."""

import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import d3d12_selftest_contract as contract  # noqa: E402

spec = importlib.util.spec_from_file_location("verify", ROOT / "scripts/verify-d3d12-selftest.py")
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)

HEADER = """
inline bool d3d12_selftest_speed_gated(std::string_view type, int n, int k, int ncols) {
    if (ncols != 1)
        return false;
    return !(type == "iq3_xxs" && n == 3 && k == 256);
}
inline constexpr double kD3d12SelftestDecodeMinGbs = 120.0;
inline constexpr double kD3d12SelftestIq3XxsDecodeMinGbs = 60.5;
inline constexpr double kD3d12SelftestRelTol = 2e-5;
inline constexpr double kD3d12SelftestRopeNmseTol = 3e-7;
"""
SOURCE = """
const SelftestCase kSelftestCases[] = {
    {GGML_TYPE_Q4_0, "q4_0", 8192, 2048, 1},
    // a comment between rows
    {GGML_TYPE_IQ3_XXS, "iq3_xxs", 1024, 1024, 7},
    {GGML_TYPE_IQ3_XXS, "iq3_xxs", 3, 256, 1},
};
const SelftestGetRowsCase kSelftestGetRowsCases[] = {
    {151936, 2048}, // Coder-3B
    {65536, 1024},
};
"""


def load(header=HEADER, source=SOURCE):
    with tempfile.TemporaryDirectory() as tmp:
        h, s = Path(tmp) / "h.h", Path(tmp) / "s.cpp"
        h.write_text(header)
        s.write_text(source)
        return contract.load(h, s)


class Parser(unittest.TestCase):
    def test_values_come_from_the_sources(self):
        c = load()
        self.assertEqual(c.rel_tol, 2e-5)
        self.assertEqual(c.rope_nmse_tol, 3e-7)
        self.assertEqual(c.decode_min_gbs, 120.0)
        self.assertEqual(c.iq3_xxs_decode_min_gbs, 60.5)
        self.assertEqual(c.mul_mat_cases, [("q4_0", 8192, 2048, 1), ("iq3_xxs", 1024, 1024, 7),
                                           ("iq3_xxs", 3, 256, 1)])
        self.assertEqual(c.get_rows_cases, [(151936, 2048), (65536, 1024)])
        self.assertEqual(c.speed_ungated, ("iq3_xxs", 3, 256))

    def test_floor_and_gate_follow_the_header_rule(self):
        c = load()
        self.assertTrue(c.speed_gated("q4_0", 8192, 2048, 1))
        self.assertFalse(c.speed_gated("q4_0", 1024, 1024, 7))  # only single-column rows
        self.assertFalse(c.speed_gated("iq3_xxs", 3, 256, 1))
        self.assertEqual(c.min_gbs("iq3_xxs"), 60.5)
        self.assertEqual(c.min_gbs("q6_k"), 120.0)

    def test_a_constant_that_is_gone_fails_closed(self):
        for name in ("kD3d12SelftestRelTol", "kD3d12SelftestRopeNmseTol",
                     "kD3d12SelftestDecodeMinGbs", "kD3d12SelftestIq3XxsDecodeMinGbs"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(RuntimeError, name):
                    load(header=HEADER.replace(name + " =", name + "Renamed ="))

    def test_an_empty_or_malformed_table_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, "kSelftestCases"):
            load(source=SOURCE.replace("kSelftestCases[]", "kOtherCases[]"))
        with self.assertRaisesRegex(RuntimeError, "kSelftestCases"):
            load(source=SOURCE.replace('{GGML_TYPE_Q4_0, "q4_0", 8192, 2048, 1},', "{broken},"))
        with self.assertRaisesRegex(RuntimeError, "kSelftestGetRowsCases"):
            load(source=SOURCE.replace("{151936, 2048}, // Coder-3B\n    {65536, 1024},", ""))

    def test_a_changed_gate_rule_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, "d3d12_selftest_speed_gated"):
            load(header=HEADER.replace("ncols != 1", "ncols > 2"))


class Repository(unittest.TestCase):
    def test_the_real_sources_parse(self):
        c = contract.load()
        self.assertGreaterEqual(len(c.mul_mat_cases), 20)
        self.assertEqual(len(c.mul_mat_cases), len(set(c.mul_mat_cases)))
        self.assertGreaterEqual(len(c.get_rows_cases), 2)
        self.assertGreater(c.decode_min_gbs, c.iq3_xxs_decode_min_gbs)
        self.assertLess(c.rope_nmse_tol, c.rel_tol)

    def test_the_verifier_uses_the_contract_not_its_own_numbers(self):
        # One decode row just under the floor fails; the same row passes once
        # the contract's floor is lowered. No literal floor in the verifier.
        real = verify.CONTRACT
        typ, n, k, cols = next(c for c in real.mul_mat_cases if real.speed_gated(*c))
        expected = verify.inventory(set(), False, False)
        rows = ["type,n,k,ncols,rel_err,gpu_ms,packed_gbs,ok,d3d12_ran,host,date,error"]
        for key in sorted(expected):
            gbs = real.min_gbs(key[0]) - 1 if key == (typ, n, k, cols) else 1000.0
            rows.append(f"{key[0]},{key[1]},{key[2]},{key[3]},0,0.1,{gbs},1,1,"
                        "xbox-series-s-declared,2026-12-01T00:00:00Z,-")
        text = "\n".join(rows) + "\n"
        with self.assertRaisesRegex(ValueError, "below"):
            verify.verify(io.StringIO(text))
        try:
            verify.CONTRACT = real._replace(decode_min_gbs=1.0, iq3_xxs_decode_min_gbs=1.0)
            self.assertEqual(verify.verify(io.StringIO(text)), len(expected))
        finally:
            verify.CONTRACT = real


if __name__ == "__main__":
    unittest.main()
