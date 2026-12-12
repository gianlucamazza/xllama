#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""scripts/compile-shaders.py: one emitter, one target table, and a staleness
check that needs no dxc."""

import contextlib
import importlib.util
import io
import json
import os
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("compile_shaders", ROOT / "scripts/compile-shaders.py")
cs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cs)

PIN = "1.2.3456"
COMMON = "// shared\nuint load(uint i) { return i; }\n"
MAIN = '// kernel\n#include "common.hlsli"\n[numthreads(NUM_THREADS, 1, 1)]\nvoid CSMain() { load(1); }\n'
SOLO = "void CSMain() {}\n"
DOC_HEAD = "# Arch\n\n## Shader pipeline\n\n"


def target(name, source, header, symbol, args=()):
    return {
        "name": name,
        "source": f"shaders/{source}",
        "entry": "CSMain",
        "profile": "cs_6_4",
        "args": list(args),
        "header": f"shaders/generated/{header}",
        "symbol": symbol,
        "purpose": f"{name} kernel",
    }


class NormaliseTests(unittest.TestCase):
    def test_line_comment_is_dropped(self):
        self.assertEqual(cs.normalise("a = 1; // note\nb = 2;\n"), "a = 1;\nb = 2;\n")

    def test_comment_only_lines_and_blank_lines_vanish(self):
        self.assertEqual(cs.normalise("// one\n\n  // two\na;\n\n"), "a;\n")

    def test_block_comment_spanning_lines(self):
        self.assertEqual(cs.normalise("a /* x\n y\n z */ b;\n"), "a b;\n")

    def test_block_comment_separates_tokens(self):
        self.assertEqual(cs.normalise("a/**/b\n"), "a b\n")

    def test_markers_nested_in_the_other_comment_kind(self):
        self.assertEqual(cs.normalise("a; // x /* y\nb; /* // */ c;\n"), "a;\nb; c;\n")

    def test_comment_markers_inside_a_string_are_code(self):
        text = '#include "a//b/*c*/.hlsli" // real\n'
        self.assertEqual(cs.normalise(text), '#include "a//b/*c*/.hlsli"\n')

    def test_escaped_quote_does_not_end_the_string(self):
        text = 's = "a\\"// still string"; // gone\n'
        self.assertEqual(cs.normalise(text), 's = "a\\"// still string";\n')

    def test_whitespace_inside_a_string_is_kept(self):
        self.assertEqual(cs.normalise('s = "a   b";\n'), 's = "a   b";\n')

    def test_char_literal_with_a_quote_and_slashes(self):
        self.assertEqual(cs.normalise("c = '\"'; d = '/'; // x\n"), "c = '\"'; d = '/';\n")

    def test_unterminated_literal_ends_at_the_line(self):
        self.assertEqual(cs.normalise("#error don't\na; // x\n"), "#error don't\na;\n")

    def test_division_is_not_a_comment(self):
        self.assertEqual(cs.normalise("a = b / c * d;\n"), "a = b / c * d;\n")

    def test_backslash_newline_continues_a_line_comment(self):
        self.assertEqual(cs.normalise("a; // note \\\n still note\nb;\n"), "a;\nb;\n")

    def test_macro_continuation_is_spliced(self):
        one = cs.normalise("#define F(x) \\\n    (x + 1)\n")
        self.assertEqual(one, "#define F(x) (x + 1)\n")
        # A blank line ends the macro: that is different code.
        self.assertNotEqual(one, cs.normalise("#define F(x)\n\n    (x + 1)\n"))

    def test_function_like_macro_spacing_is_preserved(self):
        self.assertNotEqual(cs.normalise("#define F(x) x\n"), cs.normalise("#define F (x) x\n"))

    def test_indentation_trailing_space_and_crlf_do_not_matter(self):
        self.assertEqual(cs.normalise("\tif (a)   {\r\n\t\tb;  \r\n\t}\r\n"), "if (a) {\nb;\n}\n")

    def test_code_change_is_visible(self):
        self.assertNotEqual(cs.normalise("a = 1;\n"), cs.normalise("a = 2;\n"))

    def test_unterminated_block_comment_is_refused(self):
        with self.assertRaises(cs.ShaderError):
            cs.normalise("a; /* never closed\nb;\n")


class Tree(unittest.TestCase):
    """A small repository: two targets from one source with an include, and one
    standalone target."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "shaders/generated").mkdir(parents=True)
        (self.root / ".github").mkdir()
        (self.root / "docs").mkdir()
        (self.root / ".github/tool-versions.conf").write_text(f"# pins\nDXC_VERSION={PIN}\n")
        self.write("shaders/common.hlsli", COMMON)
        self.write("shaders/main.hlsl", MAIN)
        self.write("shaders/solo.hlsl", SOLO)
        self.targets = [
            target("main_t64", "main.hlsl", "main_t64_dxil.h", "kMainT64Dxil", ["-D", "NUM_THREADS=64"]),
            target("main_t128", "main.hlsl", "main_t128_dxil.h", "kMainT128Dxil", ["-D", "NUM_THREADS=128"]),
            target("solo", "solo.hlsl", "solo_dxil.h", "kSoloDxil"),
        ]
        self.save_table()
        for i, t in enumerate(self.targets):
            blob = bytes(range(i, i + 30))
            self.write(t["header"], cs.render_header(t, blob, cs.source_hash(self.root, t)))
        self.write("docs/architecture.md", DOC_HEAD + cs.doc_block(self.targets) + "\nAfter.\n")

    def write(self, rel, text):
        (self.root / rel).write_text(text, encoding="utf-8")

    def read(self, rel):
        return (self.root / rel).read_text(encoding="utf-8")

    def save_table(self):
        self.write("shaders/targets.json", json.dumps({"targets": self.targets}))

    def errors(self):
        return cs.check(self.root)

    def assert_one_error(self, *needles):
        errors = self.errors()
        self.assertEqual(len(errors), 1, errors)
        for needle in needles:
            self.assertIn(needle, errors[0])


class PackageTests(Tree):
    def package(self, stale=False):
        path = self.root / "xllama.msix"
        blobs = [cs.header_blob(self.read(t["header"])) for t in self.targets]
        if stale:
            blobs[1] = b"old bytecode"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("xllama.exe", b"MZ" + b"\x00".join(blobs))
            archive.writestr("other.dll", cs.header_blob(self.read(self.targets[1]["header"])))
        return path

    def test_shaders_must_match_the_bytes_in_the_packaged_executable(self):
        cs.check_msix_shaders(self.root, self.package())

    def test_stale_shader_fails_even_if_current_bytes_are_in_another_package_member(self):
        with self.assertRaisesRegex(cs.ShaderError, "main_t128"):
            cs.check_msix_shaders(self.root, self.package(stale=True))


class HashTests(Tree):
    def digest(self, i=0):
        return cs.source_hash(self.root, self.targets[i])

    def test_comment_edit_in_the_source_keeps_the_hash(self):
        before = self.digest()
        self.write("shaders/main.hlsl", MAIN.replace("// kernel", "// kernel, see\n// the root signature"))
        self.assertEqual(self.digest(), before)

    def test_comment_edit_in_an_include_keeps_the_hash(self):
        before = self.digest()
        self.write("shaders/common.hlsli", "/* moved */\n" + COMMON)
        self.assertEqual(self.digest(), before)

    def test_code_edit_in_the_source_changes_the_hash(self):
        before = self.digest()
        self.write("shaders/main.hlsl", MAIN.replace("load(1)", "load(2)"))
        self.assertNotEqual(self.digest(), before)

    def test_code_edit_in_an_include_changes_the_hash(self):
        before = self.digest()
        self.write("shaders/common.hlsli", COMMON.replace("return i", "return i + 1"))
        self.assertNotEqual(self.digest(), before)

    def test_include_of_an_include_is_hashed(self):
        self.write("shaders/common.hlsli", '#include "deep.hlsli"\n' + COMMON)
        self.write("shaders/deep.hlsli", "#define DEEP 1\n")
        before = self.digest()
        self.assertEqual(
            cs.source_files(self.root, self.targets[0]),
            ["shaders/main.hlsl", "shaders/common.hlsli", "shaders/deep.hlsli"],
        )
        self.write("shaders/deep.hlsli", "#define DEEP 2\n")
        self.assertNotEqual(self.digest(), before)

    def test_include_cycle_terminates(self):
        self.write("shaders/common.hlsli", '#include "main.hlsl"\n' + COMMON)
        self.assertEqual(len(cs.source_files(self.root, self.targets[0])), 2)

    def test_defines_profile_and_entry_are_part_of_the_hash(self):
        base = self.digest()
        self.assertNotEqual(self.digest(1), base)
        for key, value in (("profile", "cs_6_0"), ("entry", "Main2"), ("args", ["-denorm", "preserve"])):
            changed = dict(self.targets[0], **{key: value})
            self.assertNotEqual(cs.source_hash(self.root, changed), base, key)

    def test_header_name_and_symbol_are_not_compile_inputs(self):
        changed = dict(self.targets[0], symbol="kOther", header="shaders/generated/o.h", purpose="x")
        self.assertEqual(cs.source_hash(self.root, changed), self.digest())

    def test_missing_include_is_refused(self):
        (self.root / "shaders/common.hlsli").unlink()
        with self.assertRaisesRegex(cs.ShaderError, "common.hlsli"):
            self.digest()

    def test_include_that_is_not_a_quoted_path_is_refused(self):
        self.write("shaders/main.hlsl", "#include COMMON_PATH\n" + SOLO)
        with self.assertRaisesRegex(cs.ShaderError, "#include"):
            self.digest()

    def test_line_dependent_source_is_refused(self):
        self.write("shaders/solo.hlsl", "static const uint k = __LINE__;\n" + SOLO)
        with self.assertRaisesRegex(cs.ShaderError, "__LINE__"):
            self.digest(2)

    def test_include_search_path_argument_is_refused(self):
        with self.assertRaisesRegex(cs.ShaderError, "-I"):
            cs.source_hash(self.root, dict(self.targets[0], args=["-I", "elsewhere"]))


class HeaderTests(Tree):
    def test_render_and_parse_round_trip(self):
        blob = bytes(range(256)) * 3 + b"\x00\xff"
        text = cs.render_header(self.targets[0], blob, "ab" * 32)
        self.assertEqual(cs.header_blob(text), blob)
        self.assertEqual(cs.header_hash(text), "ab" * 32)
        self.assertIn("// Source: shaders/main.hlsl -D NUM_THREADS=64 (cs_6_4 CSMain)\n", text)
        self.assertIn(f"static const size_t kMainT64DxilSize = {len(blob)};\n", text)
        self.assertTrue(text.endswith("// clang-format on\n"))

    def test_blob_is_read_from_a_header_without_a_hash_line(self):
        blob = bytes([7, 8, 9] * 9)
        legacy = cs.render_header(self.targets[0], blob, "0" * 64)
        legacy = "\n".join(line for line in legacy.splitlines() if "Source-SHA256" not in line) + "\n"
        self.assertIsNone(cs.header_hash(legacy))
        self.assertEqual(cs.header_blob(legacy), blob)

    def test_rehash_rewrites_the_comment_and_keeps_the_blob(self):
        rel = self.targets[0]["header"]
        blob = cs.header_blob(self.read(rel))
        self.write("shaders/main.hlsl", MAIN.replace("load(1)", "load(2)"))
        self.assertEqual(len(self.errors()), 2)  # both widths compile main.hlsl
        self.assertEqual(cs.rehash(self.root, ["main_*"]), 2)
        self.assertEqual(self.errors(), [])
        self.assertEqual(cs.header_blob(self.read(rel)), blob)


class CheckTests(Tree):
    def test_clean_tree_passes(self):
        self.assertEqual(self.errors(), [])

    def test_comment_only_edit_passes(self):
        self.write("shaders/common.hlsli", "// reworded\n" + COMMON)
        self.assertEqual(self.errors(), [])

    def test_source_changed_without_regenerating(self):
        self.write("shaders/solo.hlsl", "void CSMain() { int a = 1; }\n")
        self.assert_one_error("shaders/generated/solo_dxil.h", "stale")

    def test_include_changed_without_regenerating(self):
        self.write("shaders/common.hlsli", COMMON.replace("return i", "return i * 2"))
        errors = self.errors()
        self.assertEqual(len(errors), 2, errors)
        self.assertTrue(all("stale" in e for e in errors))

    def test_changed_define_without_regenerating(self):
        self.targets[0]["args"] = ["-D", "NUM_THREADS=32"]
        self.save_table()
        errors = self.errors()
        self.assertTrue(any("main_t64_dxil.h" in e and "stale" in e for e in errors), errors)

    def test_header_with_no_target(self):
        t = target("ghost", "solo.hlsl", "ghost_dxil.h", "kGhostDxil")
        self.write(t["header"], cs.render_header(t, b"\x01", cs.source_hash(self.root, t)))
        self.assert_one_error("shaders/generated/ghost_dxil.h", "no target")

    def test_target_with_no_header(self):
        (self.root / self.targets[2]["header"]).unlink()
        self.assert_one_error("solo", "shaders/generated/solo_dxil.h", "missing")

    def test_shader_source_with_no_target(self):
        self.write("shaders/extra.hlsl", SOLO)
        self.assert_one_error("shaders/extra.hlsl", "no target")

    def test_include_file_nothing_includes(self):
        self.write("shaders/unused.hlsli", "#define U 1\n")
        self.assert_one_error("shaders/unused.hlsli")

    def test_header_without_a_hash_line(self):
        rel = self.targets[2]["header"]
        self.write(rel, "\n".join(l for l in self.read(rel).splitlines() if "SHA256" not in l) + "\n")
        self.assert_one_error("solo_dxil.h", "Source-SHA256")

    def test_hand_edited_header_is_not_what_the_emitter_writes(self):
        rel = self.targets[2]["header"]
        self.write(rel, self.read(rel).replace("kSoloDxil", "kRenamedDxil"))
        self.assert_one_error("solo_dxil.h", "emitter")

    def test_duplicate_target_name_or_header(self):
        self.targets.append(dict(self.targets[2]))
        self.save_table()
        self.assertTrue(any("duplicate" in e for e in self.errors()))

    def test_target_whose_source_is_missing(self):
        (self.root / "shaders/solo.hlsl").unlink()
        self.assert_one_error("solo", "shaders/solo.hlsl")

    def test_architecture_table_out_of_date(self):
        self.targets[2]["purpose"] = "renamed purpose"
        self.save_table()
        self.assert_one_error("docs/architecture.md", "--docs")

    def test_docs_rewrites_only_the_block(self):
        self.targets[2]["purpose"] = "renamed purpose"
        self.save_table()
        cs.write_docs(self.root)
        text = self.read("docs/architecture.md")
        self.assertTrue(text.startswith(DOC_HEAD) and text.endswith("\nAfter.\n"))
        self.assertIn("renamed purpose", text)
        self.assertEqual(self.errors(), [])


class CompileTests(Tree):
    def fake_dxc(self, version):
        """Writes its argument list as the 'blob', so the test sees the command."""
        path = self.root / "fake-dxc"
        path.write_text(
            "#!/usr/bin/env bash\n"
            f'if [[ "$1" == --version ]]; then echo "libdxcompiler.so: 1.2(77-abc)({version}.5)"; exit 0; fi\n'
            'out=""; prev=""\n'
            'for a in "$@"; do [[ "$prev" == -Fo ]] && out="$a"; prev="$a"; done\n'
            'printf "%s|" "${@:1:$#-3}" > "$out"\n'
        )
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return str(path)

    def compile(self, patterns, dxc):
        with contextlib.redirect_stdout(io.StringIO()):
            return cs.compile_targets(self.root, patterns, dxc)

    def test_compile_writes_a_header_the_check_accepts(self):
        self.write("shaders/main.hlsl", MAIN.replace("load(1)", "load(3)"))
        self.assertEqual(len(self.errors()), 2)
        self.assertEqual(self.compile(["main_t*"], self.fake_dxc(PIN)), 2)
        self.assertEqual(self.errors(), [])
        blob = cs.header_blob(self.read(self.targets[0]["header"]))
        self.assertEqual(blob, b"-T|cs_6_4|-E|CSMain|-D|NUM_THREADS=64|")

    def test_other_targets_are_left_alone(self):
        before = self.read(self.targets[2]["header"])
        self.compile(["main_t64"], self.fake_dxc(PIN))
        self.assertEqual(self.read(self.targets[2]["header"]), before)

    def test_another_dxc_release_is_refused(self):
        before = self.read(self.targets[0]["header"])
        with self.assertRaisesRegex(cs.ShaderError, PIN):
            self.compile([], self.fake_dxc("1.2.34567"))
        self.assertEqual(self.read(self.targets[0]["header"]), before)

    def test_missing_dxc_is_refused(self):
        with self.assertRaisesRegex(cs.ShaderError, "dxc"):
            self.compile([], str(self.root / "no-such-dxc"))

    def test_unknown_target_is_refused(self):
        with self.assertRaisesRegex(cs.ShaderError, "nothing"):
            self.compile(["nothing"], self.fake_dxc(PIN))

    def test_missing_pin_is_refused(self):
        self.write(".github/tool-versions.conf", "# none\n")
        with self.assertRaisesRegex(cs.ShaderError, "DXC_VERSION"):
            self.compile([], self.fake_dxc(PIN))


class RepositoryTests(unittest.TestCase):
    def test_committed_headers_match_their_sources(self):
        self.assertEqual(cs.check(ROOT), [])

    def test_every_committed_header_is_a_table_target(self):
        targets = cs.load_targets(ROOT)
        on_disk = sorted(p.name for p in (ROOT / "shaders/generated").iterdir())
        self.assertEqual(sorted(Path(t["header"]).name for t in targets), on_disk)

    def test_cli_check_exits_zero(self):
        self.assertEqual(os.system(f"python3 {ROOT}/scripts/compile-shaders.py --check >/dev/null"), 0)


if __name__ == "__main__":
    unittest.main()
