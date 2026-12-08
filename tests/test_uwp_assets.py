#!/usr/bin/env python3
"""UWP package logos, splash, and DefaultTile / VCLibs declarations (#971)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import struct
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "uwp/Assets"
SVG = ROOT / "docs/assets/social.svg"
GEN = ROOT / "scripts/gen-uwp-assets.py"
DEV_MANIFEST = ROOT / "uwp/AppxManifest.xml"
STORE_MANIFEST = ROOT / "uwp/AppxManifest.store.xml"
VCXPROJ = ROOT / "uwp/xllama.vcxproj"
MAINPAGE = ROOT / "uwp/MainPage.cpp"
HISTORY = ROOT / "uwp/mainpage-history.cpp"
SETTINGS = ROOT / "uwp/mainpage-settings.cpp"
USING_THE_APP = ROOT / "docs/using-the-app.md"
LICENSES = ROOT / "LICENSES"
MANIFEST_JSON = ROOT / "uwp/models/manifest.json"
MSBUILD_NS = "http://schemas.microsoft.com/developer/msbuild/2003"
APPX_NS = "http://schemas.microsoft.com/appx/manifest/foundation/windows10"
UAP_NS = "http://schemas.microsoft.com/appx/manifest/uap/windows10"

PNG_SIG = b"\x89PNG\r\n\x1a\n"
# Placeholder tiles were a near-solid colour. A real mark has many RGBA values
# even at 16px (file size alone is a poor check: a 16px PNG compresses to ~190 B).
MIN_UNIQUE_RGBA = 8

STORE_DISCLAIMER = (
    "xllama runs language models on this device. Your prompts and replies are "
    "processed on the console and are not sent to the developer. No model comes "
    "with the app: after this notice you choose one, and the app connects to the "
    "internet to download model files from Hugging Face only when you choose a "
    "model. The download request shows your IP address and the model you chose to "
    "the service that hosts the file. If you open \"Report inappropriate generated "
    "content\" in Settings, your browser opens a public GitHub page, and anything "
    "you submit there is visible on GitHub. Generated text can be inaccurate, "
    "biased, or inappropriate. Independent project, not affiliated with or "
    "endorsed by Microsoft."
)
DEV_DISCLAIMER = (
    "xllama runs language and image models on this device. Your prompts and "
    "replies are processed on the console and are not sent to the developer. The "
    "app connects to the internet to download model files only when you start a "
    "download; the download request shows your IP address and the model you chose "
    "to the service that hosts the file. If you turn on the LAN API in Settings, "
    "other devices on your network can send prompts to this console and read the "
    "replies. If you open \"Report inappropriate generated content\" in Settings, "
    "your browser opens a public GitHub page, and anything you submit there is "
    "visible on GitHub. Generated text and images can be inaccurate, biased, or "
    "inappropriate. Independent project, not affiliated with or endorsed by "
    "Microsoft."
)

LFM_PACKAGE_LICENSES = (
    ("LiquidAI-LFM2.5-230M-LICENSE", "lfm25-230m",
     "30adf9d6478191fb87f2424f63ba0728598335aaf99cd2848ef17e8e545fe94b"),
    ("LiquidAI-LFM2.5-350M-LICENSE", "lfm25-350m",
     "5188f2b355da20647257a3156db5834c794e5fb5e6d8dc4d4cdbb3180e75b85b"),
)


def _wide_concat(block: str) -> str:
    parts = re.findall(r'L"((?:\\.|[^"\\])*)"', block)
    return "".join(p.encode("utf-8").decode("unicode_escape") for p in parts)


_STORE_IFNDEF = "#ifndef XLLAMA_STORE_SKU"
_STORE_IFDEF = "#ifdef XLLAMA_STORE_SKU"


def _store_sku_hits(src: str, needle: str) -> tuple[int, int]:
    """Count needle occurrences compiled into the Store SKU vs excluded from it.

    Tracks `#ifdef` / `#ifndef XLLAMA_STORE_SKU`, `#else`, and `#endif`. Other
    `#if` groups inherit the parent Store inclusion so their `#endif` does not
    desynchronise the Store stack.
    """
    stack: list[tuple[bool, str]] = [(True, "root")]
    visible = 0
    hidden = 0
    nlen = len(needle)
    i = 0
    while i < len(src):
        if src.startswith(_STORE_IFNDEF, i):
            stack.append((False, "store_ifndef"))
            i += len(_STORE_IFNDEF)
            continue
        if src.startswith(_STORE_IFDEF, i):
            parent = stack[-1][0]
            stack.append((parent, "store_ifdef"))
            i += len(_STORE_IFDEF)
            continue
        if src.startswith("#if", i):
            stack.append((stack[-1][0], "other"))
            i += 3
            continue
        if src.startswith("#else", i):
            if len(stack) > 1:
                parent_store = stack[-2][0]
                _cur, kind = stack[-1]
                if kind == "store_ifndef":
                    stack[-1] = (parent_store, kind)
                elif kind == "store_ifdef":
                    stack[-1] = (False, kind)
            i += 5
            continue
        if src.startswith("#endif", i):
            if len(stack) > 1:
                stack.pop()
            i += 6
            continue
        if src.startswith(needle, i):
            if stack[-1][0]:
                visible += 1
            else:
                hidden += 1
            i += nlen
            continue
        i += 1
    return visible, hidden


def _disclaimer_blocks(src: str) -> tuple[str, str]:
    fn = src.split("MainPageController::ShowDisclaimerIfNeeded", 1)[1]
    match = re.search(
        r"#ifdef XLLAMA_STORE_SKU\s*(.*?)\s*#else\s*(.*?)\s*#endif",
        fn,
        re.DOTALL,
    )
    if not match:
        raise AssertionError("ShowDisclaimerIfNeeded is missing Store/Dev text")
    return _wide_concat(match.group(1)), _wide_concat(match.group(2))

SPEC = importlib.util.spec_from_file_location("gen_uwp_assets", GEN)
GEN_MOD = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(GEN_MOD)


def _png_ihdr(path: Path) -> tuple[int, int, int, int]:
    data = path.read_bytes()
    if data[:8] != PNG_SIG:
        raise AssertionError(f"{path.name} is not a PNG")
    pos = 8
    width = height = bit_depth = color_type = None
    idat: list[bytes] = []
    while pos + 8 <= len(data):
        length, chunk = struct.unpack(">I4s", data[pos : pos + 8])
        body = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if chunk == b"IHDR":
            if length < 10:
                raise AssertionError(f"{path.name} has no IHDR")
            width, height, bit_depth, color_type = struct.unpack(">IIBB", body[:10])
        elif chunk == b"IDAT":
            idat.append(body)
        elif chunk == b"IEND":
            break
    if width is None or height is None:
        raise AssertionError(f"{path.name} has no IHDR")
    if bit_depth != 8 or color_type != 6:
        raise AssertionError(f"{path.name} is not 8-bit RGBA")
    raw = zlib.decompress(b"".join(idat))
    bpp = 4
    stride = width * bpp
    prev = bytes(stride)
    unique: set[bytes] = set()

    def paeth(a: int, b: int, c: int) -> int:
        p = a + b - c
        pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
        if pa <= pb and pa <= pc:
            return a
        if pb <= pc:
            return b
        return c

    i = 0
    for _y in range(height):
        filter_type = raw[i]
        i += 1
        scan = bytearray(raw[i : i + stride])
        i += stride
        if filter_type == 1:
            for x in range(stride):
                scan[x] = (scan[x] + (scan[x - bpp] if x >= bpp else 0)) & 255
        elif filter_type == 2:
            for x in range(stride):
                scan[x] = (scan[x] + prev[x]) & 255
        elif filter_type == 3:
            for x in range(stride):
                left = scan[x - bpp] if x >= bpp else 0
                scan[x] = (scan[x] + ((left + prev[x]) // 2)) & 255
        elif filter_type == 4:
            for x in range(stride):
                a = scan[x - bpp] if x >= bpp else 0
                b = prev[x]
                c = prev[x - bpp] if x >= bpp else 0
                scan[x] = (scan[x] + paeth(a, b, c)) & 255
        elif filter_type != 0:
            raise AssertionError(f"{path.name} filter {filter_type}")
        for x in range(0, stride, 4):
            unique.add(bytes(scan[x : x + 4]))
        prev = bytes(scan)
    return width, height, len(data), unique


def _uap(tag: str) -> str:
    return f"{{{UAP_NS}}}{tag}"


class UwpAssetTests(unittest.TestCase):
    def test_social_svg_wordmark_is_lowercase(self) -> None:
        text = SVG.read_text(encoding="utf-8")
        self.assertIn(">xllama</text>", text)
        self.assertIn("<title>xllama</title>", text)
        self.assertIn('aria-label="xllama"', text)
        self.assertNotIn(">XLLAMA</text>", text)

    def test_committed_pngs_exist_valid_sized_and_not_blank(self) -> None:
        expected = GEN_MOD.expected_outputs()
        self.assertGreaterEqual(len(expected), 50)
        names = {name for name, _w, _h in expected}
        extras = [
            p.name
            for p in ASSETS.glob("*.png")
            if p.name not in names
        ]
        self.assertEqual(extras, [], f"unexpected PNGs in uwp/Assets: {extras}")
        for name, want_w, want_h in expected:
            with self.subTest(file=name):
                path = ASSETS / name
                self.assertTrue(path.is_file(), f"missing {path}")
                width, height, nbytes, unique = _png_ihdr(path)
                self.assertEqual((width, height), (want_w, want_h), name)
                self.assertGreater(nbytes, 0, name)
                # Pixel-snapped small tiles are background + gold only; larger
                # rasters keep antialiased SVG colour.
                min_colors = 2 if GEN_MOD.is_small(want_w, want_h) else MIN_UNIQUE_RGBA
                self.assertGreaterEqual(
                    len(unique),
                    min_colors,
                    f"{name} has {len(unique)} RGBA values (near-blank)",
                )

    def test_unqualified_matches_scale_100(self) -> None:
        # MakePRI on run 46720589874 did not warn about these pairs; keep both.
        for stem, _nw, _nh, _word in GEN_MOD.BASES:
            with self.subTest(stem=stem):
                raw = ASSETS / f"{stem}.png"
                scale100 = ASSETS / f"{stem}.scale-100.png"
                self.assertTrue(raw.is_file(), stem)
                self.assertTrue(scale100.is_file(), stem)
                self.assertEqual(raw.read_bytes(), scale100.read_bytes(), stem)

    def test_uwp_scale_sizes_round_half_up(self) -> None:
        self.assertEqual(GEN_MOD.scaled(71, 150), 107)
        self.assertEqual(GEN_MOD.scaled(50, 125), 63)
        self.assertEqual(GEN_MOD.scaled(44, 125), 55)
        self.assertEqual(GEN_MOD.scaled(150, 125), 188)

    def test_small_icons_drop_scatter_dots_and_keep_gold_panel(self) -> None:
        teal = (0x2F, 0x8F, 0x92)
        gold = (0xE0, 0xA1, 0x5A)
        for name, w, h in GEN_MOD.expected_outputs():
            if min(w, h) >= GEN_MOD.SMALL_PX:
                continue
            with self.subTest(file=name):
                _width, _height, _nbytes, unique = _png_ihdr(ASSETS / name)
                has_gold = any(
                    abs(px[0] - gold[0]) + abs(px[1] - gold[1]) + abs(px[2] - gold[2]) < 40
                    and px[3] > 128
                    for px in unique
                )
                has_teal = any(
                    abs(px[0] - teal[0]) + abs(px[1] - teal[1]) + abs(px[2] - teal[2]) < 40
                    and px[3] > 128
                    for px in unique
                )
                self.assertTrue(has_gold, name)
                self.assertFalse(has_teal, name)

    def test_store_settings_hide_lora_status(self) -> None:
        src = SETTINGS.read_text(encoding="utf-8")
        self.assertIn("loraStatus", src)
        visible, hidden = _store_sku_hits(src, "loraStatus")
        self.assertEqual(visible, 0, "loraStatus is visible in the Store SKU")
        self.assertGreater(hidden, 0)

    def test_store_hides_feedback_buttons_and_routing_box(self) -> None:
        history = HISTORY.read_text(encoding="utf-8")
        settings = SETTINGS.read_text(encoding="utf-8")
        for needle in (
            'add_button(L"Like"',
            'add_button(L"Dislike"',
            'correct.Content(winrt::box_value(L"Correct"))',
        ):
            with self.subTest(file="mainpage-history.cpp", needle=needle):
                self.assertIn(needle, history)
                visible, hidden = _store_sku_hits(history, needle)
                self.assertEqual(
                    visible,
                    0,
                    f"{needle} is visible in the Store SKU",
                )
                self.assertGreater(hidden, 0)
        self.assertIn("routingBox", settings)
        visible, hidden = _store_sku_hits(settings, "routingBox")
        self.assertEqual(visible, 0, "routingBox is visible in the Store SKU")
        self.assertGreater(hidden, 0)

    def test_generator_twice_is_byte_identical(self) -> None:
        try:
            import cairosvg  # noqa: F401
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("cairosvg and Pillow are only needed to regenerate assets")
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a"
            b = Path(tmp) / "b"
            for dest in (a, b):
                result = subprocess.run(
                    [sys.executable, str(GEN), "--svg", str(SVG), "--out-dir", str(dest)],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
            names_a = sorted(p.name for p in a.glob("*.png"))
            names_b = sorted(p.name for p in b.glob("*.png"))
            self.assertEqual(names_a, names_b)
            self.assertEqual(names_a, sorted(n for n, _w, _h in GEN_MOD.expected_outputs()))
            for name in names_a:
                self.assertEqual(
                    (a / name).read_bytes(),
                    (b / name).read_bytes(),
                    name,
                )

    def test_manifests_declare_small_and_large_tiles(self) -> None:
        for path in (DEV_MANIFEST, STORE_MANIFEST):
            with self.subTest(manifest=path.name):
                root = ET.parse(path).getroot()
                tile = root.find(f".//{_uap('DefaultTile')}")
                self.assertIsNotNone(tile, path)
                assert tile is not None
                self.assertEqual(
                    tile.get("Square71x71Logo"), r"Assets\Square71x71Logo.png"
                )
                self.assertEqual(
                    tile.get("Square310x310Logo"), r"Assets\Square310x310Logo.png"
                )
                self.assertEqual(
                    tile.get("Wide310x150Logo"), r"Assets\Wide310x150Logo.png"
                )

    def test_vcxproj_packages_asset_pngs(self) -> None:
        tree = ET.parse(VCXPROJ)
        ns = {"m": MSBUILD_NS}
        includes = [
            (el.get("Include") or "")
            for el in tree.getroot().findall(".//m:Image", ns)
        ]
        self.assertTrue(
            any(inc.replace("/", "\\") == r"Assets\*.png" for inc in includes),
            includes,
        )

    def test_manifests_are_well_formed(self) -> None:
        ET.parse(DEV_MANIFEST)
        ET.parse(STORE_MANIFEST)
        ET.parse(VCXPROJ)

    def test_disclaimer_texts_match_legal_copy(self) -> None:
        src = MAINPAGE.read_text(encoding="utf-8")
        self.assertNotIn("Nothing leaves the console", src)
        store, dev = _disclaimer_blocks(src)
        self.assertEqual(store, STORE_DISCLAIMER)
        self.assertEqual(dev, DEV_DISCLAIMER)
        docs = USING_THE_APP.read_text(encoding="utf-8")
        collapsed = re.sub(r"\s+", " ", docs)
        self.assertIn(STORE_DISCLAIMER, collapsed)
        self.assertIn(DEV_DISCLAIMER, collapsed)
        self.assertIn("sv.MaxHeight(400)", src)
        self.assertIn("sv.IsTabStop(true)", src)
        self.assertIn("sv.UseSystemFocusVisuals(true)", src)
        self.assertIn("ContentDialogButton::Primary", src)
        for path in (ROOT / "docs").rglob("*.md"):
            self.assertNotIn(
                "Nothing leaves the console",
                path.read_text(encoding="utf-8"),
                path,
            )

    def test_store_lfm_licenses_are_packaged(self) -> None:
        items = _packaged_none_items()
        cat = {e["name"]: e for e in json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))["models"]}
        for filename, model_id, sha in LFM_PACKAGE_LICENSES:
            with self.subTest(file=filename):
                path = LICENSES / filename
                self.assertTrue(path.is_file(), path)
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), sha)
                lic = next(
                    f for f in cat[model_id]["files"] if f.get("filename") == "LICENSE"
                )
                self.assertEqual(lic["sha256"], sha)
                self.assertEqual(_packaged_target(items, rf"..\LICENSES\{filename}"),
                                 rf"licenses\{filename}".lower())

    def test_every_store_model_licence_is_packaged(self) -> None:
        # Derived from the catalogue, so a new `store: true` entry cannot ship
        # without its licence text in the MSIX.
        models = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))["models"]
        self.assertEqual(_store_licence_gaps(models, _packaged_none_items(), LICENSES), [])

    def test_store_licence_check_catches_an_unpackaged_licence(self) -> None:
        models = [
            {
                "name": "seeded-store-model",
                "store": True,
                "files": [{"filename": "LICENSE", "role": "licence", "sha256": "0" * 64}],
            }
        ]
        gaps = _store_licence_gaps(models, _packaged_none_items(), LICENSES)
        self.assertEqual(len(gaps), 1, gaps)
        self.assertIn("seeded-store-model", gaps[0])

    def test_notice_and_xllama_licence_are_packaged(self) -> None:
        items = _packaged_none_items()
        self.assertEqual(_packaged_target(items, r"..\NOTICE"), r"licenses\notice")
        self.assertEqual(_packaged_target(items, r"..\LICENSE"), r"licenses\xllama-license")


def _packaged_none_items() -> list[dict[str, str]]:
    tree = ET.parse(VCXPROJ)
    ns = {"m": MSBUILD_NS}
    items = []
    for none in tree.getroot().findall(".//m:None", ns):
        dc = none.find("m:DeploymentContent", ns)
        tp = none.find("m:TargetPath", ns)
        items.append(
            {
                "include": (none.get("Include") or "").replace("/", "\\").lower(),
                "deployment": (dc.text or "").strip().lower() if dc is not None else "",
                "target": (tp.text or "").strip().replace("/", "\\").lower()
                if tp is not None
                else "",
            }
        )
    return items


def _packaged_target(items: list[dict[str, str]], include: str) -> str | None:
    """TargetPath of the one deployed None item for |include|, else None."""
    want = include.replace("/", "\\").lower()
    matches = [it for it in items if it["include"] == want and it["deployment"] == "true"]
    return matches[0]["target"] if len(matches) == 1 else None


def _store_licence_gaps(models, items, licenses_dir: Path) -> list[str]:
    """Each licence file of a `store: true` entry must be a LICENSES/ file with
    the same sha256, deployed under licenses\\ in the MSIX."""
    by_sha = {
        hashlib.sha256(p.read_bytes()).hexdigest(): p.name
        for p in licenses_dir.iterdir()
        if p.is_file()
    }
    gaps = []
    for e in models:
        if not e.get("store"):
            continue
        for f in e.get("files", []):
            if f.get("role") != "licence":
                continue
            name = by_sha.get(f.get("sha256", ""))
            if name is None:
                gaps.append(f"{e['name']}: {f.get('filename')} has no LICENSES/ copy")
                continue
            target = _packaged_target(items, rf"..\LICENSES\{name}")
            if target != rf"licenses\{name}".lower():
                gaps.append(f"{e['name']}: LICENSES/{name} is not packaged under licenses\\")
    return gaps


class StoreSkuExclusionHelperTests(unittest.TestCase):
    def test_unguarded_feedback_and_routing_are_store_visible(self) -> None:
        # Negative case: the guard must fail when creation is not excluded.
        src = (
            "auto add_button = [&](const wchar_t* text, const std::string& label) {};\n"
            'add_button(L"Like", "like");\n'
            'add_button(L"Dislike", "dislike");\n'
            "Button correct;\n"
            'correct.Content(winrt::box_value(L"Correct"));\n'
            "ComboBox routingBox;\n"
            "panel.Children().Append(routingBox);\n"
        )
        for needle in (
            'add_button(L"Like"',
            'add_button(L"Dislike"',
            'correct.Content(winrt::box_value(L"Correct"))',
            "routingBox",
        ):
            with self.subTest(needle=needle):
                visible, hidden = _store_sku_hits(src, needle)
                self.assertGreater(visible, 0, needle)
                self.assertEqual(hidden, 0, needle)

    def test_ifndef_excludes_feedback_and_routing(self) -> None:
        src = (
            "#ifndef XLLAMA_STORE_SKU\n"
            'add_button(L"Like", "like");\n'
            "ComboBox routingBox;\n"
            "#endif\n"
        )
        for needle in ('add_button(L"Like"', "routingBox"):
            with self.subTest(needle=needle):
                visible, hidden = _store_sku_hits(src, needle)
                self.assertEqual(visible, 0, needle)
                self.assertGreater(hidden, 0, needle)

    def test_else_of_ifndef_is_store_visible(self) -> None:
        src = (
            "#ifndef XLLAMA_STORE_SKU\n"
            "#else\n"
            "ComboBox routingBox;\n"
            'add_button(L"Like", "like");\n'
            "#endif\n"
        )
        self.assertGreater(_store_sku_hits(src, "routingBox")[0], 0)
        self.assertGreater(_store_sku_hits(src, 'add_button(L"Like"')[0], 0)


class PngIhdrHelperTests(unittest.TestCase):
    def test_rejects_non_png(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            handle.write(b"not a png")
            path = Path(handle.name)
        try:
            with self.assertRaises(AssertionError):
                _png_ihdr(path)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
