#!/usr/bin/env python3
"""Inject Store package identity at build time, or check the committed file.

The committed Store manifest uses placeholders. CI (and a local -StoreSku
build) writes an injected copy to --output; it never rewrites the committed
file in place. Values travel via the environment, never on argv of this
process's children, and this script does not print them.

Usage:
    python3 scripts/inject-store-identity.py --check [uwp/AppxManifest.store.xml]
      Fail if the committed Store manifest contains a real Identity Name,
      Publisher CN, or PublisherDisplayName (including the test identity).
    python3 scripts/inject-store-identity.py --output DEST [uwp/AppxManifest.store.xml]
      Write DEST with placeholders replaced from:
        XLLAMA_STORE_IDENTITY_NAME
        XLLAMA_STORE_PUBLISHER
        XLLAMA_STORE_PUBLISHER_DISPLAY_NAME
      Fail closed if any is missing, empty, the test identity, or a placeholder.
      Refuses to overwrite the committed Store manifest in place.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "uwp" / "AppxManifest.store.xml"

PLACEHOLDER_NAME = "__XLLAMA_STORE_IDENTITY_NAME__"
PLACEHOLDER_PUBLISHER = "__XLLAMA_STORE_PUBLISHER__"
PLACEHOLDER_DISPLAY = "__XLLAMA_STORE_PUBLISHER_DISPLAY_NAME__"

ENV_NAME = "XLLAMA_STORE_IDENTITY_NAME"
ENV_PUBLISHER = "XLLAMA_STORE_PUBLISHER"
ENV_DISPLAY = "XLLAMA_STORE_PUBLISHER_DISPLAY_NAME"

# Developer Mode test identity. Must never land in the Store manifest, and
# must never be accepted as a Store injection value.
TEST_IDENTITY_NAME = "GianlucaMazza.xllama"
TEST_PUBLISHER = "CN=xllama-dev"
TEST_DISPLAY = "Gianluca Mazza"

_IDENTITY_NAME = re.compile(r'(<Identity\b[^>]*\bName=")([^"]*)(")', re.DOTALL)
_IDENTITY_PUBLISHER = re.compile(r'(<Identity\b[^>]*\bPublisher=")([^"]*)(")', re.DOTALL)
_IDENTITY_VERSION = re.compile(r'(<Identity\b[^>]*\bVersion=")(\d+)\.(\d+)\.(\d+)\.(\d+)(")', re.DOTALL)
_DISPLAY_NAME = re.compile(r"(<PublisherDisplayName>)([^<]*)(</PublisherDisplayName>)")


class StoreIdentityError(Exception):
    pass


def _attr(text: str, pattern: re.Pattern[str], label: str) -> str:
    match = pattern.search(text)
    if not match:
        raise StoreIdentityError(f"Store manifest has no {label}")
    return match.group(2)


def xml_escape(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def check_committed_store_manifest(text: str) -> list[str]:
    """Errors if the committed Store manifest is not placeholder-only identity."""
    errors: list[str] = []
    try:
        name = _attr(text, _IDENTITY_NAME, "Identity Name")
        publisher = _attr(text, _IDENTITY_PUBLISHER, "Identity Publisher")
        version_m = _IDENTITY_VERSION.search(text)
        display = _attr(text, _DISPLAY_NAME, "PublisherDisplayName")
    except StoreIdentityError as err:
        return [str(err)]

    if name != PLACEHOLDER_NAME:
        errors.append("Store Identity Name must be the placeholder, not a real package name")
    if publisher != PLACEHOLDER_PUBLISHER:
        errors.append("Store Identity Publisher must be the placeholder, not a real Publisher CN")
    if display != PLACEHOLDER_DISPLAY:
        errors.append(
            "Store PublisherDisplayName must be the placeholder, not a real display name"
        )
    if version_m is None:
        errors.append("Store Identity Version is missing")
    elif version_m.group(5) != "0":
        errors.append("Store Identity Version revision (fourth part) must be 0")

    # Belt: the test identity must not appear as a value even in comments that
    # copy the attributes, and a real CN= must not sit in Identity Publisher.
    if TEST_IDENTITY_NAME in text:
        errors.append("Store manifest contains the test Identity Name")
    if TEST_PUBLISHER in text:
        errors.append("Store manifest contains the test Publisher CN")
    if re.search(r'<Identity\b[^>]*\bPublisher="CN=', text, re.DOTALL):
        errors.append("Store manifest contains a real Publisher CN")
    return errors


def _require_value(name: str) -> str:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        raise StoreIdentityError(
            f"{name} is missing. Set the GitHub Actions secret on the store "
            "environment (Partner Center → Product identity). Refusing to "
            "package with the test identity."
        )
    value = raw.strip()
    if "\n" in value or "\r" in value:
        raise StoreIdentityError(f"{name} must not contain a newline")
    if value in {PLACEHOLDER_NAME, PLACEHOLDER_PUBLISHER, PLACEHOLDER_DISPLAY}:
        raise StoreIdentityError(f"{name} is still a placeholder")
    # PublisherDisplayName may match the Developer Mode display string; the
    # fail-closed rule is the test Identity Name and Publisher CN.
    if value in {TEST_IDENTITY_NAME, TEST_PUBLISHER}:
        raise StoreIdentityError(
            f"{name} is the Developer Mode test identity. Refusing to package "
            "with the test identity."
        )
    return value


def inject_store_identity(text: str, name: str, publisher: str, display: str) -> str:
    if not _IDENTITY_NAME.search(text) or not _IDENTITY_PUBLISHER.search(text):
        raise StoreIdentityError("Store manifest has no Identity Name/Publisher to replace")
    if not _DISPLAY_NAME.search(text):
        raise StoreIdentityError("Store manifest has no PublisherDisplayName to replace")

    current_name = _attr(text, _IDENTITY_NAME, "Identity Name")
    current_publisher = _attr(text, _IDENTITY_PUBLISHER, "Identity Publisher")
    current_display = _attr(text, _DISPLAY_NAME, "PublisherDisplayName")

    def replace_if_needed(current: str, wanted: str, label: str) -> None:
        if current in {PLACEHOLDER_NAME, PLACEHOLDER_PUBLISHER, PLACEHOLDER_DISPLAY}:
            return
        if current != wanted:
            raise StoreIdentityError(
                f"Store {label} is already set to a different value; refusing to overwrite"
            )

    replace_if_needed(current_name, name, "Identity Name")
    replace_if_needed(current_publisher, publisher, "Identity Publisher")
    replace_if_needed(current_display, display, "PublisherDisplayName")

    escaped_name = xml_escape(name)
    escaped_publisher = xml_escape(publisher)
    escaped_display = xml_escape(display)
    out = _IDENTITY_NAME.sub(lambda m: m.group(1) + escaped_name + m.group(3), text, count=1)
    out = _IDENTITY_PUBLISHER.sub(
        lambda m: m.group(1) + escaped_publisher + m.group(3), out, count=1
    )
    out = _DISPLAY_NAME.sub(lambda m: m.group(1) + escaped_display + m.group(3), out, count=1)

    if TEST_IDENTITY_NAME in out or TEST_PUBLISHER in out:
        raise StoreIdentityError("injection left the test identity in the Store manifest")
    if PLACEHOLDER_NAME in out or PLACEHOLDER_PUBLISHER in out or PLACEHOLDER_DISPLAY in out:
        raise StoreIdentityError("injection left a placeholder in the Store manifest")
    return out


def inject_file(src: Path, dest: Path | None = None) -> None:
    name = _require_value(ENV_NAME)
    publisher = _require_value(ENV_PUBLISHER)
    display = _require_value(ENV_DISPLAY)
    text = src.read_text(encoding="utf-8")
    new_text = inject_store_identity(text, name, publisher, display)
    out = dest if dest is not None else src
    committed = DEFAULT_MANIFEST.resolve()
    if out.resolve() == committed:
        raise StoreIdentityError(
            "refusing to rewrite the committed Store manifest in place; pass --output PATH"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(new_text, encoding="utf-8")
    tmp.replace(out)


def main(argv: list[str]) -> int:
    args = argv[1:]
    check = False
    output: Path | None = None
    rest: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "--check":
            check = True
            i += 1
            continue
        if args[i] == "--output":
            if i + 1 >= len(args):
                print("error: --output needs a path", file=sys.stderr)
                return 2
            output = Path(args[i + 1])
            i += 2
            continue
        rest.append(args[i])
        i += 1
    if len(rest) > 1:
        print("error: too many path arguments", file=sys.stderr)
        return 2
    path = Path(rest[0]) if rest else DEFAULT_MANIFEST
    if not path.is_file():
        print(f"error: Store manifest not found: {path}", file=sys.stderr)
        return 2
    try:
        text = path.read_text(encoding="utf-8")
        if check:
            errors = check_committed_store_manifest(text)
            if errors:
                for item in errors:
                    print(f"error: {item}", file=sys.stderr)
                return 1
            return 0
        inject_file(path, output)
        # Success: say that injection ran, never the values.
        print("Store identity injected from environment (values not logged)")
        return 0
    except StoreIdentityError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
