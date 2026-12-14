#!/usr/bin/env python3
"""Check that CMake and the UWP project compile the same src/bridge sources.

The xllama library has two build descriptions: CMakeLists.txt (Linux) and
uwp/xllama.vcxproj (MSVC). A bridge source added to one and forgotten in the
other only fails on the platform that misses it. Every src/bridge/*.cpp must
be in CMakeLists.txt and in the vcxproj, except the documented exclusions.

--not-in-uwp prints the names of NOT_IN_UWP, one per line, so that
check-win-syntax.sh leaves out the sources no Windows build compiles.
"""
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
MSBUILD = "{http://schemas.microsoft.com/developer/msbuild/2003}"

# Sources that one build deliberately omits, with the reason.
NOT_IN_UWP = {
    "cli.cpp": "Linux CLI argument parsing; the UWP app has no command line",
    "moe_expert_stream.cpp": "optional host CPU expert streaming (#480); needs patches/moe/, "
    "which no UWP variant applies; the console stage is #481",
}
NOT_IN_CMAKE = {}


def cmake_sources(text):
    return set(re.findall(r"src/bridge/([A-Za-z0-9_]+\.cpp)", text))


def vcxproj_sources(path):
    found = set()
    for entry in ET.parse(path).iter(MSBUILD + "ClCompile"):
        include = entry.get("Include", "").replace("\\", "/")
        if include.startswith("../src/bridge/"):
            found.add(include.rsplit("/", 1)[1])
    return found


def main():
    if sys.argv[1:] == ["--not-in-uwp"]:
        print("\n".join(sorted(NOT_IN_UWP)))
        return 0
    on_disk = {p.name for p in (ROOT / "src" / "bridge").glob("*.cpp")}
    cmake = cmake_sources((ROOT / "CMakeLists.txt").read_text(encoding="utf-8"))
    uwp = vcxproj_sources(ROOT / "uwp" / "xllama.vcxproj")
    errors = []
    for name in sorted(on_disk - cmake - set(NOT_IN_CMAKE)):
        errors.append(f"src/bridge/{name} is not in CMakeLists.txt")
    for name in sorted(on_disk - uwp - set(NOT_IN_UWP)):
        errors.append(f"src/bridge/{name} is not in uwp/xllama.vcxproj")
    for name in sorted((cmake | uwp) - on_disk):
        errors.append(f"src/bridge/{name} is listed in a build file but does not exist")
    for name in sorted(set(NOT_IN_UWP) & uwp):
        errors.append(f"src/bridge/{name} is excluded from UWP but uwp/xllama.vcxproj compiles it")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"bridge sources consistent: {len(on_disk)} files, {len(NOT_IN_UWP)} Linux-only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
