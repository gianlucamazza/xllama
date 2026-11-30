"""Verify the GenAI rebuild source and materialize the reviewed DML patches (#2280, #2300)."""

from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vendor_source import prepare  # noqa: E402

# Microsoft.ML.OnnxRuntimeGenAI.DirectML 0.14.1 has no <repository commit=...>
# element; its nuspec records the source in <releaseNotes> ("Release Def:
# Branch: refs/heads/rel-0.14.1 / Commit: <PIN>"). Checked 2026-11-27.
VERSION = "0.14.1"
BRANCH = "rel-0.14.1"
PIN = "a30f479af016cb098688726831a9acbb8d19f0b2"
_PATCH_DIR = Path(__file__).resolve().parents[1] / "patches"
# Applied in this order on the pin. Both are upstream fixes merged after
# 0.14.1 (in v0.15.0 and later):
#   #2280: DML device creation falls back to the system D3D12 runtime (XAML).
#   #2300: DML graph capture can be turned off per model with the provider
#          option "enable_graph_capture": "0"; DML decoders without
#          past_present_share_buffer get a non-empty KV placeholder (#855).
PATCHES = (
    _PATCH_DIR / "onnxruntime-genai-2280-dml-fallback.patch",
    _PATCH_DIR / "onnxruntime-genai-2300-dml-graph-capture-opt-out.patch",
)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--pin":
        print(PIN)
        sys.exit(0)
    if len(sys.argv) == 2 and sys.argv[1] == "--patches":
        print("\n".join(str(patch) for patch in PATCHES))
        sys.exit(0)
    source, version = sys.argv[1:]
    if version != VERSION:
        sys.exit(f"No reviewed GenAI overlay for version {version} (expected {VERSION})")
    try:
        print(f"GenAI base {PIN}, patched tree {prepare(Path(source), PIN, PATCHES, 'GenAI')}")
    except (ValueError, subprocess.CalledProcessError, OSError) as exc:
        sys.exit(str(exc))
