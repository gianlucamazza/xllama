"""Verify the GenAI rebuild source, materialize the reviewed DML patches
(#2280, #2300), and fetch the dependencies whose upstream repository is gone."""

from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vendor_source import prepare, verify_source  # noqa: E402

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

# GenAI's CMake fetches its git dependencies from the URLs in cmake/deps.txt.
# These upstream repositories return 404 (xllama #646); the build takes them
# from an owner-designated mirror instead. The commit is never taken from
# here: it is the SHA1 column of deps.txt in the verified GenAI tree, and the
# mirror checkout must be exactly that commit's tree.
DEP_MIRRORS = {
    "onnxruntime_extensions": "https://github.com/gianlucamazza/onnxruntime-extensions.git",
}


def dependency_pins(source):
    """{name: commit} for the mirrored dependencies, from cmake/deps.txt."""
    pins = {}
    deps = Path(source) / "cmake" / "deps.txt"
    for line in deps.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split(";")
        if len(fields) >= 3 and fields[0] in DEP_MIRRORS:
            pins[fields[0]] = fields[2].strip()
    for name in DEP_MIRRORS:
        pin = pins.get(name, "")
        if len(pin) != 40 or any(c not in "0123456789abcdef" for c in pin):
            raise ValueError(f"{deps}: no commit pin for {name}")
    return pins


def fetch_dependencies(source, deps_dir, mirrors=None):
    """Fetch each mirrored dependency at its pinned commit into deps_dir,
    verify it, and return the CMake arguments that make FetchContent use it."""
    mirrors = DEP_MIRRORS if mirrors is None else mirrors
    args = []
    for name, pin in dependency_pins(source).items():
        checkout = Path(deps_dir) / name

        def git(*command):
            subprocess.check_call(["git", *command], cwd=checkout)

        checkout.mkdir(parents=True, exist_ok=True)
        if not (checkout / ".git").exists():
            git("init", "--quiet")
        # Byte-exact, like the GenAI clone: no CRLF conversion on Windows.
        git("config", "core.autocrlf", "false")
        git("config", "core.eol", "lf")
        head = subprocess.run(["git", "rev-parse", "--verify", "--quiet", "HEAD"], cwd=checkout,
                              capture_output=True, text=True).stdout.strip()
        if head != pin:
            git("fetch", "--quiet", "--depth", "1", mirrors[name], pin)
            git("checkout", "--quiet", "--detach", "FETCH_HEAD")
        tree = verify_source(checkout, pin, name)
        print(f"{name} {pin} tree {tree} from {mirrors[name]}", file=sys.stderr)
        args.append(f"-DFETCHCONTENT_SOURCE_DIR_{name.upper()}={checkout.resolve().as_posix()}")
    return args


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--pin":
        print(PIN)
        sys.exit(0)
    if len(sys.argv) == 2 and sys.argv[1] == "--patches":
        print("\n".join(str(patch) for patch in PATCHES))
        sys.exit(0)
    if len(sys.argv) == 4 and sys.argv[1] == "--dependencies":
        # Run after the GenAI source is verified: the pins come from its tree.
        try:
            print("\n".join(fetch_dependencies(Path(sys.argv[2]), Path(sys.argv[3]))))
        except (ValueError, subprocess.CalledProcessError, OSError) as exc:
            sys.exit(str(exc))
        sys.exit(0)
    source, version = sys.argv[1:]
    if version != VERSION:
        sys.exit(f"No reviewed GenAI overlay for version {version} (expected {VERSION})")
    try:
        print(f"GenAI base {PIN}, patched tree {prepare(Path(source), PIN, PATCHES, 'GenAI')}")
    except (ValueError, subprocess.CalledProcessError, OSError) as exc:
        sys.exit(str(exc))
