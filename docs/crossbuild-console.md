# Building and deploying xllama onto the console

Two source paths: a **Windows host** with the UWP workload (the usual shipping
and measurement path), and a **Linux crossbuild** using uwp-crossbuild + openappx (no
Windows VM). Companion notes: [uwp-constraints.md](uwp-constraints.md),
[windows-dev-vm.md](windows-dev-vm.md), campaign notes in
[phase15-re-opt.md](phase15-re-opt.md).

## Windows host (MSVC)

This is the usual shipping and measurement path. Needs a Windows host with the UWP
workload (SDK 22621). Setup: [windows-dev-vm.md](windows-dev-vm.md).

```powershell
git clone --recursive https://github.com/gianlucamazza/xllama.git
.\scripts\build-uwp.ps1 -Configuration Release -Platform x64
```

Sideload the resulting MSIX with `scripts/deploy.sh` (command-line path in
[install-release.md](install-release.md#install-from-the-command-line)).

## Cross-building from Linux

End-to-end path using **uwp-crossbuild** + **openappx** (no Windows VM).

**Currency:** last run on a Series S on 2026-12-22, as release [v1.16.0.0](https://github.com/gianlucamazza/xllama/releases/tag/v1.16.0.0).

### One-page launch decision

| Goal                               | Path                                                      | Status on Series S                                                                                                                                                                                                                                                           |
| ---------------------------------- | --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Ship / measure product tok/s       | CI MSVC `build-uwp` → `xllama-appx` → deploy              | **Launches.** See the latest app tag (`v*`) on the [releases page](https://github.com/gianlucamazza/xllama/releases) for package-bound validation.                                                                                                                           |
| Compile + package from Linux       | uwp-crossbuild > **0.5.4** + store `/MD` + dual-CRT stage | **Launches and passes the release gates** (2026-12-22, [v1.16.0.0](https://github.com/gianlucamazza/xllama/releases/tag/v1.16.0.0): GGUF, ORT CPU and DirectML, d3d12, LAN API). Not covered: a fresh install (first boot), long uptime, the Store SKU. No build attestation |
| hello-uwp / non-filesystem samples | uwp-crossbuild `/MT` or store `/MD`                       | Launches                                                                                                                                                                                                                                                                     |

## Prerequisites

- `uwp-crossbuild` newer than **0.5.4**, installed or checkout with `scripts/` on
  `PATH`. Until the next release that is its `main`: 0.5.4 refuses the
  per-source `WarningLevel` of two vendored C files
  ([uwp-crossbuild#16](https://github.com/gianlucamazza/uwp-crossbuild/pull/16)).
  0.5.4 compiles against one SDK version with that SDK's own UCRT, and honours
  per-source `ClCompile` metadata (the `ggml/src` include path of the d3d12
  backend's `ggml_d3d12_{init,buffers,graph,device,selftest}.cpp`); earlier
  versions stop in `llama.cpp/common/common.cpp` (`_putenv_s`) or in the first
  of those files. The 0.5.1 ntdll reroutes remain the launch condition
  (0.5.0 compiles a PE that fails activation as `0x80040904`).
- `openappx` ≥ 0.6.3 (`pipx install 'openappx>=0.6.3'`)
  Up to 0.7.0 it gives a file without an extension (`NOTICE`, `LICENSE`) no
  content type; the v1.16.0 package was packed with a local fix for that.
- xwin splat at the SDK the projects target, version in full, then
  `fetch-sdk.sh`, `fetch-vclibs.sh` and `gen-msvcprt-app-static.sh`: see the
  uwp-crossbuild README. `uwp-check-deps` reports a splat at another SDK
  version, and `build.sh` refuses it.

  ```bash
  xwin --accept-license --arch x86_64 --sdk-version 10.0.22621 \
    --cache-dir ~/.cache/uwp-crossbuild/xwin-download \
    splat --output ~/.cache/uwp-crossbuild/xwin
  ```

- Device: `~/.config/xllama/xbox-env` and/or `~/.config/uwp-crossbuild/device-env`
- Signing: PFX whose subject equals `Identity/@Publisher` in
  `uwp/AppxManifest.xml` (`CN=xllama-dev` for the dev identity)

## Launchable package today (shipping path)

**CI MSVC (`build-uwp` → artifact `xllama-appx`) is the proven product path on
Series S.** The latest app tag (`v*`) on the [releases page](https://github.com/gianlucamazza/xllama/releases)
identifies the exact MSIX and its validation gates.
Historical pre-release console and API checks for the 1.6.0 window used MSIX
`1.5.6.1037` and `1.5.6.1041`; see the source/package-bound
[validation record](../bench/results/2026-09-28-console-api-validation.json).
Historical **v1.5.4.0** evidence used `1.5.4.887` (10 gates including
`thinkdone`); **v1.5.3.0** used `1.5.3.873` (9 gates).
Earlier hybrid dual-CRT probes used `1.5.2.x` packages (see layer table below).

## Architecture: two integrated runtimes (SSOT)

Shipping CI and Linux crossbuild are **not** “same MSIX, different compiler”.
They are two assembly lines that must reproduce the **same dual-CRT product
shape** documented in `scripts/build-uwp.ps1` and `uwp/xllama.vcxproj`.

```
┌─────────────────────────────────────────────────────────────────┐
│  Package (AppContainer)                                         │
│                                                                 │
│  xllama.exe  ──/MD APP CRT──►  MSVCP140_APP / VCRUNTIME140_APP  │
│       │                        (Microsoft.VCLibs framework dep) │
│       │ hard-import                                             │
│       ▼                                                         │
│  onnxruntime.dll + onnxruntime-genai.dll                        │
│       │  built desktop /MD                                      │
│       └──import MSVCP140.dll / VCRUNTIME140.dll                 │
│              ▲                                                  │
│              └── must be APP-LOCAL in package root              │
│                  (System32 not searchable in AppContainer)      │
│                  build-uwp.ps1 copies from VS CRT redist;       │
│                  vcxproj ships them via DeploymentContent       │
└─────────────────────────────────────────────────────────────────┘
```

| Layer                   | CI MSVC (`build-uwp.ps1`)                                  | Linux crossbuild today                              |
| ----------------------- | ---------------------------------------------------------- | --------------------------------------------------- |
| EXE RuntimeLibrary      | `/MD` → **APP CRT** (UWP toolset)                          | `/MD` + `UWP_STORE_CRT=1` → **APP CRT** imports     |
| EXE family              | `WINAPI_FAMILY=APP` (VS)                                   | `--uwp` → `WINAPI_FAMILY=APP`                       |
| Static ggml             | same solution, APP family                                  | `--static-lib --uwp` when `AppContainerApplication` |
| Forbidden Win32         | not in PE                                                  | `pe-import-audit` + partition guards                |
| ORT/GenAI DLLs          | NuGet + **vendor patched** pins                            | The same vendor patched pins                        |
| **Desktop CRT for ORT** | **Copied into package** (MSVCP140*.dll, VCRUNTIME140*.dll) | Staged by `stage-ort-desktop-crt.sh`                |
| CppWinRT                | NuGet **2.0.240405.15**                                    | xwin projection **2.0.250303.1** (version skew)     |
| Measured launch         | **OK**                                                     | **OK** (2026-12-22, v1.16.0.0; GGUF, ORT and d3d12) |

### Hybrid experiments (evidence, pre-0.5.1)

All store-PE rows below predate uwp-crossbuild 0.5.1's ntdll reroutes and are
resolved by them; they stay as the record of how layer 2 was isolated.

| PE    | Package                                           | Result       | Interpretation                                       |
| ----- | ------------------------------------------------- | ------------ | ---------------------------------------------------- |
| CI    | CI (incl. desktop CRT + ORT)                      | **Launch**   | Full product shape                                   |
| CI    | store (no desktop CRT; different ORT/genai sizes) | `0x8027025b` | Loader cannot satisfy ORT’s desktop CRT / binary set |
| store | CI (desktop CRT present)                          | `0x80040904` | PE/activation path still wrong after ORT can load    |
| store | store                                             | `0x8027025b` | Layer-1 + layer-2 combined                           |

So the gap was **not** a single banlist symbol. It was **integration**:

1. **Package dual-CRT (layer 1)** — architectural requirement already in the
   vcxproj/build-uwp.ps1; crossbuild layout does not assemble it.
2. **Toolchain PE (layer 2)** — closed 2026-08-08: not CppWinRT skew or
   entry/CRT startup, but the unwinder's `RtlCaptureContext` /
   `RtlLookupFunctionEntry` / `RtlVirtualUnwind` routed through
   `api-ms-win-core-rtlsupport-l1-1-0`, an apiset this console does not have.
   uwp-crossbuild 0.5.1 reroutes them to `ntdll.dll`
   (`appcontainer-ntdll.def`, its gotcha n°23).

### What is architecture vs debt

| Practice                                                                  | Class                                         |
| ------------------------------------------------------------------------- | --------------------------------------------- |
| `WINAPI_FAMILY=APP`, static-lib family, partition guards, pe-import-audit | Architecture                                  |
| App-local desktop CRT next to desktop-built ORT                           | Architecture (CI SSOT)                        |
| Store `/MD` + `*_app` import libs for the **EXE**                         | Architecture                                  |
| Extracting **desktop** `msvcprt` MD objs for `__std_fs_*`                 | Incomplete: MD yes, UWP filesystem surface no |
| CreateFileW→CreateFile2 import shims                                      | **Debt — do not ship**                        |
| Dual `XLLAMA_UWP \|\| PARTITION` guards                                   | **Debt — removed** from patch                 |
| Packaging Wine desktop CRT as product                                     | **Forbidden**                                 |

### Crossbuild compile contract (still required)

1. **Compile family = APP** (`--uwp`); static libs with
   `AppContainerApplication=true` get `--static-lib --uwp`.
2. **Guards = partition only** (`patches/0001-…`).
3. **Gate = pe-import-audit** (registry/affinity/desktop CRT **on the EXE**).
4. **Subsystem 6.02**; MTA held through `Application::Start` (gotcha 17).
5. **Layout must still match CI dual-CRT + vendor DLL pins** before claiming
   launch parity.

```bash
# Prefer: push a PR / main and download the workflow artifact, or:
gh run download <run-id> -n xllama-appx -D /tmp/xllama-ci-art
# then openappx sign + deploy (or scripts/deploy.sh / install-latest-build.sh)
```

## Linux packaging: dual-CRT stage (required for ORT)

uwp-crossbuild (≥ 0.5.0) audits the **EXE** only. After `build-project`, always:

```bash
# First the desktop CRT, which the last step stages next to ORT and refuses to
# go without. Source: XLLAMA_DESKTOP_CRT_DIR, uwp/, or ~/.cache/xllama/desktop-crt/
# (VC143 redist or DLLs from a CI package — never Wine stubs). Skip this when
# one of them already holds the four DLLs. From a CI package, after checking it
# against the release SHA256SUMS:
mkdir -p ~/.cache/xllama/desktop-crt
7z e -o"$HOME/.cache/xllama/desktop-crt" xllama_<version>_x64.msix \
  MSVCP140.dll MSVCP140_1.dll VCRUNTIME140.dll VCRUNTIME140_1.dll

# crossbuild-uwp.sh sets UWP_STORE_CRT=1, builds, and runs
# stage-ort-desktop-crt.sh on the layout. It also puts the pinned patched ORT and
# GenAI DLLs in the layout (needs gh, for the vendor release).
./scripts/crossbuild-uwp.sh --out /tmp/xllama-layout
```

Fail closed if `onnxruntime.dll` is in the layout but any of
`MSVCP140.dll` / `MSVCP140_1.dll` / `VCRUNTIME140.dll` / `VCRUNTIME140_1.dll`
is missing.

**Layer 2 (closed 2026-08-08, uwp-crossbuild 0.5.1):** with dual-CRT + ORT
pins + C++/WinRT pin aligned to NuGet **2.0.240405.15**
(`ensure-cppwinrt-pin.sh` + `UWP_CPPWINRT_INCLUDE` / `UWP_CPPWINRT_EXE`), a
**crossbuild** PE built with 0.5.0 still failed as **`0x80040904`**. The cause
was not compiler/link: the PE imported the unwinder's `Rtl*` family through
`api-ms-win-core-rtlsupport-l1-1-0`, an apiset absent on this console.
uwp-crossbuild 0.5.1 (`appcontainer-ntdll.def`) reroutes it to `ntdll.dll`,
and the crossbuild PE **launches** — window activated, GGUF model loaded
(device log, 2026-08-08). The ORT and GenAI backends ran on this path on
2026-12-22 (v1.16.0.0); first boot and long uptime are still not covered.

```bash
# C++/WinRT pin (optional but recommended for CI parity of generated code)
source ./scripts/ensure-cppwinrt-pin.sh   # sets UWP_CPPWINRT_*
./scripts/crossbuild-uwp.sh --out /tmp/xllama-layout
```

## Build from Linux (uwp-crossbuild)

```bash
# From the xllama repo root, with uwp-crossbuild on PATH (or UWP_CROSSBUILD_ROOT
# pointing at its checkout):
scripts/crossbuild-uwp.sh --out /tmp/xllama-layout --backend unified

# Fail closed on AppContainer-forbidden imports before pack/deploy
# (installed as uwp-pe-import-audit; pe-import-audit.sh in a uwp-crossbuild checkout)
uwp-pe-import-audit /tmp/xllama-layout/xllama.exe
```

`scripts/crossbuild-uwp.sh` is the entry point; do not call `build-project`
directly. Before it, the script applies the llama.cpp patches, pins C++/WinRT
to `packages.config`, and writes `uwp/generated/ggml-version.h` and
`build-info.cpp`: the two actions `uwp/generated-sources.targets` runs under
MSBuild, which uwp-crossbuild lists and does not evaluate. After it, it replaces
the NuGet ORT and GenAI DLLs with the pinned patched ones, checked against
`vendor/*/SHA256SUMS`, and stages the desktop CRT for ORT. It fails if
`xllama.exe` contains a path of the build machine. (`build-project` and `uwp-pe-import-audit` come from the
**uwp-crossbuild** tooling tree, not from a script under this repository.)

For **product-shaped** packages (ORT linked), use store `/MD` for the EXE
(`UWP_STORE_CRT=1` + `fetch-vclibs` + `gen-msvcprt-app-static`) **and** still
ship app-local **desktop** CRT next to ORT (same files CI copies — not Wine
substitutes; not a replacement for VCLibs). Default `/MT` remains fine for
hello-uwp-class apps without desktop-`/MD` native deps.

### Store `/MD` for the EXE (not a substitute for ORT dual-CRT)

```bash
export UWP_STORE_CRT=1   # requires fetch-vclibs.sh + msvcprt_app_static
# Manifest PackageDependency Microsoft.VCLibs.140.00 (AppxManifest).
# Layout must still include MSVCP140*.dll / VCRUNTIME140*.dll for ORT
# (vcxproj DeploymentContent; on Linux provide those files like build-uwp.ps1).
```

Never mix MT `libcpmt` into `/MD` (gotcha 21). Never treat Wine desktop CRT as
a product path.

## Pack, sign, deploy

```bash
# Bump Version if an equal-or-higher package is already installed
# (edit layout AppxManifest Identity/@Version, e.g. 1.5.4.900)

openappx pack --root /tmp/xllama-layout --out /tmp/xllama.msix
openappx sign --package /tmp/xllama.msix --pfx ~/.config/uwp-crossbuild/dev.pfx
# or mint: openappx sign --make-test-cert 'CN=xllama-dev' --cert-out /tmp/xllama-dev-cert

source ~/.config/xllama/xbox-env
openappx deploy --device "https://${XBOX_IP}:${XBOX_PORT}" \
  --user "$XBOX_USER" --password "$XBOX_PASS" --insecure \
  --install-cert /tmp/xllama-dev-cert.cer   # once per cert
openappx deploy --device "https://${XBOX_IP}:${XBOX_PORT}" \
  --user "$XBOX_USER" --password "$XBOX_PASS" --insecure \
  --package /tmp/xllama.msix
```

## Compile / link / launch matrix (xllama-specific)

| Issue                                   | Symptom                                     | Fix / status                                                                                     |
| --------------------------------------- | ------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `CACHE_LINE_SIZE` under clang-cl        | compile fail in ggml                        | `llama.cpp/ggml/src/ggml-cpu/ops.h` skips feature-test when clang-cl                             |
| VCLibs not declared                     | install OK, launch `0x80070002`             | `PackageDependency` Microsoft.VCLibs.140.00 in AppxManifest                                      |
| Store `/MD` + desktop CRT               | launch fail (desktop `VCRUNTIME140`)        | `UWP_STORE_CRT=1` + `fetch-vclibs` `*_app` libs (gotcha 19)                                      |
| Store `/MD` + raw `libcpmt`             | LLD `FAILIFMISMATCH` RuntimeLibrary         | never mix MT archive into MD (gotcha 21)                                                         |
| Desktop family compile (old toolchain)  | PE imports registry/affinity → `0x8027025b` | uwp-crossbuild sets `WINAPI_FAMILY=APP`; apply AppContainer patch                                |
| Forbidden imports (registry / affinity) | `0x8027025b` after install                  | `./scripts/apply-llama-patches.sh` + uwp-crossbuild `pe-import-audit`                            |
| Product launch (proven)                 | —                                           | **CI MSVC** for shipping/measurement; crossbuild launch observed 2026-08-08 (≥ 0.5.1, GGUF path) |

### Pre-deploy import audit (uwp-crossbuild)

```bash
# After crossbuild-uwp.sh produces a layout (tool from uwp-crossbuild ≥ 0.5.0):
uwp-pe-import-audit /tmp/xllama-layout/xllama.exe
# Fail closed on RegOpenKey* / SetThreadAffinityMask / desktop CRT DLLs.
```

## W2 console A/B

Qwen2.5-Coder-3B figures here are benchmark receipts (model under a
non-commercial research licence; not in the catalogue).

```bash
source ~/.config/xllama/xbox-env
# Model must exist under LocalState\models\<id>\
# Package must be a CI MSVC build that includes W2 (see Launchable package).
./scripts/bench-spec-w2-console.sh qwen25-coder-1.5b --runs 3 --n-predict 96
# or the withdrawn 3B gate model if it is already on the console:
./scripts/bench-spec-w2-console.sh qwen25-coder-3b --runs 4 --n-predict 128
```

Gate (declared): ≥1.4× decode on **code** regime for `qwen25-coder-3b`;
chat ≥0.98×; peak &lt; 3.5 GB.

**Measured 2026-08-07 (M3):** code **1.04× FAIL**, chat 0.99× PASS, peak ~2.0 GB
(`bench/results/phase15-spec-w2-console.csv`). Product default stays off.
