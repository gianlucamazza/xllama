# ADR 0018: Stability tiers for the core headers

Status: Proposed for maintainer review, 2026-12-08. It changes no code, header or build file. Each step in [Sequence](#sequence) is its own pull request, and none starts before this ADR is accepted.

## Context

`include/xllama/` holds 117 headers. All of them are reachable from the `xllama` CMake target, and none says whether a caller outside this repository may rely on it. Three facts follow from that.

- **The reference is not a contract.** [docs/sdk/](../sdk/overview.md) restates the public structs and functions, and `check-coherence.py` keeps it equal to the headers. It promises nothing about the next release. A field can be renamed in one pull request as long as the page is edited with it.
- **Nothing is packaged.** `install()` copies the `xllama` archive and the CLI, and no header. The target is not exported, so a consumer needs this source tree as a subdirectory. There is no version macro: the version lives only in `uwp/AppxManifest.xml`. [reuse-in-a-game.md](../reuse-in-a-game.md#what-has-not-been-done) already says there is no packaged library.
- **Derived work forks instead of linking.** The derived apps and forks reviewed in [community-forks.md](../community-forks.md) carry their own copies of `src/bridge/` and port upstream changes by hand. One of them was 125 commits ahead and 108 behind on 2026-12-07. A fork has no way to tell which headers it can build on.

The stable headers would not be clean today. `session.h` includes `memory_admission.h` and `grammar_spec.h`. `session_hub.h` includes `session_preload.h`, `session_residency.h` and, through `session_spec.h`, `routing_policy.h`. `Session::resident_llama_model()` returns a type-erased `llama_model*`. The overview states that the target's usage requirements include llama and ggml headers.

[positioning.md](../positioning.md#direction) names the LAN endpoint as the next integration surface. This ADR does not change that. It covers the second kind of consumer, one that compiles the core into its own process.

## Decision

1. **Three tiers, one marker.** Every header under `include/xllama/` is in exactly one tier, written as a comment on the line after the SPDX header: `// xllama-api: stable`, `// xllama-api: reference` or no marker.
   - **Stable.** Covered by the compatibility rule in §3.
   - **Reference.** Documented under `docs/sdk/`, supported, and free to change in any Minor. This is where every header documented today starts.
   - **Internal.** No marker. It can change in any commit. This is the default for a new header.

   The marker in the header is the single home. `docs/sdk/overview.md` lists the stable set, and `check-coherence.py` fails when the list and the markers disagree.

2. **The first stable set is small.** Candidates: `session.h` (`Backend`, `SessionParams`, `GenerateParams`, `Session`), `session_hub.h` (`SessionHub`), `inference_params.h` (`InferenceResult`, `DecodeTermination`), `sampling.h` (`SamplingConfig`), `embedding.h`, `rerank.h` and `abort_reason.h`. A header becomes stable only when every header it includes is stable too, or when it stops exposing that header's types. The probes, the `api_*` headers, the d3d12 and MoE headers, the RAII wrappers and everything compiled only with `XLLAMA_UWP` stay internal.

3. **Stable means source compatibility within a Major.** A program that compiles against a stable header at `M.x` compiles at any later `M.y`. Inside that:
   - A struct gains fields only with a default that keeps the old behaviour. Callers set fields by name. Positional aggregate initialization is not supported.
   - A removal or a change of meaning waits for the next Major, after `[[deprecated]]` has shipped in at least one Minor.
   - A new pure virtual on `Session` is a break. A new virtual with a default body is not.
   - There is no binary compatibility. The library is a static archive and its types hold standard-library members, so a consumer builds it with its own toolchain.
   - Behaviour that is a default, a catalogue entry or a measured number is not part of the contract. Those keep their homes in [docs/README.md](../README.md).

4. **The version is readable from code.** A generated `xllama/version.h` carries `XLLAMA_VERSION_MAJOR`, `_MINOR` and `_PATCH`. `check-coherence.py` compares it with `Identity Version` in `uwp/AppxManifest.xml`, which stays the place a release is bumped.

5. **Packaging is CMake source consumption.** `install()` copies the stable and reference headers and exports `xllama::xllama`, usable through `find_package`, `add_subdirectory` or `FetchContent`. No binary SDK is released. llama.cpp and ggml stay private link dependencies. If the export cannot hide them, that is recorded as an open gate and not worked around with a vendored copy.

6. **CI enforces the contract.** Two checks on Linux:
   - A consumer project under `tests/sdk-consumer/` builds against the install tree and includes only stable headers. It is the program a reader would write, as the ` ```cpp example ` blocks already are.
   - A recorded listing of the stable declarations is compared on every pull request. A change to it needs the same pull request to say whether it is an addition or a break.

## Not decided here

- A C ABI, bindings for a game engine and a GDK build. They stay untested, as [reuse-in-a-game.md](../reuse-in-a-game.md#what-has-not-been-done) says.
- The LAN API. Its contract is [api-endpoint.md](../api-endpoint.md).
- Anything under `uwp/`.
- A date for a 2.0. The first stable set is declared at the Major current on acceptance.

## Sequence

1. Audit the include closure of the candidate headers and record what each exposes. No code change.
2. Add the markers and the coherence check, with every documented header as `reference`.
3. Add `version.h`, the header install and the exported target, with the consumer project in required Linux CI.
4. Promote the first headers to `stable`, one pull request per header, each with the recorded listing.

## Acceptance gates

| Gate                                                                      | State today |
| ------------------------------------------------------------------------- | ----------- |
| Maintainer accepts the tiers and the compatibility rule                   | Open        |
| Include-closure audit of the candidate set                                | N/D         |
| Consumer project builds against the install tree in CI                    | N/D         |
| An outside project builds on the stable set with no edit to `src/bridge/` | N/D         |

The last gate is the one that shows the tier is useful. Until it is met, the stable set stays at the size of §2.

## Alternatives

- **Leave it as it is.** No maintenance cost. Derived work keeps forking, and each upstream refactor is a manual port for every fork.
- **Declare all of `include/xllama/` stable.** It would freeze 117 headers, among them probes and wire formats that change every release.
- **A C API first.** It gives binary compatibility and engine bindings. It is a second surface to keep in step with `Session`, and no consumer has asked for it.
- **LAN API only.** It already works across languages. It does not serve a consumer that needs the model in its own process, which is what the forks do.

## Consequences

- A change to a stable header gets slower: it needs a default, a deprecation or a Major.
- `docs/sdk/overview.md` becomes the owner of the stable list, and `reuse-in-a-game.md` drops "no packaged library" when step 3 lands.
- Forks get a line to build behind. Code they keep in `src/bridge/` stays their own port.
