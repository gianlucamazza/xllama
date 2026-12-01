## What & why

<!-- What does this change and why. Link issues/ROADMAP items. -->

## How verified

<!-- Delete rows that don't apply. -->

- [ ] `ctest --test-dir build/linux-test` green
- [ ] `clang-format --dry-run --Werror` clean (CI gate)
- [ ] Linux CLI exercised (`xllama-cli …`)
- [ ] On-console (Xbox Series S) validated — build deployed, `scripts/validate-console.sh`
- [ ] Docs updated (README / ROADMAP / docs/), and a changelog fragment in `changelog.d/` for a change in behaviour

## Notes

<!-- Risks, follow-ups, or anything a reviewer should know. UWP code compiles
     only on the Windows CI (build-uwp) — say if you couldn't build it locally. -->
