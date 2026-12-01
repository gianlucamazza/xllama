# ADR 0002: Enforce CI gates on main with a repository ruleset

Status: Accepted (2026-09-29)

Accepted by the owner ("sei autorizzato, completa tu"; sole maintainer).
Applied as ruleset `24213666` (#264).

## Context

Read-only inspection on 2026-09-29, before the change:

- Rulesets: none (`gh api repos/gianlucamazza/xllama/rulesets` returns `[]`).
- Legacy branch protection on `main`: 1 approving review, `enforce_admins`
  false, force pushes and deletions blocked, required status checks **not
  enabled**. The owner therefore merges through the admin exemption, and a red
  or missing check does not block a merge.
- The repository now takes external contributions (#261), so the manual merge
  gate carries real risk.

Checks that run on every PR and on pushes to `main`:

| Workflow      | Check context                                   |
| ------------- | ----------------------------------------------- |
| `build-linux` | `build (linux)` (named explicitly since #278)   |
| `build-uwp`   | `build (unified, true, xllama-appx)`            |
| `build-uwp`   | `build (llamacpp, false, xllama-appx-llamacpp)` |
| `codeql`      | `analyze (c-cpp)`                               |

`asan` (manual) and `store` (Store SKU dispatch) are skipped on normal runs
and must not be required.

## Decision

Add one active ruleset on the default branch:

```json
{
  "name": "main",
  "target": "branch",
  "enforcement": "active",
  "conditions": {
    "ref_name": { "include": ["~DEFAULT_BRANCH"], "exclude": [] }
  },
  "bypass_actors": [
    {
      "actor_id": 5,
      "actor_type": "RepositoryRole",
      "bypass_mode": "pull_request"
    }
  ],
  "rules": [
    { "type": "deletion" },
    { "type": "non_fast_forward" },
    {
      "type": "pull_request",
      "parameters": {
        "required_approving_review_count": 0,
        "dismiss_stale_reviews_on_push": false,
        "require_code_owner_review": false,
        "require_last_push_approval": false,
        "required_review_thread_resolution": false
      }
    },
    {
      "type": "required_status_checks",
      "parameters": {
        "strict_required_status_checks_policy": true,
        "required_status_checks": [
          { "context": "build (linux)", "integration_id": 15368 },
          {
            "context": "build (unified, true, xllama-appx)",
            "integration_id": 15368
          },
          {
            "context": "build (llamacpp, false, xllama-appx-llamacpp)",
            "integration_id": 15368
          },
          { "context": "analyze (c-cpp)", "integration_id": 15368 }
        ]
      }
    }
  ]
}
```

- Every change to `main` goes through a PR with the four checks green on an
  up-to-date head. `integration_id` 15368 (GitHub Actions) pins each context to
  its producer.
- The approval count stays 0 for now: a sole maintainer cannot approve their
  own PR. External PRs still get an explicit owner review before merge.
- Admins may bypass only through a PR (`bypass_mode: pull_request`), which
  leaves an audit record. Direct pushes stay blocked.
- UWP/runtime PRs record the exact SHA, CI package identity and live Xbox
  evidence in the PR body. Hardware evidence stays a review gate. No synthetic
  always-green check stands in for it.
- The legacy protection stays in place until the ruleset has been validated,
  then its review requirement is removed so the two policies do not diverge.

## Rollout and rollback

Applied on 2026-09-29. `evaluate` mode is not available on this plan, so the
ruleset went straight to `active`:

1. Ruleset `24213666` created from the payload above.
2. Legacy `required_pull_request_reviews` removed. Force-push and deletion
   blocks stay on the legacy protection as a second layer.
3. Merge settings: squash only with the PR title and body, branches deleted
   on merge, auto-merge and update-branch enabled. Dependabot security update
   PRs enabled.
4. First gated PR: this ADR update. It reported `BLOCKED` while the required
   checks ran, and merged without `--admin` once they were green.

Emergency rollback: set `enforcement` to `disabled` via
`gh api -X PUT repos/gianlucamazza/xllama/rulesets/<id>`. The owner (repo
admin) is the only authority. Record the reason in the next PR.

## Consequences

A red, missing or stale check blocks the merge. Renaming a required job
requires updating the ruleset in the same PR. `strict` forces a rebase or
update before merge, which costs one extra CI cycle per stale PR.

## Alternatives

- Keep the manual gate: no enforcement, and it relies on memory.
- Require 1 approval: blocks the sole maintainer without an external reviewer.
- Legacy branch protection only: works, but rulesets are the supported
  surface, and bypass through a PR is auditable.

## Amendment, 2026-11-29: merge queue (not available)

**Context.** With `strict_required_status_checks_policy`, every PR must be brought up to date and
re-run the four checks before it can merge, one at a time: about 5–8 minutes of CI per PR, which
became the bottleneck with twenty or more PRs ready.

**Attempt.** The owner approved a merge queue. #801 added `merge_group` triggers to the three
workflows that produce the required checks, and the ruleset update added a `merge_queue` rule
(squash, `ALLGREEN`, groups of 1–5). GitHub rejected the rule for this repository:
`HTTP 422 Validation Failed — Invalid rule 'merge_queue'`. The repository is owned by a personal
account, not an organization, and the merge queue is not offered for it. The ruleset was verified
unchanged after the rejected update.

**Decision.** Keep the strict, serial policy: each PR is tested on the current `main` before it
merges, which is what makes `main` green by construction. The inert `merge_group` triggers were
removed again so the workflows describe what actually runs. Throughput comes from making each run
shorter instead: the Linux compiler cache (#774), the documentation fast path (#776), and an MSVC
object cache for the UWP jobs (#808: ccache behind `uwp/Directory.Build.props`, LTCG kept; a warm
cache took the unified job from about 8.5 min to 4 min, cold/warm table in the PR).

**Revisit** if the repository moves to an organization: the merge-queue parameters above can then
be applied as a new `merge_queue` rule plus `merge_group` triggers.

## Amendment, 2026-11-29: `build (linux-ort)` is an additional check

**Context.** #789 adds a second job to `build-linux.yml`, `build (linux-ort)`. It builds the
`linux-ort` preset (llama.cpp plus the upstream CPU ONNX Runtime GenAI that `uwp/packages.config`
pins, fetched and hash-checked by `scripts/fetch-ort-genai.py`) and runs the host suite, including
`test_session_ort.cpp` on the catalogue's `smollm2-360m-cpu-int4`. It skips documentation-only pull
requests with the `scripts/ci-change-scope.py` allow-list.

**Decision.** The job reports on every pull request but is **not** added to the ruleset; the
required checks stay the four above. Reasons, for now:

- It has no track record yet, and it depends on two external downloads (NuGet and the model host)
  on a cold cache. A flaky required check blocks every merge under the strict, serial policy.
- Under `strict`, every required check is part of each serial update-and-rerun cycle.
- Changing the ruleset is the owner's call, made separately from the PR that adds the job.

**Revisit** after a run of green `main` builds: making it required means adding
`{ "context": "build (linux-ort)", "integration_id": 15368 }` to the ruleset. Renaming the job
after that needs the same ruleset update in the same PR.

## Amendment, 2026-12-02: `readme charts` is a required check

**Context.** `readme charts` (#1013) verifies that the README charts and the model matrix in
`README.md` and `docs/benchmarks.md` are the output of `scripts/generate-readme-charts.py`. On
1 December #997 changed the catalogue while #1013 was open; both merged, and `main` failed the job
on every push for several hours. Nothing blocked the merges, because the check was not required,
and every pull request that merged `main` inherited a red check until #1041 regenerated the files.

**Decision.** Add `{ "context": "readme charts", "integration_id": 15368 }` to the ruleset's
required status checks. The required checks are then five. Unlike `build (linux-ort)` above, this
job can be required without the risks named there:

- It runs on every pull request: no `paths` filter and no job-level `if`, so it always reports and
  cannot leave a pull request waiting for a check that never starts.
- It is light: no submodule, no build, one Python environment with pinned packages
  (`.github/tool-versions.conf`), a ten-minute timeout and about a minute in practice.
- Its inputs are in the repository, apart from one shallow fetch of the release tag.

**What it asks of a pull request.**

- A change to the catalogue (`uwp/models/manifest.json`), to the benchmark rows or policy the
  charts read (`bench/results/`, `bench/benchmark-summary.json`), or to the generator regenerates
  the charts and the matrix in the same pull request: `python3 scripts/generate-readme-charts.py`,
  then prettier. The output is never edited by hand.
- The job reads `readme.release_ref` from `bench/benchmark-summary.json` and compares the catalogue
  with that release's manifest. A release pull request that moves the ref regenerates too.
- Two open pull requests that both change those inputs: the second one to merge regenerates after
  merging `main`. Under `strict` it has to merge `main` anyway.

**Rollout.** The ruleset is updated right after this amendment merges, with both merge sessions
told first so their queues wait for five checks from that moment. Renaming the job needs the
ruleset update in the same pull request, as for the other required jobs.

**Rollback.** Remove the context from the ruleset
(`gh api -X PUT repos/gianlucamazza/xllama/rulesets/24213666`); record the reason in the next
pull request.
