# Changelog fragments

Entries for the next release live here, one file per change. `CHANGELOG.md`
holds the released versions.

Every pull request used to add its line at the same place under
`## [Unreleased]`, so two open pull requests conflicted there, and a
conflicting pull request gets no CI. A fragment is its own file, so two
changes never touch the same lines.

## Add an entry

Create `changelog.d/<name>.md`. Any name that will not collide works: the
issue or pull request number and a few words, for example
`941-queue-probe.md`. The file holds one or more list entries in the style of
`CHANGELOG.md`:

```markdown
- **What changed, as a sentence.** Why it matters to a user or an operator,
  with the issue or pull request it belongs to.
```

No heading, and no prose outside an entry. Do not add a line under
`## [Unreleased]` in `CHANGELOG.md`: `scripts/check-coherence.py` fails on it.

## Read what is unreleased

```bash
python3 scripts/changelog.py --unreleased
```

## At a release

```bash
python3 scripts/changelog.py --release 1.13.0 --notes docs/releases/v1.13.0.md
npx prettier@3.9.6 --write CHANGELOG.md
```

That moves every fragment, in file-name order, into a new version section of
`CHANGELOG.md` and deletes the files. It is part of the release-prep pull
request.
