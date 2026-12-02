# Install a release build on Xbox Series S and Series X consoles

Install a tagged app release or a specific CI MSVC package on an Xbox in
Developer Mode. Supported on Series S and Series X. The project measures on Series S; Series X figures were measured by Joshua Henne (Eidon Labs Inc.), xllama contributor.
On the [releases page](https://github.com/gianlucamazza/xllama/releases),
look for the newest app tag (`v*`). Its notes identify the exact CI package
and validation results. Research tags (`research-v*`) do not contain an app MSIX.

Two install paths: Device Portal in a browser (no repo checkout, no
credentials file), or the command-line `deploy.sh` path below.

For building from source see
[crossbuild-console.md](./crossbuild-console.md); for Developer Mode
activation and Device Portal basics see
[device-portal.md](./device-portal.md).

## Install from a release in the browser

These Device Portal steps follow Microsoft's documentation and have not yet
been walked end to end on a console. If something does not match, please
[open an issue](https://github.com/gianlucamazza/xllama/issues).

This path uses the console's Device Portal in a browser and the assets on the
repo's latest **app** GitHub Release. It does not need a clone of this
repository or `~/.config/xllama/xbox-env`.

The latest app release attaches these files:

| Asset                             | What it is                                                                                                                                               |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `xllama_*_x64.msix`               | The app package (about 20 MB, no model inside). The last part of the version number is the CI run stamp and changes with each release.                   |
| `xllama-test.cer`                 | The test signing certificate. The command-line path installs it before the MSIX; whether the browser install needs it has not been checked on a console. |
| `Microsoft.VCLibs.x64.14.00.appx` | Visual C++ runtime. **Required** — the MSIX declares `PackageDependency` `Microsoft.VCLibs.140.00`.                                                      |
| `SHA256SUMS`                      | SHA-256 of the files above (and of `release-validation.json`).                                                                                           |
| `release-validation.json`         | Validation record for that tag. Not needed to install; download it so the `SHA256SUMS` check passes.                                                     |

Read the real MSIX name off the release you download. Later app tags may
attach different files; check the names on the release you open. Skip
`research-v*` tags: they have no app MSIX.

### 1. Enable Developer Mode

**Developer Mode** is a Microsoft program. You activate it with **your own**
Partner Center app developer account and Microsoft's **Xbox Dev Mode** app
from the Microsoft Store. xllama does not provide an account. **Xbox Dev
Mode** is the Store app; **Developer Mode** is the console mode; after you
switch, the console opens **Dev Home**.

Follow Microsoft's
[Xbox Developer Mode activation](https://learn.microsoft.com/en-us/windows/uwp/xbox-apps/devkit-activation):
install **Xbox Dev Mode** from the Microsoft Store, note the activation
code, enter it in Partner Center, then switch the console to Developer Mode.

### 2. Open Device Portal in a browser

In Developer Mode, open Dev Home → **Home** → **Remote Access Settings**,
check **Enable Xbox Device Portal**, and under **Authentication** choose
**Set username and password**. Steps: [device-portal.md](./device-portal.md)
and Microsoft's
[Device Portal for Xbox](https://learn.microsoft.com/en-us/windows/uwp/xbox-apps/device-portal-xbox).

Open the URL Dev Home lists under **Remote Access** (it has the form
`https://<console-ip>:11443`). Accept the console's self-signed TLS
certificate on first visit, then sign in with those Device Portal credentials.
The IP is on the Dev Home screen, or under **Settings → Network → Advanced
settings**.

### 3. Download the release assets

Open the newest app tag on the [releases page](https://github.com/gianlucamazza/xllama/releases)
and download:

- `xllama_*_x64.msix` (the exact name is on the release)
- `xllama-test.cer`
- `Microsoft.VCLibs.x64.14.00.appx`
- `SHA256SUMS`
- `release-validation.json` (listed in `SHA256SUMS`, so the check below needs it)
- `<package>.msix.spdx.json` when the release lists a package inventory in `SHA256SUMS`

Download `SHA256SUMS` and every file it names into the same folder before you
run the check in step 4.

### 4. Verify SHA-256

This is the one step that uses a terminal.

Each line of `SHA256SUMS` is `<hash>  <filename>`. Check every listed
file before installing. Each line must print `OK`.

```bash
sha256sum -c SHA256SUMS
```

On macOS use `shasum -a 256 -c SHA256SUMS`.

From v1.11.0.0 on (the attestation workflow landed in
[#637](https://github.com/gianlucamazza/xllama/pull/637)), also verify the downloaded MSIX with a GitHub CLI that supports
`gh attestation verify`. Read the full `source_sha` from the **package-bound
console receipt** for that release and select its exact MSIX. The app tag
can point to a later commit that adds the receipts.

```bash
gh attestation verify "$msix" --repo gianlucamazza/xllama \
  --signer-workflow gianlucamazza/xllama/.github/workflows/build-uwp.yml \
  --source-ref refs/heads/main --source-digest "$source_sha"
```

Set `msix` to the local package path and `source_sha` to that full commit
before running the command. This verifies the build identity and package
digest. A missing attestation leaves build provenance unverified. Existing
releases retain their checksums and hardware receipts. The attestation only
covers the unified MSIX, and only the exact bytes that main run uploaded: a
package rebuilt or re-signed elsewhere does not verify. Each push to
`main` has its own build and attestation run, so another push cannot
supersede it.

### Inspect the package inventory

Unified Developer Mode builds that generate a package inventory include a
`.msix.spdx.json` file beside the signed MSIX in the `xllama-appx` Actions
artifact. When preparing a release from such a run, copy that file alongside
the MSIX and include its SHA-256 in `SHA256SUMS`. The v1.11.0.0 release
predates these inventories.

For a build with an SPDX attestation, verify the downloaded MSIX with the
same source SHA to retrieve the signed inventory.

```bash
gh attestation verify "$msix" --repo gianlucamazza/xllama \
  --signer-workflow gianlucamazza/xllama/.github/workflows/build-uwp.yml \
  --source-ref refs/heads/main --source-digest "$source_sha" --deny-self-hosted-runners \
  --predicate-type https://spdx.dev/Document/v2.3 --format json \
  --jq '.[0].verificationResult.statement.predicate'
```

The archive digest covers the final signed MSIX. Each file has its complete
package-relative path and independent checksums. Versions and declared
licenses for the two patched ORT DLLs and DirectML come from matching build
inputs and packaged notices. Other DLLs and the executable are inventoried
by their bytes. Static transitive dependencies and external Windows framework
packages require separate evidence.

To regenerate the build inventory, set `SOURCE_DATE_EPOCH` to the source
commit's Unix timestamp and run `python scripts/msix_sbom.py "$msix"
--build-inputs .` from that checkout with its pinned DirectML NuGet restored.
Omit `--build-inputs` for a file inventory from the MSIX alone.

### 5. Install via Device Portal

Microsoft's
[Device Portal for Xbox](https://learn.microsoft.com/en-us/windows/uwp/xbox-apps/device-portal-xbox)
says only that **Home** lists installed packages under **My games & apps**;
it does not document the install dialog. The
[Windows Device Portal overview](https://learn.microsoft.com/en-us/windows/uwp/debug-test-perf/device-portal#install-sideload-an-app)
documents the desktop sideload dialog (app package, certificate file,
optional and framework packages). The Xbox dialog has not been checked
against it on a console.

On **Home**, use the control under **My games & apps** that adds a package,
then select:

1. **App**: the `xllama_*_x64.msix` you verified.
2. **Framework dependency**: `Microsoft.VCLibs.x64.14.00.appx`, when the
   dialog asks for dependency or framework packages.
3. **Certificate**: `xllama-test.cer`, if the dialog has a certificate
   field. The command-line path installs this certificate before the app
   (`./scripts/deploy.sh install-cert xllama-test.cer`). Whether the browser
   install needs it has not been checked; if the install is refused as
   untrusted, use [Install from the command line](#install-from-the-command-line).

Then start the install.

### 6. Launch

Launch xllama from Dev Home. What happens on first launch is in [First launch](#first-launch).

A higher version with the same identity (`GianlucaMazza.xllama`) installs over
the old one and **preserves** LocalState. Device Portal refuses a same-version
install with different contents. After install, check **App type** in Dev Home
(tile → View details): the measured figures assume the **Game** designation
(`uwp-constraints.md §5`).

## Install from the command line

### Prerequisites

- Xbox in **Developer Mode** with the Device Portal enabled (note IP + credentials).
- A credentials file, e.g. `~/.config/xllama/xbox-env`:

  ```bash
  export XBOX_IP=192.168.1.x
  export XBOX_USER=...
  export XBOX_PASS=...
  ```

- Internet access on the console (the first model you choose downloads from its source).

### 1. Download the release assets

From the GitHub Release page (or `gh release download vX.Y.Z`):

- `xllama_X.Y.Z.REV_x64.msix` — the app (about 20 MB, no model inside). The fourth
  component `REV` is the CI run stamp and differs per release; local builds keep
  `.0`. Read the real name off the release page, or let the shell below derive
  it from the file you downloaded.
- `xllama-test.cer` — the signing test certificate
- `Microsoft.VCLibs.x64.14.00.appx` — runtime dependency

#### Use a specific CI MSVC package

Main CI packages can include changes not yet attached to a release tag. Inspect
the selected run's exact `headSha` and successful status before downloading:

```bash
# Example: verified 2026-09-28 run; choose the run for your target commit.
XLLAMA_RUN_ID=36422945110
gh run view "$XLLAMA_RUN_ID" --repo gianlucamazza/xllama --json headSha,conclusion
gh run download "$XLLAMA_RUN_ID" --repo gianlucamazza/xllama \
  --name xllama-appx --dir "/tmp/xllama-ci-${XLLAMA_RUN_ID}"
# Locate the one MSIX under AppPackages, then use deploy.sh as in §2.
```

The unified `xllama-appx` artifact is the shipping/measurement path; see
[crossbuild-console.md](crossbuild-console.md). A higher revision with the same
identity updates in place and preserves LocalState. Verify `deploy.sh pfn` and
the running process package after install; WDP can briefly retain an older
registration alongside the updated package.

`install-latest-build.sh` performs a **fresh install**: it uninstalls registered
versions first and wipes their LocalState. Use it with backups/re-provisioning
when a fresh installation is intended. For profile-preserving updates, download
the chosen artifact and pass its MSIX directly to `deploy.sh`.

### 2. Install the certificate, dependency, and app

```bash
source ~/.config/xllama/xbox-env

# Trust cert (deploy.sh also auto-installs a .cer found next to the .msix)
./scripts/deploy.sh install-cert xllama-test.cer

# VCLibs dependency: install once via the Device Portal UI
#   https://<XBOX_IP>:11443 → My games & apps → Install → Microsoft.VCLibs.x64.14.00.appx
# (or add it as a dependency in the same WDP install dialog as the MSIX)

# App — derive the name from what you downloaded rather than typing a
# revision. The fourth component is a CI run stamp, so hard-coding one here
# would be wrong for every release but the one it was written for.
MSIX=$(ls -1 xllama_*_x64.msix | head -1)
./scripts/deploy.sh "$MSIX"
```

Notes:

- **Upgrades within the same identity**: a higher version installs over the
  old one and **preserves** LocalState (models, settings, history). WDP
  refuses a same-version install with different contents.
- **Any 1.5.x → 1.5.y is a normal in-place update**: same identity, LocalState
  (models, settings, history, KV snapshots) is preserved.
- ⚠️ **Upgrading from ≤1.4.x to 1.5.x is NOT an in-place update.** 1.5.0.0
  changed the package identity (`VenereLabs.xllama` → `GianlucaMazza.xllama`):
  it installs as a **new app**, and the old app's LocalState — downloaded
  models, chat history, settings, training output — does **not** carry over.
  Migration steps:
  1. Install 1.5.0.0 (this section) — the old app can stay during the switch.
  2. **Launch the new app once** (`./scripts/deploy.sh start-app`) — its
     LocalState does not exist until first launch, and model provisioning
     fails without it (`"File move failed"`).
  3. Re-provision models: in-app download, or
     `./scripts/provision-models.sh --all-test` from a host.
  4. When the new app works, uninstall the old `VenereLabs.xllama` package
     (Dev Home, or WDP `DELETE /api/app/packagemanager/package`).
- After (re)installs, check the **App type** in Dev Home (tile → View details):
  the measured performance figures assume the **Game** designation
  (`uwp-constraints.md §5`).

## First launch

Launch xllama from Dev Home (or `./scripts/deploy.sh start-app`). On a first
launch the app shows a **Before you start** dialog (generated-text limits and
"not affiliated with or endorsed by Microsoft"). After you accept it, the app opens
**Choose a model**: the catalogue's chat models with download size and measured
Series S speed, with **LFM2.5-350M** (~219 MB) preselected as recommended. No
model ships in the package and none downloads until you pick one; the download
then runs with a progress bar and opens the chat. See
[using-the-app.md](./using-the-app.md) from here.

For image generation, the SD-Turbo model (2.4 GB) is downloaded from the
catalogue on the first **Generate** — mind the Developer Mode disk budget (~2.2–2.5 GB
free by default, **expandable to 90 GB** via Dev Home → Manage Dev Storage; see
[uwp-constraints.md §9](uwp-constraints.md)). Device Portal provisioning remains available
([../diffusion/README.md](../diffusion/README.md), runbook §7).

## Troubleshooting

Known issues:

- **No MSIX on the release you opened.** `research-v*` tags are research
  packages. Select an app tag (`v*`) on the [releases page](https://github.com/gianlucamazza/xllama/releases).
- **Browser warns about the Device Portal certificate.** Expected. The
  console presents a self-signed TLS certificate; accept it on first visit
  ([device-portal.md](./device-portal.md)).
- **MSIX install is refused or the package is not trusted.** The console
  may need to trust `xllama-test.cer` first. The command-line path does
  this with `./scripts/deploy.sh install-cert xllama-test.cer`
  ([device-portal.md](./device-portal.md)).
- **Install or first-launch model download fails with `0x80070070` (disk
  full).** On Series S the Developer Mode partition had about 2.2–2.5 GB
  free after activation — remove unused models from LocalState, or raise
  the Developer Mode allocation (up to 90 GB, `uwp-constraints.md §9`).
- **Same-version install rejected.** Device Portal refuses a same-version
  package with different contents. Use a higher revision for an in-place
  update ([console-validation-runbook.md](./console-validation-runbook.md)).
- **Device Portal times out.** Device Portal can't reach a console while a
  game is running. Go back to Dev Home and try again
  ([device-portal.md](./device-portal.md), lifecycle gotchas).
- **Provisioning fails with `"File move failed"`.** LocalState does not
  exist until the app has launched once after a clean install
  ([device-portal.md](./device-portal.md)).
- **Coming from 1.4.x or earlier.** 1.5.0.0 changed the package identity
  (`VenereLabs.xllama` → `GianlucaMazza.xllama`). It installs as a new app;
  the old LocalState does not carry over. See the command-line notes above.
- **Measured tok/s look low.** Check **App type** in Dev Home (tile → View
  details). The published figures assume the **Game** designation
  (`uwp-constraints.md §5`).
  - With the **App** designation the speed is normal only for the first few
    seconds after launch. On a Series X the system then caps the app's CPU,
    and text generation drops to about 40 % of the Game speed, starting about
    ten seconds after launch (measurement:
    [uwp-constraints.md](uwp-constraints.md) §5, "App designation on a
    Series X"; [#457](https://github.com/gianlucamazza/xllama/issues/457)). A quick
    test right after launch therefore does not show the problem.
  - A lower thread count does not help in that state; it is slower at every
    step down from six (#457).
  - From package 1.7.0.1587, the `[resources]` line in `xllama.log` shows
    which allotment the app got: `app_memory_limit_mb=1024` is App, `5120`
    is Game. The v1.7.0.0 release (package 1.7.0.1495) does not log it.
  - The designation can reset to **App** after an install, so check
    **App type** again after each one:
    - An uninstall and reinstall can reset it. A build with a lower version
      cannot install over the current one and needs that uninstall. The
      uninstall deletes LocalState: downloaded models (`models\`),
      `settings.json` and saved conversations (`chats\`). Copy what you want
      to keep first (`./scripts/deploy.sh fetch-file`).
    - An in-place upgrade to a higher version signed with another test
      certificate (two CI packages, 1.7.0.1614 to 1.7.0.1626, on a Series X)
      kept LocalState but reset the designation to **App**.
- **Startup / logs (command-line host).** `./scripts/deploy.sh diagnose-startup`
  prints the process state, the app log, and any crash dumps.
  `./scripts/deploy.sh get-log` reads `xllama.log`; individual files:
  `./scripts/deploy.sh fetch-file "$(./scripts/deploy.sh pfn)" <name> <local-out>`.
