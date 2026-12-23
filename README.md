# HopeCUT Pro

HopeCUT Pro is WebYT's Windows video editor. It includes a multitrack timeline, media bins,
colour and audio tools, titles, captions, effects, project recovery, and video export.

## Windows

Run `hopecut-pro.exe` directly, or install `hopecut-pro-<version>-windows-x64.msi`.
The app's **Help → Check for Updates** command checks the public GitHub Releases feed for
`biswajitkhilar/hopecut-pro`. After you confirm, a newer MSI is installed through Windows Installer and
HopeCUT Pro restarts. Every release must be Authenticode-signed with the same WebYT certificate;
Windows updates intentionally refuse a release signed by a different publisher.

To publish a future version, update the workspace version, push a matching `v<version>` tag, and
let `.github/workflows/hopecut-release.yml` build the MSI and portable archive. GitHub Actions
needs repository secrets `WINDOWS_CERTIFICATE` (base64 PFX) and `WINDOWS_CERTIFICATE_PASSWORD`
for signed releases. An unsigned build can still be installed manually, but the in-app updater
will show the download route instead of replacing it.

The separate nightly workflows require a WebYT nightly signing policy, repository IDs and signing infrastructure. They are inactive by default. The stable Windows release uses the tag workflow above.

## Building on Windows

Run `cargo build --locked -p hopecut-pro -p hopecut-pro-cli --features hopecut-pro/neural-voices,hopecut-pro/roto`.
The desktop, CLI and browser projects are in `apps/hopecut-pro`, `apps/hopecut-pro-cli` and
`apps/hopecut-pro-web`. The shared libraries build from [vendor/webyt](vendor/webyt/README.md).

## Licences

The source and notices for bundled components are in `LICENSE-MIT`, `LICENSE-APACHE`,
`NOTICE`, and `ATTRIBUTION.md`.
