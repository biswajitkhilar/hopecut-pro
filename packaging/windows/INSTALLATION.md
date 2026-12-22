# Windows installation policy checks

New installations default to the current account under `Programs\WebYT\HopeCut Pro`.
The first setup page offers installation for everyone. Scope is selected before duplicate
checks and directory costing. An update uses the existing context's remembered exact folder;
`INSTALLFOLDER` supplied explicitly is never replaced. It is a secure MSI property so the
chosen folder reaches the elevated installer. Silent machine updates pass `ALLUSERS=1`.
A cross-context copy is refused; changing context means uninstalling the old copy first.

App registration follows the selected context. Existing optional shortcuts and file-handler
choices stay app-owned. Packaged resources remain package-owned; separately downloaded shared
models are not caches and are outside this installer's ownership.

## Repeatable metadata checks

On Windows with WiX 5.0.2 and its matching UI/Util extensions:

```powershell
./packaging/windows/test-install-policy.ps1 -OutputDirectory ./target/install-policy-tests
```

The script builds x64, x86 and arm64 packages with deliberately non-executable payloads. It
uses the actual package source and compiled database. A safe Windows Installer session checks
scope, registration, maintenance and remembered-folder cases. The release packaging script runs
the compiled checker before signing.

Never install or distribute the `NOT-INSTALLABLE.msi` fixtures as an app. Passing these checks
does not prove a real install, elevation, registry writes, cancellation, rollback or uninstall.
Those still require the real payload in a Windows environment. Cross-architecture metadata is
not execution evidence on those architectures.

## HopeCUT Pro Preview

The Preview is a ZIP rather than an MSI. It is isolated from stable HopeCUT Pro data and is not
used by the stable update channel. The stable installer and updater use the `hopecut-pro.exe`
application identity and the `biswajitkhilar/hopecut-pro` GitHub release feed.
