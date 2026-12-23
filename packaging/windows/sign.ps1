<#
.SYNOPSIS
  Authenticode-sign files with signtool, using whichever signing material is configured.

.DESCRIPTION
  Tries, in order:
    1. A code-signing certificate file:   WINDOWS_CERTIFICATE (base64 .pfx), WINDOWS_CERTIFICATE_PASSWORD
    2. Azure Trusted Signing:             AZURE_TENANT_ID, AZURE_CLIENT_ID, AZURE_CLIENT_SECRET,
                                          AZURE_SIGNING_ENDPOINT (e.g. https://eus.codesigning.azure.net),
                                          AZURE_SIGNING_ACCOUNT, AZURE_CERT_PROFILE
  With neither, it prints a warning and leaves the files unsigned (exit code 0), so test builds
  still produce installers. Nightly callers require signing with -Required and can
  check signing configuration with -Required -CheckOnly. Compilation uses the
  separate -CheckBuildEnvironment mode, without importing signing keys.

  This is the one place to adapt when the signing setup changes (an HSM/cloud key, a different
  timestamp server, ...). Optional overrides: WINDOWS_TIMESTAMP_URL, SIGNTOOL (path to signtool.exe).

.EXAMPLE
  pwsh packaging/windows/sign.ps1 dist/hopecut-pro.exe dist/HopeCutPro.msi
#>
param(
  [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
  [string[]] $Files,
  [switch] $Required,
  [switch] $CheckOnly,
  [switch] $CheckBuildEnvironment
)
$ErrorActionPreference = 'Stop'

function Assert-AuthenticodeSignature($Signature, [switch] $AllowUntrusted) {
  $status = if ($Signature) { [string]$Signature.Status } else { 'MissingSignature' }
  $statusMessage = if ($Signature) { [string]$Signature.StatusMessage } else { 'No Authenticode signature was returned' }
  $acceptableStatuses = @('Valid')
  if ($AllowUntrusted) { $acceptableStatuses += 'NotTrusted' }
  $untrustedRoot = $AllowUntrusted -and $status -eq 'UnknownError' -and $statusMessage -match '(?i)(root certificate.*not trusted|untrusted root|publisher.*not trusted)'
  if (-not $Signature -or ($status -notin $acceptableStatuses -and -not $untrustedRoot) -or -not $Signature.SignerCertificate) {
    throw "Required signing must produce an intact Authenticode signature; status=$status; message=$statusMessage"
  }
}

function Write-Warn([string] $Message) {
  if ($env:GITHUB_ACTIONS) { Write-Output "::warning::$Message" } else { Write-Warning $Message }
}

function Find-SignTool {
  if ($env:SIGNTOOL) { return $env:SIGNTOOL }
  $onPath = Get-Command signtool.exe -ErrorAction SilentlyContinue
  if ($onPath) { return $onPath.Source }
  $kits = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10\bin'
  $found = Get-ChildItem -Path $kits -Recurse -Filter signtool.exe -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -match '\\x64\\signtool\.exe$' } |
    Sort-Object FullName -Descending | Select-Object -First 1
  if (-not $found) { throw 'signtool.exe not found (install the Windows SDK)' }
  return $found.FullName
}

function Invoke-SignTool([string[]] $Arguments) {
  & $script:SignTool @Arguments
  if ($LASTEXITCODE -ne 0) { throw "signtool $($Arguments[0]) failed with exit code $LASTEXITCODE" }
}

$azureVars = 'AZURE_TENANT_ID', 'AZURE_CLIENT_ID', 'AZURE_CLIENT_SECRET', 'AZURE_SIGNING_ENDPOINT', 'AZURE_SIGNING_ACCOUNT', 'AZURE_CERT_PROFILE'
if ($CheckBuildEnvironment) {
  if ($Required -or $CheckOnly -or $Files) { throw '-CheckBuildEnvironment is separate from signing' }
  $names = @('WINDOWS_CERTIFICATE', 'WINDOWS_CERTIFICATE_PASSWORD') + $azureVars
  if ($names | Where-Object { [Environment]::GetEnvironmentVariable($_) }) {
    throw 'Compilation must not receive signing credentials; use a separate trusted signing step'
  }
  return
}
$haveCert = [bool]$env:WINDOWS_CERTIFICATE
$haveAzure = -not ($azureVars | Where-Object { -not [Environment]::GetEnvironmentVariable($_) })

if ($Required -and -not $haveCert -and -not $haveAzure) {
  throw 'Nightly signing is required: configure WINDOWS_CERTIFICATE or the complete existing Azure signing configuration'
}
if ($CheckOnly) {
  if ($Files) { throw '-CheckOnly does not sign files' }
  return
}
if (-not $Files) { throw 'At least one file is required for signing' }
$Files = $Files | ForEach-Object { (Resolve-Path $_).Path }

if (-not $haveCert -and -not $haveAzure) {
  Write-Warn "Windows signing secrets not set (WINDOWS_CERTIFICATE or AZURE_*): leaving unsigned: $($Files -join ', ')"
  exit 0
}

$script:SignTool = Find-SignTool
$common = @('sign', '/v', '/fd', 'SHA256', '/td', 'SHA256', '/d', 'HopeCUT Pro', '/du', 'https://github.com/biswajitkhilar/hopecut-pro')
$tmp = Join-Path ([IO.Path]::GetTempPath()) "hopecut-pro-sign-$([IO.Path]::GetRandomFileName())"
New-Item -ItemType Directory -Path $tmp | Out-Null
$expectedSignerThumbprint = $null

try {
  if ($haveCert) {
    Write-Output "Signing with WINDOWS_CERTIFICATE: $($Files -join ', ')"
    $pfx = Join-Path $tmp 'cert.pfx'
    [IO.File]::WriteAllBytes($pfx, [Convert]::FromBase64String($env:WINDOWS_CERTIFICATE))
    $releaseCertificates = [System.Security.Cryptography.X509Certificates.X509Certificate2Collection]::new()
    $releaseCertificates.Import(
      $pfx,
      $env:WINDOWS_CERTIFICATE_PASSWORD,
      [System.Security.Cryptography.X509Certificates.X509KeyStorageFlags]::EphemeralKeySet
    )
    $signingCertificates = @($releaseCertificates | Where-Object { $_.HasPrivateKey })
    if ($signingCertificates.Count -ne 1) {
      throw "WINDOWS_CERTIFICATE must contain exactly one certificate with a private key; found $($signingCertificates.Count)"
    }
    $releaseCertificate = $signingCertificates[0]
    $expectedSignerThumbprint = $releaseCertificate.Thumbprint
    $ts = if ($env:WINDOWS_TIMESTAMP_URL) { $env:WINDOWS_TIMESTAMP_URL } else { 'http://timestamp.digicert.com' }
    $signArgs = $common + @('/tr', $ts, '/f', $pfx)
    if ($env:WINDOWS_CERTIFICATE_PASSWORD) { $signArgs += @('/p', $env:WINDOWS_CERTIFICATE_PASSWORD) }
    $completeSignArgs = $signArgs + $Files
    $signOutput = & $script:SignTool @completeSignArgs 2>&1
    $signExitCode = $LASTEXITCODE
    foreach ($line in $signOutput) { Write-Output $line }
    if ($signExitCode -ne 0) { throw "signtool sign failed with exit code $signExitCode" }
    $selectedCertificate = [regex]::Match(($signOutput -join "`n"), '(?im)^\s*SHA1 hash:\s*([a-f0-9]{40})\s*$')
    if (-not $selectedCertificate.Success) { throw 'signtool did not report the selected signing certificate thumbprint' }
    if ($selectedCertificate.Groups[1].Value -cne $expectedSignerThumbprint) {
      throw "signtool selected certificate $($selectedCertificate.Groups[1].Value), but the PFX private-key certificate is $expectedSignerThumbprint"
    }
  }
  else {
    Write-Output "Signing with Azure Trusted Signing ($env:AZURE_SIGNING_ACCOUNT / $env:AZURE_CERT_PROFILE): $($Files -join ', ')"
    # The dlib authenticates with DefaultAzureCredential, which reads AZURE_TENANT_ID,
    # AZURE_CLIENT_ID and AZURE_CLIENT_SECRET from the environment.
    $trustedSigningVersion = '1.0.95'
    $trustedSigningSha256 = '3bfcf1e0a3cb42af1692f0a8ed45c15de070c2de86f28a59b2795d904d8a920f'
    $pkg = Join-Path $tmp 'trusted-signing.zip'
    $uri = "https://api.nuget.org/v3-flatcontainer/microsoft.trusted.signing.client/$trustedSigningVersion/microsoft.trusted.signing.client.$trustedSigningVersion.nupkg"
    Invoke-WebRequest -Uri $uri -OutFile $pkg
    $actualHash = (Get-FileHash -Path $pkg -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $trustedSigningSha256) {
      throw "Microsoft.Trusted.Signing.Client $trustedSigningVersion checksum mismatch"
    }
    Expand-Archive -Path $pkg -DestinationPath (Join-Path $tmp 'client') -Force
    $dlib = Get-ChildItem -Path (Join-Path $tmp 'client') -Recurse -Filter Azure.CodeSigning.Dlib.dll |
      Where-Object { $_.FullName -match '\\x64\\' } | Select-Object -First 1
    if (-not $dlib) { throw 'Azure.CodeSigning.Dlib.dll not found in Microsoft.Trusted.Signing.Client' }
    $metadata = Join-Path $tmp 'metadata.json'
    @{
      Endpoint               = $env:AZURE_SIGNING_ENDPOINT
      CodeSigningAccountName = $env:AZURE_SIGNING_ACCOUNT
      CertificateProfileName = $env:AZURE_CERT_PROFILE
    } | ConvertTo-Json | Set-Content -Path $metadata -Encoding utf8
    $ts = if ($env:WINDOWS_TIMESTAMP_URL) { $env:WINDOWS_TIMESTAMP_URL } else { 'http://timestamp.acs.microsoft.com' }
    Invoke-SignTool ($common + @('/tr', $ts, '/dlib', $dlib.FullName, '/dmdf', $metadata) + $Files)
  }
  if ($haveCert) {
    # A private-use self-signed publisher may not be trusted by the isolated CI runner.
    # PowerShell may report a catalog signer instead of the embedded signer. Pin the signer
    # from signtool's verbose signing output above, then use this check for signature integrity.
    foreach ($file in $Files) {
      Assert-AuthenticodeSignature (Get-AuthenticodeSignature -LiteralPath $file) -AllowUntrusted
    }
  } else {
    Invoke-SignTool (@('verify', '/pa', '/v') + $Files)
    if ($Required) {
      foreach ($file in $Files) { Assert-AuthenticodeSignature (Get-AuthenticodeSignature -LiteralPath $file) }
    }
  }
}
finally {
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
