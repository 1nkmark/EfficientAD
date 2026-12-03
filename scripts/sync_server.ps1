param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+$')][string]$Destination,
    [ValidateRange(1,65535)][int]$Port = 22
)
$ErrorActionPreference = 'Stop'
$sshCommand = Get-Command ssh -ErrorAction SilentlyContinue
$sshBinary = if ($sshCommand) { $sshCommand.Source } else { Join-Path $env:WINDIR 'System32/OpenSSH/ssh.exe' }
if (-not (Test-Path -LiteralPath $sshBinary)) { throw 'OpenSSH client not found' }
# No install, deletion, reset or overwrite of a dirty checkout.
$remote = @'
set -eu
repo=https://github.com/1nkmark/EfficientAD.git
target=/data/jch/projects/efficientad_braid
if [ -d "$target/.git" ]; then
  cd "$target"
  [ "$(git remote get-url origin)" = "$repo" ] || { echo 'Origin mismatch' >&2; exit 2; }
  [ "$(git branch --show-current)" = main ] || { echo 'Expected main branch' >&2; exit 2; }
  [ -z "$(git status --porcelain)" ] || { echo 'Dirty server checkout; refusing update' >&2; exit 2; }
  git pull --ff-only origin main
elif [ -e "$target" ]; then
  echo 'Target exists but is not the expected Git checkout' >&2
  exit 2
else
  mkdir -p /data/jch/projects
  git clone --branch main "$repo" "$target"
  cd "$target"
fi
git rev-parse HEAD
'@
& $sshBinary -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -p $Port $Destination $remote.Replace("`r", '')
if ($LASTEXITCODE -ne 0) { throw "Server code sync failed (exit $LASTEXITCODE). No environment configuration was attempted." }
