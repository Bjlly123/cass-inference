# Runs the mock llama-server as a stand-alone process, so that tests can start it through cie.ps1 like the real one:
# it reads --port, --moe-cache-mib, --moe-cache-max-mib and -ub from its arguments and the token from LLAMA_MOE_CACHE_TOKEN.
# CIE_MOCK_OUT (a directory) receives args.txt, tok.txt and pid.txt for the test to inspect.
. (Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) 'mock-llama-server.ps1')
$a = @($args)
function Arg-Val($n, $d) { $i = [array]::IndexOf($a, $n); if ($i -ge 0 -and $i + 1 -lt $a.Count) { return $a[$i + 1] }; return $d }
if ($a -contains '--list-devices') {
  'Available devices:'
  '  ROCm0: Mock GPU A (16368 MiB, 15000 MiB free)'
  '  ROCm1: Mock GPU B (16368 MiB, 16000 MiB free)'
  exit 0
}
$port = [int](Arg-Val '--port' 8080)
$init = [int](Arg-Val '--moe-cache-mib' 1024)
$max = [int](Arg-Val '--moe-cache-max-mib' $init)
$ub = [int](Arg-Val '-ub' 512)
if ($env:CIE_MOCK_OUT) {
  Set-Content -LiteralPath (Join-Path $env:CIE_MOCK_OUT 'args.txt') -Value ($a -join ' ')
  Set-Content -LiteralPath (Join-Path $env:CIE_MOCK_OUT 'tok.txt') -Value ([string]$env:LLAMA_MOE_CACHE_TOKEN)
  Set-Content -LiteralPath (Join-Path $env:CIE_MOCK_OUT 'pid.txt') -Value $PID
}
$S = New-MockState -Port $port -Token ([string]$env:LLAMA_MOE_CACHE_TOKEN) -CeilingMib $max -InitialMib $init -Ubatch $ub
$null = Start-MockLlama $S
while ($true) { Start-Sleep -Seconds 1 }
