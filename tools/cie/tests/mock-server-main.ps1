# Runs the mock llama-server as a stand-alone process, so that tests can start it through cie.ps1 like the real one:
# it reads --port, --moe-cache-mib, --moe-cache-max-mib and -ub from its arguments and the token from LLAMA_MOE_CACHE_TOKEN.
# CIE_MOCK_OUT (a directory) receives args.txt, tok.txt and pid.txt for the test to inspect.
. (Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) 'mock-llama-server.ps1')
$a = @($args)
function Arg-Val($n, $d) { $i = [array]::IndexOf($a, $n); if ($i -ge 0 -and $i + 1 -lt $a.Count) { return $a[$i + 1] }; return $d }
if ($a -contains '--list-devices') {
  # test hooks: CIE_MOCK_LIST_HANG (write the pid to probe-pid.txt and never return), CIE_MOCK_LIST_DEVICES ("name:desc;name:desc"),
  # CIE_MOCK_LIST_GARBAGE (no device list), CIE_MOCK_LIST_EXIT (exit code)
  if ($env:CIE_MOCK_LIST_HANG -and $env:CIE_MOCK_OUT) { Set-Content -LiteralPath (Join-Path $env:CIE_MOCK_OUT 'probe-pid.txt') -Value $PID; while ($true) { Start-Sleep -Seconds 1 } }
  $code = 0; if ($env:CIE_MOCK_LIST_EXIT) { $code = [int]$env:CIE_MOCK_LIST_EXIT }
  if ($env:CIE_MOCK_LIST_GARBAGE) { 'something went wrong'; exit $code }
  'Available devices:'
  if ($env:CIE_MOCK_LIST_EMPTY) { exit $code }
  if ($env:CIE_MOCK_LIST_BADLINE) { '  ROCm0: Mock GPU A (16368 MiB, 15000 MiB free)'; 'unexpected extra line'; exit $code }
  # like the real server, --standalone adds the PCI identity (CIE_MOCK_LIST_NOID: without it)
  $sfx = { param($i) if (($a -contains '--standalone') -and -not $env:CIE_MOCK_LIST_NOID) { ' [pci 0000:{0:x2}:00.0]' -f (6 + 8 * $i) } else { '' } }
  if ($env:CIE_MOCK_LIST_DEVICES) { $i = 0; foreach ($x in ($env:CIE_MOCK_LIST_DEVICES -split ';' | Where-Object { $_ })) { $kv = $x -split ':', 2; ('  {0}: {1} (16368 MiB, 15000 MiB free){2}' -f $kv[0], $kv[1], (& $sfx $i)); $i++ } }
  else {
    '  ROCm0: Mock GPU A (16368 MiB, 15000 MiB free)' + (& $sfx 0)
    '  ROCm1: Mock GPU B (16368 MiB, 16000 MiB free)' + (& $sfx 1)
  }
  exit $code
}
$port = [int](Arg-Val '--port' 8080)
$init = [int](Arg-Val '--moe-cache-mib' 1024)
$max = [int](Arg-Val '--moe-cache-max-mib' $init)
$ub = [int](Arg-Val '-ub' 512)
if ($env:CIE_MOCK_OUT) {
  Set-Content -LiteralPath (Join-Path $env:CIE_MOCK_OUT 'args.txt') -Value ($a -join ' ')
  Set-Content -LiteralPath (Join-Path $env:CIE_MOCK_OUT 'tok.txt') -Value ([string]$env:LLAMA_MOE_CACHE_TOKEN)
  Set-Content -LiteralPath (Join-Path $env:CIE_MOCK_OUT 'pid.txt') -Value $PID
  Set-Content -LiteralPath (Join-Path $env:CIE_MOCK_OUT 'env.txt') -Value ('HIP_VISIBLE_DEVICES={0} CUDA_VISIBLE_DEVICES={1} GGML_VK_VISIBLE_DEVICES={2}' -f $env:HIP_VISIBLE_DEVICES, $env:CUDA_VISIBLE_DEVICES, $env:GGML_VK_VISIBLE_DEVICES)
}
$S = New-MockState -Port $port -Token ([string]$env:LLAMA_MOE_CACHE_TOKEN) -CeilingMib $max -InitialMib $init -Ubatch $ub
$null = Start-MockLlama $S
while ($true) { Start-Sleep -Seconds 1 }
