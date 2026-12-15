# Tests for tools/cie/cie.ps1 without a GPU: a mock llama-server (HttpListener on 127.0.0.1) plus an injected VRAM reader and clock.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\cie\tests\test-auto-config.ps1
# Exit code 0 = all passed.
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$cie = Join-Path (Split-Path -Parent $here) 'cie.ps1'
. $cie -NoMain -TestHooks
. (Join-Path $here 'mock-llama-server.ps1')

$script:fail = 0; $script:pass = 0
# the launcher refuses a device mask in its own environment, so the tests run without one (the child processes inherit this)
$script:testStart = Get-Date
foreach ($mv in 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES') { Remove-Item -Path ('Env:\' + $mv) -ErrorAction SilentlyContinue }
Get-ChildItem Env: | Where-Object { $_.Name -match '^LLAMA_ARG_' } | ForEach-Object { Remove-Item -Path ('Env:\' + $_.Name) -ErrorAction SilentlyContinue }
function Assert-That { param([bool]$Cond, [string]$Name) if ($Cond) { $script:pass++; Write-Host ('  ok   ' + $Name) } else { $script:fail++; Write-Host ('  FAIL ' + $Name) } }
function Assert-Eq { param($Got, $Want, [string]$Name) Assert-That ($Got -eq $Want) ('{0} (got {1}, want {2})' -f $Name, $Got, $Want) }

$script:nextPort = 18400 + (Get-Random -Minimum 0 -Maximum 400)
function New-TestRig {
  param([hashtable]$Mock, [string]$Luid = 'l1')
  $script:nextPort++
  $S = New-MockState -Port $script:nextPort @Mock
  $null = Start-MockLlama $S
  $said = New-Object System.Collections.ArrayList
  $ctx = New-CieContext ('http://127.0.0.1:{0}' -f $S.port) $S.token @(4242) $Luid { param($m) [void]$said.Add($m) }.GetNewClosure()
  $ctx.SampleMs = 30
  $ctx.ReadOwn = { $v = Get-MockOwnMib $S; @{ total = $v; byLuid = @{ 'l1' = $v; 'l0' = 150.0 } } }.GetNewClosure()
  $ctx.ReadAdapter = { param($l) @{ used_mib = (Get-MockOwnMib $S) + $S.other_mib; total_mib = [double]$S.total_mib; name = 'mock' } }.GetNewClosure()
  $clock = @{ t = 0.0; hook = $null }
  $ctx.Now = { $clock.t }.GetNewClosure()
  $ctx.Sleep = { param($s) $clock.t += $s; if ($clock.hook) { & $clock.hook $clock.t } }.GetNewClosure()
  $ctx.Alive = { $true }
  $stops = New-Object System.Collections.ArrayList
  $ctx.StopServer = { [void]$stops.Add(1) }.GetNewClosure()
  return @{ S = $S; Ctx = $ctx; Said = $said; Clock = $clock; Stops = $stops }
}
function Remove-TestRig { param($Rig) Stop-MockLlama $Rig.S }
function New-AutoCfg { param([int]$Budget, [int]$Margin = 768, [int]$Ubatch = 2048) @{ Budget = $Budget; Margin = $Margin; Ceiling = ($Budget - $Margin); MinGrow = 128; MaxIter = 6; Ubatch = $Ubatch; NPredict = 8; Parallel = 1; SlotContext = 8192 } }

Write-Host '[1] pure auto decision'
$d = Get-CieAutoDecision @{ budget = 10000; margin = 800; peak = 6000; cache_req = 1000; ceiling = 9000; min_grow = 128; k = 1.0; gain = 0.9 }
Assert-Eq $d.action 'grow' 'headroom 3200 -> grow'
Assert-Eq $d.target 3880 'grow by 0.9 * 3200 = 2880'
$d = Get-CieAutoDecision @{ budget = 10000; margin = 800; peak = 6000; cache_req = 1000; ceiling = 9000; min_grow = 128; k = 1.5; gain = 0.9 }
Assert-Eq $d.target 2920 'k = 1.5 divides the growth'
$d = Get-CieAutoDecision @{ budget = 10000; margin = 800; peak = 9500; cache_req = 3000; ceiling = 9000; min_grow = 128; k = 1.0; gain = 0.9 }
Assert-Eq $d.action 'shrink' 'over budget -> shrink'
Assert-That ($d.target -le 3000 - 300) 'shrinks by at least the overshoot (300)'
$d = Get-CieAutoDecision @{ budget = 10000; margin = 800; peak = 9500; cache_req = 100; ceiling = 9000; min_grow = 128; k = 1.0; gain = 0.9 }
Assert-Eq $d.target 0 'shrink never goes below 0'
$d = Get-CieAutoDecision @{ budget = 10000; margin = 800; peak = 9500; cache_req = 0; ceiling = 9000; min_grow = 128; k = 1.0; gain = 0.9 }
Assert-Eq $d.action 'infeasible' 'over budget with the cache at 0 -> infeasible'
$d = Get-CieAutoDecision @{ budget = 10000; margin = 800; peak = 9100; cache_req = 500; ceiling = 9000; min_grow = 128; k = 1.0; gain = 0.9 }
Assert-Eq $d.action 'done' 'headroom 100 < min grow -> done'
$d = Get-CieAutoDecision @{ budget = 20000; margin = 800; peak = 6000; cache_req = 4000; ceiling = 4000; min_grow = 128; k = 1.0; gain = 0.9 }
Assert-Eq $d.action 'done' 'at the ceiling -> done'

Write-Host '[2] auto growth to the budget (fixed 5000, transient 500, budget 10240)'
$rig = New-TestRig @{ FixedMib = 5000; TransientMib = 500; CeilingMib = 9472; InitialMib = 1024 }
try {
  $cfg = New-AutoCfg 10240
  $r = Invoke-CieAutoSize $rig.Ctx $cfg
  Assert-That $r.ok 'auto-size ok'
  Assert-That ($r.cache_mib -gt 1024) ('cache grew from 1024 to ' + $r.cache_mib)
  Assert-That (($r.peak_mib + 768) -le 10240) ('final sampled peak ' + $r.peak_mib + ' + margin is within the budget')
  Assert-That (($r.peak_mib + 768) -ge 10240 - 400) 'final peak is within ~400 MiB of the target (does not under-fill)'
  $posts = @($rig.S.log | Where-Object { $_.method -eq 'POST' -and $_.path -eq '/moe-cache' })
  Assert-That ($posts.Count -ge 1) ('resize POSTs sent: ' + $posts.Count)
  Assert-That (-not ($posts | Where-Object { $_.token -ne 'tok' })) 'every POST carried the token'
  $comps = @($rig.S.log | Where-Object { $_.path -eq '/completion' })
  Assert-That (-not ($comps | Where-Object { $_.body -notmatch '"cache_prompt":false' })) 'every warm-up sent cache_prompt:false'
  Assert-That ($rig.Ctx.Luid -eq 'l1') 'primary adapter kept'
  Assert-That ($rig.Stops.Count -eq 0) 'the helper did not stop the server on success'
} finally { Remove-TestRig $rig }

Write-Host '[3] start over budget -> shrink'
$rig = New-TestRig @{ FixedMib = 8500; TransientMib = 400; CeilingMib = 9472; InitialMib = 1024 }
try {
  $r = Invoke-CieAutoSize $rig.Ctx (New-AutoCfg 10240)
  Assert-That $r.ok 'auto-size ok'
  Assert-That (($r.peak_mib + 768) -le 10240) ('final sampled peak ' + $r.peak_mib + ' + margin is within the budget')
  Assert-That ($r.cache_mib -lt 1024) ('cache shrank below the start: ' + $r.cache_mib)
  Assert-That (@($r.iterations | Where-Object { $_.decision -eq 'shrink' }).Count -ge 1) 'a shrink was decided'
} finally { Remove-TestRig $rig }

Write-Host '[4] cache costs 1.3 MiB of VRAM per MiB: the first growth overshoots and the loop corrects it'
$rig = New-TestRig @{ FixedMib = 5000; TransientMib = 500; CeilingMib = 9472; InitialMib = 1024; Factor = 1.3 }
try {
  $r = Invoke-CieAutoSize $rig.Ctx (New-AutoCfg 10240)
  Assert-That $r.ok 'auto-size ok'
  Assert-That (($r.peak_mib + 768) -le 10240) ('final sampled peak ' + $r.peak_mib + ' + margin is within the budget')
  Assert-That ($r.iterations.Count -ge 2) ('needed more than one iteration: ' + $r.iterations.Count)
} finally { Remove-TestRig $rig }

Write-Host '[5] infeasible budget stops the server and reports it'
$rig = New-TestRig @{ FixedMib = 9800; TransientMib = 300; CeilingMib = 9472; InitialMib = 1024 }
try {
  $cfg = @{ Auto = $true; Elastic = $false; Detach = $false; OnExit = 'leave'; AutoCfg = (New-AutoCfg 10240); ElasticCfg = @{ StopFile = $null; MaxRun = 0 } }
  $code = Invoke-CieSession $rig.Ctx $cfg
  Assert-Eq $code 2 'session exit code 2'
  Assert-Eq $rig.Stops.Count 1 'the server it started was stopped exactly once (even with -OnExit leave)'
  Assert-That ((@($rig.Said) -join "`n") -match 'INFEASIBLE') 'message says INFEASIBLE'
  $last = @($rig.S.log | Where-Object { $_.method -eq 'POST' -and $_.path -eq '/moe-cache' }) | Select-Object -Last 1
  Assert-That ($last.body -match '"mib":0') 'the cache was resized to 0 and measured before giving up'
} finally { Remove-TestRig $rig }

Write-Host '[5b] a grow that the engine fails keeps the old cache and lowers the working ceiling'
$rig = New-TestRig @{ FixedMib = 5000; TransientMib = 500; CeilingMib = 9472; InitialMib = 1024 }
try {
  $rig.S.fail_next_resize = $true
  $r = Invoke-CieAutoSize $rig.Ctx (New-AutoCfg 10240)
  Assert-That $r.ok 'auto-size still ends ok'
  Assert-That (@($r.iterations | Where-Object { $_.Contains('resize_failed') }).Count -eq 1) 'the failed grow is recorded'
  Assert-That (($r.peak_mib + 768) -le 10240) ('final sampled peak ' + $r.peak_mib + ' + margin is within the budget')
  Assert-That ($r.cache_mib -gt 1024) 'it still grew after the failure, to a smaller size'
} finally { Remove-TestRig $rig }

Write-Host '[5c] an implausible fixed cost or a server on several GPUs is an internal error: stop and exit nonzero'
foreach ($case in @(
    @{ name = 'sampled peak below the cache the engine holds (negative fixed cost)'; own = 500.0; two = $false; want = 'does not appear resident in dedicated GPU memory.*smaller -VramBudgetMiB' },
    @{ name = 'sampled peak above the whole card'; own = 20000.0; two = $false; want = 'implausible fixed cost' },
    @{ name = 'the server reports two GPUs in /moe-cache'; own = $null; two = $true; want = 'uses 2 GPUs' })) {
  $rig = New-TestRig @{ FixedMib = 5000; TransientMib = 500; CeilingMib = 9472; InitialMib = 1024 }
  try {
    if ($null -ne $case.own) { $v = $case.own; $rig.Ctx.ReadOwn = { @{ total = $v; byLuid = @{ 'l1' = $v } } }.GetNewClosure() }
    $rig.S.two_gpus = $case.two
    $cfg = @{ Auto = $true; Elastic = $false; Detach = $false; OnExit = 'leave'; AutoCfg = (New-AutoCfg 10240); ElasticCfg = @{ StopFile = $null; MaxRun = 0 } }
    $code = Invoke-CieSession $rig.Ctx $cfg
    Assert-Eq $code 3 ($case.name + ': exit code 3')
    Assert-Eq $rig.Stops.Count 1 ($case.name + ': the server is stopped')
    Assert-That ((@($rig.Said) -join "`n") -match $case.want) ($case.name + ': message')
    $posts = @($rig.S.log | Where-Object { $_.method -eq 'POST' -and $_.path -eq '/moe-cache' })
    Assert-Eq $posts.Count 0 ($case.name + ': the loop did not continue (no resize)')
  } finally { Remove-TestRig $rig }
}
# -Elastic alone checks the GPU backends too (the post-launch check used to run for -Auto only)
$rig = New-TestRig @{ FixedMib = 5000; TransientMib = 500; CeilingMib = 9472; InitialMib = 1024 }
try {
  $rig.S.two_gpus = $true
  $cfg = @{ Auto = $false; Elastic = $true; Detach = $false; OnExit = 'leave'; AutoCfg = (New-AutoCfg 10240); ElasticCfg = @{ StopFile = $null; MaxRun = 0 } }
  $code = Invoke-CieSession $rig.Ctx $cfg
  Assert-Eq $code 3 '-Elastic alone, server on two GPUs: exit code 3'
  Assert-Eq $rig.Stops.Count 1 '-Elastic alone, server on two GPUs: the server is stopped'
  Assert-That ((@($rig.Said) -join "`n") -match 'uses 2 GPUs') '-Elastic alone, server on two GPUs: message'
  Assert-Eq @($rig.S.log | Where-Object { $_.method -eq 'POST' }).Count 0 '-Elastic alone, server on two GPUs: no warm-up or resize was sent'
} finally { Remove-TestRig $rig }
# the fixed cost subtracts the GPU's cache only: staging/host buffers in cache_mib are not in dedicated memory
$rig = New-TestRig @{ FixedMib = 300; TransientMib = 100; CeilingMib = 9472; InitialMib = 1024 }
try {
  $rig.S.staging_mib = 1024
  $r = Invoke-CieAutoSize $rig.Ctx (New-AutoCfg 10240)
  Assert-That ($r.ok -and -not $r.internal) 'cache_mib that includes 1024 MiB of staging does not make a healthy run implausible'
  Assert-That ($r.fixed_mib -lt 600) ('the fixed cost is computed from the GPU cache only (' + $r.fixed_mib + ' MiB)')
} finally { Remove-TestRig $rig }
$rig = New-TestRig @{ FixedMib = 5000; TransientMib = 500; CeilingMib = 9472; InitialMib = 1024 }
try {
  $cfg = @{ Auto = $true; Elastic = $false; Detach = $false; OnExit = 'leave'; AutoCfg = (New-AutoCfg 4096 768); ElasticCfg = @{ StopFile = $null; MaxRun = 0 } }
  $code = Invoke-CieSession $rig.Ctx $cfg
  Assert-Eq $code 2 'a legitimately too small budget (fixed cost above it but below the card) is still INFEASIBLE, exit 2'
} finally { Remove-TestRig $rig }

Write-Host '[6] endpoint refusals and failure reporting'
$rig = New-TestRig @{ CeilingMib = 2000; InitialMib = 1024 }
try {
  $r = Set-CieCache $rig.Ctx 3000
  Assert-That ((-not $r.ok) -and $r.http -eq 403) 'above the ceiling -> 403, not ok'
  $r = Set-CieCache $rig.Ctx 1500
  Assert-That ($r.ok -and $r.status -eq 1) 'within the ceiling -> status 1'
  $r = Set-CieCache $rig.Ctx 1500
  Assert-That ($r.ok -and $r.status -eq 0) 'same size -> status 0'
  $rig.S.fail_next_resize = $true
  $r = Set-CieCache $rig.Ctx 1200
  Assert-That ((-not $r.ok) -and $r.http -eq 500 -and $null -ne $r.after) 'engine failure -> 500 and the state is read back'
  $bad = $rig.Ctx.Clone(); $bad.Token = 'nope'
  $r = Set-CieCache $bad 1000
  Assert-That ((-not $r.ok) -and $r.http -eq 403) 'wrong token -> 403'
} finally { Remove-TestRig $rig }

Write-Host '[7] primary adapter is chosen by the largest sampled usage'
$rig = New-TestRig @{ FixedMib = 5000; TransientMib = 500; CeilingMib = 9472 } ''
try {
  $r = Invoke-CieAutoSize $rig.Ctx (New-AutoCfg 10240)
  Assert-That ($rig.Ctx.Luid -eq 'l1') 'chose l1 (the 150 MiB on l0 is ignored for the budget)'
  Assert-That (($r.peak_mib) -gt 5000) 'peak is the l1 figure'
} finally { Remove-TestRig $rig }

Write-Host '[8] elastic decision table'
$c = @{ low = 1000; high = 3000; dwell = 60; min_interval = 30; shrink_interval = 5; max_step = 2000; shrink_pad = 250; min_grow = 256; ceiling = 8000; budget = 0; margin = 0; max_grows = 0 }
function Step { param($o) $s = @{ now = 100.0; free_mib = 2000.0; own_mib = 6000.0; cache_req = 4000; last_resize_at = $null; above_since = $null; grows_hour = 0 }; foreach ($k in $o.Keys) { $s[$k] = $o[$k] }; return Get-CieElasticDecision $c $s }
$d = Step @{ free_mib = 500.0 }
Assert-Eq $d.action 'shrink' 'free below low-water -> shrink'
Assert-Eq $d.target 3250 'shrink by deficit 500 + pad 250 = 750'
$d = Step @{ free_mib = -3000.0 }
Assert-Eq $d.target 2000 'shrink is capped by the max step'
$d = Step @{ free_mib = 500.0; cache_req = 0 }
Assert-Eq $d.action 'none' 'cache already 0 -> nothing to release'
$d = Step @{ free_mib = 500.0; last_resize_at = 97.0 }
Assert-Eq $d.action 'none' 'shrink rate-limited inside the shrink interval'
$d = Step @{ free_mib = 2000.0; above_since = 50.0 }
Assert-Eq $d.action 'none' 'inside the band: no action'
Assert-That ($null -eq $d.above_since) 'inside the band the dwell timer resets'
$d = Step @{ free_mib = 5000.0 }
Assert-That ($d.action -eq 'none' -and $d.above_since -eq 100.0) 'above high-water starts the dwell timer, no action'
$d = Step @{ free_mib = 5000.0; above_since = 30.0 }
Assert-Eq $d.action 'grow' 'dwell elapsed -> grow'
Assert-Eq $d.target 6000 'grow by room = free 5000 - high 3000 = 2000 (the max step)'
$d = Step @{ free_mib = 3600.0; above_since = 30.0 }
Assert-Eq $d.action 'grow' 'small room still grows'
Assert-Eq $d.target 4600 'grow leaves free at the high-water mark (room 600)'
$d = Step @{ free_mib = 3100.0; above_since = 30.0 }
Assert-Eq $d.action 'none' 'room 100 < min grow 256 -> none'
$d = Step @{ free_mib = 5000.0; above_since = 30.0; last_resize_at = 85.0 }
Assert-Eq $d.action 'none' 'grow rate-limited inside the min interval'
$d = Step @{ free_mib = 9000.0; above_since = 30.0; cache_req = 7500 }
Assert-Eq $d.target 8000 'grow never exceeds the ceiling'
$d = Step @{ free_mib = 9000.0; above_since = 30.0; cache_req = 8000 }
Assert-Eq $d.action 'none' 'at the ceiling -> none'
$c.max_grows = 3
$d = Step @{ free_mib = 5000.0; above_since = 30.0; grows_hour = 3 }
Assert-Eq $d.action 'none' 'grow cap per hour reached -> none'
$d = Step @{ free_mib = 500.0; grows_hour = 3 }
Assert-Eq $d.action 'shrink' 'the grow cap never blocks a shrink'
$c.max_grows = 0
$c.budget = 10000; $c.margin = 700
$d = Step @{ free_mib = 9000.0; above_since = 30.0; own_mib = 8900.0; cache_req = 3000 }
Assert-Eq $d.target 3400 'grow is capped by the budget headroom (10000 - 700 - 8900 = 400)'
$c.budget = 0; $c.margin = 0

Write-Host '[9] elastic loop with a second workload (fake clock, mock server)'
$rig = New-TestRig @{ FixedMib = 5000; TransientMib = 0; CeilingMib = 6000; InitialMib = 4000; TotalMib = 16000 }
try {
  $logf = Join-Path ([IO.Path]::GetTempPath()) ('cie-test-' + [guid]::NewGuid().ToString('N') + '.jsonl')
  $rig.Ctx.JsonLog = $logf
  $S = $rig.S
  # t=40 another process takes 6000 MiB (free 16000-9000-6000 = 1000 -> not below 1000 yet, so 7000), t=400 it leaves
  $rig.Clock.hook = { param($t) if ($t -ge 40 -and $t -lt 400) { $S.other_mib = 7000.0 } elseif ($t -ge 400) { $S.other_mib = 0.0 } }.GetNewClosure()
  $ecfg = @{ Low = 1000; High = 3000; Dwell = 60; MinInterval = 30; ShrinkInterval = 5; MaxStep = 2000; ShrinkPad = 250; MinGrow = 256; Ceiling = 6000; Budget = 0; Margin = 0; Poll = 2; MaxGrows = 0; StopFile = $null; MaxRun = 900 }
  $r = Invoke-CieElastic $rig.Ctx $ecfg
  $lines = @(Get-Content -LiteralPath $logf | ForEach-Object { $_ | ConvertFrom-Json })
  $rs = @($lines | Where-Object { $_.event -eq 'resize' })
  Assert-That ($rs.Count -ge 2) ('at least one shrink and one grow: ' + $rs.Count + ' resizes')
  Assert-That ($rs[0].action -eq 'shrink') 'the first resize is a shrink'
  Assert-That (-not ($rs | Where-Object { -not $_.ok })) 'every resize succeeded'
  $times = @(); $t = 0
  $mx = ($rs | ForEach-Object { $_.target_mib } | Measure-Object -Maximum).Maximum
  Assert-That ($mx -le 6000) ('never above the ceiling (max target ' + $mx + ')')
  Assert-That ($rs.Count -le 8) 'no oscillation (few resizes)'
  Assert-That ($S.cache_req_mib -gt 4000 -or $S.cache_req_mib -eq 6000 -or $S.cache_req_mib -ge 3000) 'cache ended in range'
  $afterShrinkMin = ($rs | ForEach-Object { $_.cache_requested_mib } | Measure-Object -Minimum).Minimum
  Assert-That ($S.cache_req_mib -gt $afterShrinkMin) ('grew back after the other workload left (final ' + $S.cache_req_mib + ')')
  Assert-That (@($lines | Where-Object { $_.event -eq 'poll' -and $_.action -eq 'none' }).Count -gt 5) 'quiet polls are logged too'
  Remove-Item -LiteralPath $logf -ErrorAction SilentlyContinue
} finally { Remove-TestRig $rig }

Write-Host '[9b] auto + elastic through the session: the controller never grows past the measured cache'
$rig = New-TestRig @{ FixedMib = 5000; TransientMib = 500; CeilingMib = 9472; InitialMib = 1024; TotalMib = 16000 }
try {
  $logf = Join-Path ([IO.Path]::GetTempPath()) ('cie-test-' + [guid]::NewGuid().ToString('N') + '.jsonl')
  $rig.Ctx.JsonLog = $logf
  $acfg = New-AutoCfg 10240
  $ecfg = @{ Low = 1000; High = 3000; Dwell = 20; MinInterval = 10; ShrinkInterval = 5; MaxStep = 2000; ShrinkPad = 250; MinGrow = 256; Ceiling = $acfg.Ceiling; Budget = 10240; Margin = 768; Poll = 2; MaxGrows = 0; StopFile = $null; MaxRun = 200 }
  $cfg = @{ Auto = $true; Elastic = $true; Detach = $false; OnExit = 'leave'; AutoCfg = $acfg; ElasticCfg = $ecfg }
  $code = Invoke-CieSession $rig.Ctx $cfg
  Assert-Eq $code 0 'session ok'
  $autoCache = $rig.Ctx.Auto.cache_mib
  $lines = @(Get-Content -LiteralPath $logf | ForEach-Object { $_ | ConvertFrom-Json })
  $grows = @($lines | Where-Object { $_.event -eq 'resize' -and $_.action -eq 'grow' })
  Assert-Eq $grows.Count 0 'no grow after auto-size (free VRAM is plentiful, but the cache is already as large as was measured)'
  Assert-Eq $rig.S.cache_req_mib $autoCache 'cache unchanged'
  Assert-That ((Get-MockOwnMib $rig.S) + 768 -le 10240) 'idle usage + margin within the budget'
  Remove-Item -LiteralPath $logf -ErrorAction SilentlyContinue
} finally { Remove-TestRig $rig }

Write-Host '[10] elastic: stop file and dead server end the loop; the server is left alone'
$rig = New-TestRig @{ FixedMib = 5000; TransientMib = 0; CeilingMib = 6000; InitialMib = 4000 }
try {
  $sf = Join-Path ([IO.Path]::GetTempPath()) ('cie-stop-' + [guid]::NewGuid().ToString('N'))
  $S = $rig.S
  $rig.Clock.hook = { param($t) if ($t -ge 20) { Set-Content -LiteralPath $sf -Value 'x' } }.GetNewClosure()
  $ecfg = @{ Low = 1000; High = 3000; Dwell = 60; MinInterval = 30; ShrinkInterval = 5; MaxStep = 2000; ShrinkPad = 250; MinGrow = 256; Ceiling = 6000; Budget = 0; Margin = 0; Poll = 2; MaxGrows = 0; StopFile = $sf; MaxRun = 0 }
  $r = Invoke-CieElastic $rig.Ctx $ecfg
  Assert-That ($r.polls -le 15) ('stopped after the stop file appeared (' + $r.polls + ' polls)')
  Assert-Eq $rig.Stops.Count 0 'elastic itself never stops the server'
  Remove-Item -LiteralPath $sf -ErrorAction SilentlyContinue
} finally { Remove-TestRig $rig }

Write-Host '[11] helpers and CLI'
Assert-Eq (ConvertTo-CieArgString @('-m', 'X:\a b\m.gguf', '--x', '')) '-m "X:\a b\m.gguf" --x ""' 'argument quoting'
Assert-Eq ((Split-CieArgString '-c 4096 --name "a b"') -join '|') '-c|4096|--name|a b' 'ServerArgs splitting'
$imp = Get-CiePeImports (Join-Path $env:SystemRoot 'System32\kernel32.dll')
Assert-That ($imp.Count -gt 0) ('PE import parser reads kernel32.dll (' + $imp.Count + ' imports)')
$ps = (Get-Command powershell.exe).Source
$out = & $ps -NoProfile -ExecutionPolicy Bypass -File $cie run -Model 'C:\m x.gguf' -VramBudgetMiB 12288 -Auto -Elastic -DryRun -Device ROCm1 -UBatch 2048 -Mtp -ServerArgs '-c 4096' | Out-String
Assert-That ($LASTEXITCODE -eq 0) 'DryRun exits 0'
Assert-That ($out -match '--cpu-moe' -and $out -match '--moe-cache-max-mib 11520' -and $out -match '--endpoint-moe-cache' -and $out -match '--moe-cache-mib 1024') 'DryRun prints the cache flags and the ceiling'
Assert-That ($out -match '--spec-type draft-mtp' -and $out -match '-dev ROCm0' -and $out -match 'HIP_VISIBLE_DEVICES=1' -and $out -match '-ub 2048' -and $out -match '-c 4096') 'DryRun prints MTP, device, ubatch and the context from -ServerArgs'
Assert-That ($out -notmatch 'cache-ram') 'DryRun: no --cache-ram by default'
Assert-That ($out -notmatch '-c 8192') 'a context in -ServerArgs replaces the default'
$out = & $ps -NoProfile -ExecutionPolicy Bypass -File $cie run -Model x -VramBudgetMiB 8192 -Auto -DryRun -Device ROCm1 -CacheRamMiB 0 -HostWsCapGiB 16 | Out-String
Assert-That ($out -match '--cache-ram 0' -and $out -match 'working-set cap: hard maximum of 16.0 GiB') 'DryRun: -CacheRamMiB and -HostWsCapGiB are shown'
$out = & $ps -NoProfile -ExecutionPolicy Bypass -File $cie run -Model x -VramBudgetMiB 8192 -Auto -DryRun -CacheRamMiB 0 -ServerArgs '--cache-ram 5' | Out-String
Assert-That ($LASTEXITCODE -ne 0 -and $out -match 'not both') 'both -CacheRamMiB and --cache-ram in -ServerArgs are refused'
$out = & $ps -NoProfile -ExecutionPolicy Bypass -File $cie run -Model x -VramBudgetMiB 8192 -Auto -DryRun -ServerArgs '--port 9' | Out-String
Assert-That ($LASTEXITCODE -ne 0 -and $out -match 'do not pass --port') 'a conflicting -ServerArgs flag is refused'
$out = & $ps -NoProfile -ExecutionPolicy Bypass -File $cie run -Model x -Auto -DryRun | Out-String
Assert-That ($LASTEXITCODE -ne 0 -and $out -match 'VramBudgetMiB is required') 'missing budget is refused'

Write-Host '[11b] Stop-CieProcesses waits for the exit and only touches what it is given'
$sleeper = Start-Process powershell.exe -ArgumentList '-NoProfile -Command Start-Sleep -Seconds 120' -WindowStyle Hidden -PassThru
$bystander = Start-Process powershell.exe -ArgumentList '-NoProfile -Command Start-Sleep -Seconds 120' -WindowStyle Hidden -PassThru
try {
  $null = $sleeper.Handle; $null = $bystander.Handle
  Start-Sleep -Milliseconds 500
  $said2 = New-Object System.Collections.ArrayList
  $rep = Stop-CieProcesses @($sleeper) { param($m) [void]$said2.Add($m) } 30 0
  Assert-That $rep.all_exited 'reports all exited'
  Assert-That $sleeper.HasExited 'the stopped process has exited when the function returns'
  Assert-That (-not $bystander.HasExited) 'another process is untouched'
  Assert-That ((@($said2) -join ' ') -match "server pid $($sleeper.Id) exited") 'the exit is logged'
  $rep = Stop-CieProcesses @($sleeper) { param($m) } 30 0
  Assert-That $rep.all_exited 'stopping an already exited process is fine'
} finally { try { $bystander.Kill() } catch { }; try { $sleeper.Kill() } catch { } }

Write-Host '[11c] every mode needs exactly one named GPU when several are visible (dry runs with injected device lists)'
$psx = (Get-Command powershell.exe).Source
function Invoke-CieDry { param([string]$Devices, [string[]]$More) $env:CIE_TEST_FAKE_DEVICES = $Devices; try { $o = & $psx -NoProfile -ExecutionPolicy Bypass -File $cie run -Model x -VramBudgetMiB 12288 -DryRun -TestHooks @More | Out-String; return @{ code = $LASTEXITCODE; text = $o } } finally { Remove-Item Env:\CIE_TEST_FAKE_DEVICES -ErrorAction SilentlyContinue } }
$two = 'ROCm0:Mock GPU A;ROCm1:Mock GPU B'
function Get-CmdLine { param($Text) return (($Text -split "`n" | Where-Object { $_ -match '^command:' }) -join ' ') }
function Get-DevCount { param($Text) return [regex]::Matches((Get-CmdLine $Text), '(^|\s)-dev ').Count }
$r = Invoke-CieDry $two @('-Auto')
Assert-Eq $r.code 2 'two GPUs, no -Device, -Auto: exit 2'
Assert-That ($r.text -match 'ROCm0: Mock GPU A' -and $r.text -match 'ROCm1: Mock GPU B' -and $r.text -match 'Pass -Device' -and $r.text -match 'Nothing was started') 'the message lists the devices and says to pass -Device'
Assert-That ($r.text -notmatch 'command: llama-server') 'no command line is printed (nothing would be started)'
$r = Invoke-CieDry $two @('-Auto', '-Elastic')
Assert-Eq $r.code 2 'two GPUs, -Auto -Elastic: exit 2'
$r = Invoke-CieDry $two @('-Elastic', '-CacheMiB', '2048')
Assert-Eq $r.code 2 'two GPUs, -Elastic alone: exit 2'
$r = Invoke-CieDry $two @('-Auto', '-Device', 'ROCm1')
Assert-That ($r.code -eq 0 -and (Get-CmdLine $r.text) -match '-dev ROCm0' -and $r.text -match 'HIP_VISIBLE_DEVICES=1 CUDA_VISIBLE_DEVICES=1') 'with -Device ROCm1 the child sees only physical GPU 1 and the server gets -dev ROCm0'
$r = Invoke-CieDry $two @('-Auto', '-ServerArgs', '"-dev ROCm0"')
Assert-That ($r.code -eq 0 -and (Get-CmdLine $r.text) -match '-dev ROCm0' -and $r.text -match 'HIP_VISIBLE_DEVICES=0 ') '-dev in -ServerArgs counts as a device choice (and is isolated)'
$r = Invoke-CieDry $two @('-Auto', '-Device', '"ROCm0,ROCm1"')
Assert-That ($r.code -eq 2 -and $r.text -match 'names several') '-Device naming two GPUs is refused'
$r = Invoke-CieDry $two @('-CacheMiB', '2048')
Assert-That ($r.code -eq 2 -and $r.text -match 'ROCm1: Mock GPU B' -and $r.text -match 'Pass -Device' -and $r.text -match '-AllDevices' -and $r.text -match 'Nothing was started' -and $r.text -notmatch 'command: llama-server') 'plain run, two GPUs, no device: exit 2, lists the devices, says how to choose'
$r = Invoke-CieDry $two @('-CacheMiB', '2048', '-Device', 'ROCm1')
Assert-That ($r.code -eq 0 -and (Get-DevCount $r.text) -eq 1 -and $r.text -match 'HIP_VISIBLE_DEVICES=1') 'plain run with -Device ROCm1 is accepted'
$r = Invoke-CieDry $two @('-CacheMiB', '2048', '-ServerArgs', '"-dev ROCm1"')
Assert-That ($r.code -eq 0 -and (Get-CmdLine $r.text) -match '-dev ROCm0' -and $r.text -match 'HIP_VISIBLE_DEVICES=1') 'plain run with -dev in -ServerArgs is accepted'
$r = Invoke-CieDry $two @('-CacheMiB', '2048', '-ServerArgs', '"-dev ROCm0,ROCm1"')
Assert-That ($r.code -eq 2 -and $r.text -match 'names several') 'plain run with -dev naming two GPUs in -ServerArgs is refused'
$r = Invoke-CieDry $two @('-CacheMiB', '2048', '-ServerArgs', '"--alias -dev --log-disable"')
Assert-That ($r.code -eq 2 -and $r.text -notmatch 'command: llama-server') 'reviewer example 1: --alias -dev --log-disable is refused (the "device" is a flag)'
$r = Invoke-CieDry $two @('-Auto', '-ServerArgs', '"-dev ROCm0 --device ROCm0,ROCm1"')
Assert-That ($r.code -eq 2 -and $r.text -match 'device selectors') 'reviewer example 2: two selectors in -ServerArgs are refused'
$r = Invoke-CieDry $two @('-CacheMiB', '2048', '-Device', 'ROCm1', '-ServerArgs', '"-dev ROCm0"')
Assert-That ($r.code -eq 2 -and $r.text -match 'different devices') '-Device ROCm1 with -dev ROCm0 in -ServerArgs is refused'
$r = Invoke-CieDry $two @('-CacheMiB', '2048', '-ServerArgs', '"--device=ROCm1"')
Assert-That ($r.code -eq 0 -and (Get-DevCount $r.text) -eq 1 -and (Get-CmdLine $r.text) -notmatch '--device') 'a --device=ROCm1 selector is recognised and the server gets one -dev'
$r = Invoke-CieDry $two @('-CacheMiB', '2048', '-ServerArgs', '"-dev=ROCm9"')
Assert-That ($r.code -eq 2 -and $r.text -match "not one that llama-server reports") 'a device that the list does not contain is refused'
$r = Invoke-CieDry $two @('-CacheMiB', '2048', '-Device', 'ROCm1', '-ServerArgs', '"-dev ROCm1"')
Assert-That ($r.code -eq 0 -and (Get-DevCount $r.text) -eq 1) 'the same device in -Device and in -ServerArgs is passed once'
foreach ($po in @('-devd ROCm1', '--device-draft ROCm1', '-ot x=ROCm1', '--override-tensor x=ROCm1', '--override-tensor=x=ROCm1', '-otd x=ROCm1', '--override-tensor-draft=x=ROCm1', '--rpc rpc-host-a:50052', '--main-device ROCm1')) {
  $r = Invoke-CieDry $two @('-CacheMiB', '2048', '-Device', 'ROCm0', '-ServerArgs', ('"' + $po + '"'))
  Assert-That ($r.code -eq 2 -and $r.text -match 'places something on a device' -and $r.text -notmatch 'command: llama-server') ("placement option '" + $po + "' with one chosen GPU: exit 2")
}
$r = Invoke-CieDry $two @('-CacheMiB', '2048', '-AllDevices', '-ServerArgs', '"-devd ROCm1"')
Assert-That ($r.code -eq 0 -and (Get-CmdLine $r.text) -match '-devd ROCm1') '-AllDevices: a placement option is the user''s explicit choice and passes'
foreach ($mo in @('-m other.gguf', '--models-dir models', '--models-preset p.ini', '--models-max=3')) {
  $r = Invoke-CieDry $two @('-CacheMiB', '2048', '-Device', 'ROCm0', '-ServerArgs', ('"' + $mo + '"'))
  Assert-That ($r.code -eq 2 -and $r.text -match 'model source or turns on the server' -and $r.text -notmatch 'command: llama-server') ("model source / router option '" + $mo + "': exit 2")
}
$env:HIP_VISIBLE_DEVICES = '1,0'
try { $r = Invoke-CieDry $two @('-CacheMiB', '2048', '-Device', 'ROCm0') } finally { Remove-Item Env:\HIP_VISIBLE_DEVICES -ErrorAction SilentlyContinue }
Assert-That ($r.code -eq 2 -and $r.text -match 'HIP_VISIBLE_DEVICES is set in the environment' -and $r.text -match 'Nothing was started') 'a HIP_VISIBLE_DEVICES mask in the parent: exit 2 from the command line too'
$r = Invoke-CieDry 'ROCm0:A;Vulkan0:B' @('-CacheMiB', '2048')
Assert-That ($r.code -eq 2 -and $r.text -match 'isolates one HIP or CUDA GPU') 'a Vulkan device in the list: exit 2 (scope cut), no device named'
$r = Invoke-CieDry 'ROCm0:A;Vulkan0:B' @('-CacheMiB', '2048', '-Device', 'ROCm0')
Assert-That ($r.code -eq 2 -and $r.text -match 'isolates one HIP or CUDA GPU') 'a Vulkan device in the list: exit 2 even with -Device ROCm0'
$r = Invoke-CieDry 'ROCm0:A;RPC0:rpc-host-b:50052' @('-CacheMiB', '2048', '-Device', 'ROCm0')
Assert-That ($r.code -eq 2 -and $r.text -match 'isolates one HIP or CUDA GPU') 'an RPC device in the list: exit 2'
$r = Invoke-CieDry 'ROCm0:A;Vulkan0:B' @('-CacheMiB', '2048', '-AllDevices')
Assert-That ($r.code -eq 0) 'other backends with -AllDevices: allowed'
$r = Invoke-CieDry 'ROCm0:A;ZenDNN:Zen;OpenVINO:CPU;KleidiAI:x;CPU:y' @('-CacheMiB', '2048')
Assert-That ($r.code -eq 0 -and (Get-CmdLine $r.text) -match '-dev ROCm0') 'ROCm0 + ZenDNN/OpenVINO/KleidiAI/CPU rows: not GPUs, the one GPU starts'
$r = Invoke-CieDry 'ROCm0:A;BLAS:OpenBLAS' @('-CacheMiB', '2048')
Assert-That ($r.code -eq 0 -and (Get-CmdLine $r.text) -match '-dev ROCm0' -and $r.text -match 'HIP_VISIBLE_DEVICES=0') 'a BLAS device next to one GPU is not a second GPU; the one GPU is chosen and isolated'
$r = Invoke-CieDry 'ROCm0:A;ROCm1:B;BLAS:OpenBLAS;CPU:Ryzen' @('-CacheMiB', '2048')
Assert-Eq $r.code 2 'two GPUs plus BLAS and CPU: still refused'
$r = Invoke-CieDry $two @('-CacheMiB', '2048', '-Device', '"ROCm0,ROCm1"')
Assert-That ($r.code -eq 2 -and $r.text -match 'names several' -and $r.text -match '-AllDevices') 'plain run with -Device naming two GPUs and no -AllDevices: exit 2'
$r = Invoke-CieDry $two @('-CacheMiB', '2048', '-Device', '"ROCm0,ROCm1"', '-AllDevices')
Assert-That ($r.code -eq 0 -and (Get-CmdLine $r.text) -match '-dev ROCm0,ROCm1' -and $r.text -match 'no isolation' -and $r.text -notmatch 'HIP_VISIBLE_DEVICES=') 'plain run with -Device naming two GPUs and -AllDevices is accepted, without isolation'
$r = Invoke-CieDry $two @('-CacheMiB', '2048', '-AllDevices')
Assert-That ($r.code -eq 0 -and (Get-DevCount $r.text) -eq 0 -and $r.text -match 'no isolation') 'plain run with -AllDevices and no device is accepted (explicit opt-in)'
$r = Invoke-CieDry $two @('-Auto', '-AllDevices')
Assert-That ($r.code -eq 2 -and $r.text -match 'cannot be combined') '-Auto -AllDevices: exit 2'
$r = Invoke-CieDry $two @('-Elastic', '-CacheMiB', '2048', '-Device', '"ROCm0,ROCm1"', '-AllDevices')
Assert-Eq $r.code 2 '-Elastic -AllDevices: exit 2'
$r = Invoke-CieDry 'ROCm0:Only GPU' @('-CacheMiB', '2048')
Assert-That ($r.code -eq 0 -and (Get-CmdLine $r.text) -match '-dev ROCm0' -and $r.text -match 'HIP_VISIBLE_DEVICES=0') 'plain run, one GPU, no device: accepted, the one GPU is chosen'
$r = Invoke-CieDry 'ROCm0:Only GPU' @('-Auto')
Assert-Eq $r.code 0 'a single GPU needs no -Device'
$r = Invoke-CieDry 'ROCm0:A;ROCm1:B;ROCm2:C' @('-CacheMiB', '2048', '-Device', 'ROCm2')
Assert-That ($r.code -eq 0 -and $r.text -match 'HIP_VISIBLE_DEVICES=2' -and (Get-CmdLine $r.text) -match '-dev ROCm0') 'ROCm2 becomes physical GPU 2 and ROCm0 in the child'
# a dry run that is not told the devices: Windows adapters are a report only, never authoritative
$r = Invoke-CieDry '' @('-CacheMiB', '2048', '-Device', 'ROCm1')
Assert-That ($r.code -eq 0 -and $r.text -match 'HIP_VISIBLE_DEVICES=1') 'dry run with -Device and no server: name checked by form, child environment shown'
# the CIE_TEST_* hooks are ignored without -TestHooks
$env:CIE_TEST_FAKE_DEVICES = $two
try { $o = & $psx -NoProfile -ExecutionPolicy Bypass -File $cie run -Model x -VramBudgetMiB 12288 -DryRun -CacheMiB 2048 -Device ROCm7 | Out-String; $codeNoHooks = $LASTEXITCODE } finally { Remove-Item Env:\CIE_TEST_FAKE_DEVICES -ErrorAction SilentlyContinue }
Assert-That ($codeNoHooks -eq 0 -and $o -notmatch 'not one that llama-server reports') 'CIE_TEST_FAKE_DEVICES set in the environment without -TestHooks has no effect'
$r = Invoke-CieDry $two @('-CacheMiB', '2048', '-Device', 'ROCm7')
Assert-That ($r.code -eq 2 -and $r.text -match 'not one that llama-server reports') 'the same call with -TestHooks uses the hook'
$env:CIE_TEST_FAKE_DEVICES = $two; $script:CieTestHooks = $false
try { $gd = Get-CieGpuDevices '' -NoServer } finally { $script:CieTestHooks = $true; Remove-Item Env:\CIE_TEST_FAKE_DEVICES -ErrorAction SilentlyContinue }
Assert-That ($gd.source -ne 'test') 'in-process: the hook is off when CieTestHooks is false'
# the runtime backend check counts GPU backends only, and the fixed cost never falls back to the aggregate
$gpu = { param($n, $c, $k) [pscustomobject]@{ backend = $n; cache_bytes = $c; compute_bytes = $k } }
$st1 = [pscustomobject]@{ cache_mib = 500; devices = @((& $gpu 'ROCm0' 1MB 1MB), (& $gpu 'BLAS' 0 5MB), (& $gpu 'CPU' 9MB 9MB)) }
$st2 = [pscustomobject]@{ cache_mib = 500; devices = @((& $gpu 'ROCm0' 1MB 1MB), (& $gpu 'ROCm1' 1MB 1MB)) }
$st3 = [pscustomobject]@{ cache_mib = 500; devices = @((& $gpu 'BLAS' 7MB 7MB)) }
Assert-That ($null -eq (Get-CieMultiGpuMessage $st1 '-Elastic')) 'a BLAS or CPU backend row is not a second GPU at runtime'
Assert-That ((Get-CieMultiGpuMessage $st2 '-Elastic') -match 'uses 2 GPUs') 'two GPU backends at runtime are caught'
Assert-That ((Get-CieGpuCacheMib $st1) -eq 1.0) 'the GPU cache is the sum over GPU backends only'
Assert-That ($null -eq (Get-CieGpuCacheMib $st3)) 'no GPU backend row: no cache figure (no fallback to cache_mib)'
$rig = New-TestRig @{ FixedMib = 5000; TransientMib = 500; CeilingMib = 9472; InitialMib = 1024 }
$origGet = ${function:Get-CieCacheState}
try {
  Set-Item -Path Function:\Get-CieCacheState -Value { param($Ctx) $x = & $origGet $Ctx; $x.devices = @(); return $x }.GetNewClosure()
  $r = Invoke-CieAutoSize $rig.Ctx (New-AutoCfg 10240)
  Assert-That ($r.internal -and $r.message -match 'no per-device GPU cache bytes') 'a server that reports no per-device GPU cache bytes: INTERNAL ERROR, no aggregate fallback'
} finally { Set-Item -Path Function:\Get-CieCacheState -Value $origGet; Remove-TestRig $rig }

# probe cleanup: if the descendants can not be enumerated the result is "not verified" (exit 3 in the gate), and the root is still killed
$sl = Start-Process powershell.exe -ArgumentList '-NoProfile', '-Command', 'Start-Sleep -Seconds 60' -WindowStyle Hidden -PassThru
$null = $sl.Handle
function Get-CimInstance { throw 'CIM unavailable (test)' }
try { $okTree = Stop-CieProbeTree $sl } finally { Remove-Item Function:\Get-CimInstance }
Assert-That (-not $okTree) 'Stop-CieProbeTree: CIM enumeration failure is reported as not verified'
Assert-That ($sl.HasExited) 'Stop-CieProbeTree: the root is killed even when the enumeration fails'
$sl2 = Start-Process powershell.exe -ArgumentList '-NoProfile', '-Command', 'Start-Sleep -Seconds 60' -WindowStyle Hidden -PassThru
$null = $sl2.Handle
Assert-That ((Stop-CieProbeTree $sl2) -and $sl2.HasExited) 'Stop-CieProbeTree: with working enumeration it reports verified'

# a wait that throws is not a verified exit (a disposed Process object throws in WaitForExit)
$sl3 = Start-Process powershell.exe -ArgumentList '-NoProfile', '-Command', 'Start-Sleep -Seconds 60' -WindowStyle Hidden -PassThru
$sl3id = $sl3.Id; $sl3.Dispose()
try { $rep3 = Stop-CieProcesses ([System.Diagnostics.Process[]]@($sl3)) $null 2 0 } finally { Stop-Process -Id $sl3id -Force -ErrorAction SilentlyContinue }
Assert-That (-not $rep3.all_exited) 'Stop-CieProcesses: a WaitForExit that throws is reported as NOT exited'
$sl4 = Start-Process powershell.exe -ArgumentList '-NoProfile', '-Command', 'Start-Sleep -Seconds 60' -WindowStyle Hidden -PassThru
$sl4id = $sl4.Id; $sl4.Dispose()
try { $okTree4 = Stop-CieProbeTree $sl4 } finally { Stop-Process -Id $sl4id -Force -ErrorAction SilentlyContinue }
Assert-That (-not $okTree4) 'Stop-CieProbeTree: a root whose wait throws is not verified'

Write-Host '[12] cie.ps1 run end to end against a stand-alone mock started through a .cmd stub'
function New-CieOwnDir([string]$Path) {
  # a folder only this user, SYSTEM and Administrators can change (TEMP on a shared PC can grant other accounts Modify, and cie.ps1
  # refuses a server folder that another account can change)
  $me = [System.Security.Principal.WindowsIdentity]::GetCurrent().User
  $acl = New-Object System.Security.AccessControl.DirectorySecurity; $acl.SetAccessRuleProtection($true, $false)
  $inh = [System.Security.AccessControl.InheritanceFlags]'ContainerInherit, ObjectInherit'
  foreach ($sid in $me, (New-Object System.Security.Principal.SecurityIdentifier('S-1-5-18')), (New-Object System.Security.Principal.SecurityIdentifier('S-1-5-32-544'))) { $acl.AddAccessRule((New-Object System.Security.AccessControl.FileSystemAccessRule($sid, 'FullControl', $inh, 'None', 'Allow'))) }
  $acl.SetOwner($me); $null = [System.IO.Directory]::CreateDirectory($Path, $acl)
}
$work = Join-Path $env:LOCALAPPDATA ('cie-e2e-' + [guid]::NewGuid().ToString('N'))   # not under TEMP: cie.ps1 refuses a server folder below one that other accounts can change
New-CieOwnDir $work
$mockMain = Join-Path $here 'mock-server-main.ps1'
Set-Content -LiteralPath (Join-Path $work 'stub.cmd') -Encoding ASCII -Value ('@echo off' + "`r`n" + 'powershell -NoProfile -ExecutionPolicy Bypass -File "' + $mockMain + '" %*')
Set-Content -LiteralPath (Join-Path $work 'exit7.cmd') -Encoding ASCII -Value ('@exit /b 7')
function Invoke-CieChild {
  # runs cie.ps1 as its own powershell with output in files; returns exit code and text, kills the child after $TimeoutSec
  param([string[]]$CieArgs, [int]$TimeoutSec = 120, [switch]$NoHooks)
  $o = Join-Path $work ([guid]::NewGuid().ToString('N') + '.out')
  $argLine = '-NoProfile -ExecutionPolicy Bypass -File "' + $cie + '" ' + ($CieArgs -join ' ') + $(if ($NoHooks) { '' } else { ' -TestHooks' })
  $p = Start-Process powershell.exe -ArgumentList $argLine -RedirectStandardOutput $o -WindowStyle Hidden -PassThru
  $null = $p.Handle
  $done = $p.WaitForExit($TimeoutSec * 1000)
  if (-not $done) { try { $p.Kill() } catch { } }
  return @{ done = $done; code = $(if ($done) { $p.ExitCode } else { -1 }); text = (Get-Content -LiteralPath $o -Raw -ErrorAction SilentlyContinue) }
}
$env:CIE_MOCK_OUT = $work
try {
  $stub = Join-Path $work 'stub.cmd'
  $port = $script:nextPort + 50
  # 0: no -Device on a "machine" whose server lists two GPUs: refused before anything is started
  $r = Invoke-CieChild @('run', '-Model', 'x.gguf', '-Server', ('"' + $stub + '"'), '-VramBudgetMiB', '10240', '-Auto', '-Port', $port, '-LogDir', ('"' + (Join-Path $work 'z') + '"'))
  Assert-Eq $r.code 2 '0: exit code 2'
  Assert-That ($r.text -match 'ROCm0: Mock GPU A' -and $r.text -match 'ROCm1: Mock GPU B' -and $r.text -match 'reports \(--list-devices\)') '0: the devices come from llama-server --list-devices'
  Assert-That (-not (Test-Path (Join-Path $work 'args.txt'))) '0: no server was started'
  # 0b: plain run (fixed cache, no -Auto) on the same two-GPU "machine": refused, and the mock's own record shows no model server was started
  $r = Invoke-CieChild @('run', '-Model', 'x.gguf', '-Server', ('"' + $stub + '"'), '-VramBudgetMiB', '10240', '-CacheMiB', '2048', '-Port', ($port + 10), '-LogDir', ('"' + (Join-Path $work 'z2') + '"'))
  Assert-Eq $r.code 2 '0b: plain run, no device: exit code 2'
  Assert-That ($r.text -match 'ROCm0: Mock GPU A' -and $r.text -match 'ROCm1: Mock GPU B' -and $r.text -match 'Pass -Device') '0b: the devices and the way to choose one are printed'
  Assert-That (-not (Test-Path (Join-Path $work 'args.txt')) -and -not (Test-Path (Join-Path $work 'pid.txt')) -and -not (Test-Path (Join-Path $work 'z2'))) '0b: the mock never started as a model server (no args.txt, pid.txt or log dir)'
  $r = Invoke-CieChild @('run', '-Model', 'x.gguf', '-Server', ('"' + $stub + '"'), '-VramBudgetMiB', '10240', '-Auto', '-AllDevices', '-Port', ($port + 11), '-LogDir', ('"' + (Join-Path $work 'z3') + '"'))
  Assert-Eq $r.code 2 '0b: -Auto -AllDevices: exit code 2'
  $r = Invoke-CieChild @('run', '-Model', 'x.gguf', '-Server', ('"' + $stub + '"'), '-VramBudgetMiB', '10240', '-CacheMiB', '2048', '-Device', '"ROCm0,ROCm1"', '-Port', ($port + 12), '-LogDir', ('"' + (Join-Path $work 'z4') + '"'))
  Assert-Eq $r.code 2 '0b: plain run, two devices, no -AllDevices: exit code 2'
  Assert-That (-not (Test-Path (Join-Path $work 'args.txt'))) '0b: still no model server started'
  # 0b2: the gate in-process against the real probe (the stub, started directly, no cmd.exe wrapper of ours)
  function New-GateP { param([hashtable]$More = @{}) $q = @{ Auto = $false; Elastic = $false; DryRun = $false; AllDevices = $false; Device = ''; ServerArgs = ''; Model = 'x'; Port = 1; Context = 8192; Parallel = 1; UBatch = 0; Mtp = $false; CacheMiB = 2048; VramBudgetMiB = 12288; MarginMiB = 768; InitialCacheMiB = 1024; CacheMaxMiB = 0; CacheRamMiB = -1 }; foreach ($k in $More.Keys) { $q[$k] = $More[$k] }; return $q }
  function Get-GateText {
    param([hashtable]$More = @{})
    $q = New-GateP $More; $pl = Get-CieRunPlan $q; $d = Resolve-CieLaunchDevice $q $pl $stub
    $pl2 = $(if ($d.ok) { Get-CieRunPlan $q $d.ChildDevice } else { $null })
    return @{ text = $(if ($d.ok) { $null } else { $d.text }); code = $(if ($d.ok) { 0 } else { $d.code }); dev = $d; plan = $pl2 }
  }
  function Set-FakeAdapters { param([int]$N) $script:fakeAdapterCount = $N; Set-Item -Path Function:\Get-CieAdapters -Value { $o = @(); for ($i = 0; $i -lt $script:fakeAdapterCount; $i++) { $o += @{ vendor = '1002'; total_mib = 16000.0; luid = ('a' + $i); name = ('adapter ' + $i) } }; return $o } }
  $origAdapters = ${function:Get-CieAdapters}
  try {
    # a live launch never relies on the Windows adapter list: an incomplete probe refuses, whatever Windows lists
    foreach ($fcase in @(
        @{ n = 'probe exit code 3'; env = @{ CIE_MOCK_LIST_EXIT = '3' } },
        @{ n = 'probe prints no device list'; env = @{ CIE_MOCK_LIST_GARBAGE = '1' } },
        @{ n = 'header without rows'; env = @{ CIE_MOCK_LIST_EMPTY = '1' } },
        @{ n = 'an unparsed line after the rows'; env = @{ CIE_MOCK_LIST_BADLINE = '1' } })) {
      foreach ($k in $fcase.env.Keys) { Set-Item -Path ('Env:\' + $k) -Value $fcase.env[$k] }
      try {
        foreach ($n in 0, 1, 2) { Set-FakeAdapters $n; $g = Get-GateText; Assert-That ($null -ne $g.text -and $g.code -eq 2) ('discovery incomplete (' + $fcase.n + ', ' + $n + ' adapters), no device: refused, exit 2') }
        Set-FakeAdapters 1
        $g = Get-GateText; Assert-That ($g.text -match 'name a device with -Device' -and $g.text -match 'Nothing was started') ('discovery incomplete (' + $fcase.n + '): the message says to name a device')
        $g = Get-GateText @{ Device = 'ROCm1' }; Assert-That ($null -ne $g.text -and $g.code -eq 2 -and $g.text -notmatch 'name a device' -and $g.text -match 'list-devices') ('discovery incomplete (' + $fcase.n + '), -Device ROCm1: refused too (no "looks like a name" fallback), without telling the user to name a device')
        $g = Get-GateText @{ AllDevices = $true }; Assert-That ($null -eq $g.text) ('discovery incomplete (' + $fcase.n + '), -AllDevices alone: allowed (explicit, no probe)')
      } finally { foreach ($k in $fcase.env.Keys) { Remove-Item -Path ('Env:\' + $k) -ErrorAction SilentlyContinue } }
    }
    Set-FakeAdapters 0
    $g = Get-GateText; Assert-That ($g.text -match 'ROCm0: Mock GPU A' -and $g.text -match 'ROCm1: Mock GPU B') 'the probe lists two GPUs: refused with the list (Windows adapters do not matter)'
    # isolation: the chosen GPU becomes the only visible one in the child environment
    $g = Get-GateText @{ Device = 'ROCm1' }
    Assert-That ($null -eq $g.text -and $g.dev.ChildDevice -eq 'ROCm0' -and $g.dev.Env['HIP_VISIBLE_DEVICES'] -eq '1' -and $g.dev.Env['CUDA_VISIBLE_DEVICES'] -eq '1') '-Device ROCm1: child HIP/CUDA_VISIBLE_DEVICES=1, server -dev ROCm0'
    Assert-That (@($g.plan.Args | Where-Object { $_ -eq '-dev' }).Count -eq 1 -and ($g.plan.Args -join ' ') -match '-dev ROCm0') 'the plan carries exactly one -dev, the renumbered one'
    foreach ($po in @('-devd ROCm1', '--override-tensor=x=ROCm1', '--rpc rpc-host-a:50052', '-ot x=ROCm1', '--device-draft=ROCm1')) {
      $g = Get-GateText @{ Device = 'ROCm0'; ServerArgs = $po }
      Assert-That ($null -ne $g.text -and $g.code -eq 2 -and $g.text -match 'places something on a device') ("in-process: '" + $po + "' with -Device ROCm0 is refused")
    }
    $env:CIE_MOCK_LIST_DEVICES = 'ROCm0:A;ROCm1:B;ROCm2:C'
    try {
      foreach ($mv in 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES') {
        Set-Item -Path ('Env:\' + $mv) -Value '1,0'
        try {
          $g = Get-GateText @{ Device = 'ROCm1' }
          Assert-That ($null -ne $g.text -and $g.code -eq 2 -and $g.text -match [regex]::Escape($mv) -and $g.text -match 'choose the GPU with -Device; the launcher sets the mask itself') ($mv + '=1,0 in the parent: refused (exit 2), no list mapping')
          $g = Get-GateText @{ Device = 'ROCm1'; AllDevices = $true }
          Assert-That ($null -eq $g.text) ($mv + ' in the parent with -AllDevices: allowed (no isolation)')
        } finally { Remove-Item -Path ('Env:\' + $mv) -ErrorAction SilentlyContinue }
      }
      foreach ($ev in 'LLAMA_ARG_DEVICE', 'LLAMA_ARG_HF_REPO', 'LLAMA_ARG_MODELS_DIR', 'LLAMA_ARG_MODELS_PRESET', 'LLAMA_ARG_RPC', 'LLAMA_ARG_OVERRIDE_TENSOR', 'LLAMA_ARG_MODEL', 'LLAMA_ARG_SERVICE_SOCK', 'llama_arg_device') {
        Set-Item -Path ('Env:\' + $ev) -Value 'x'
        try {
          $g = Get-GateText @{ Device = 'ROCm1' }
          Assert-That ($null -ne $g.text -and $g.code -eq 2 -and $g.text -match ('(?i)' + [regex]::Escape($ev))) ($ev + ' in the parent: refused (exit 2) with one isolated GPU')
          $g = Get-GateText @{ Device = 'ROCm1'; AllDevices = $true }
          Assert-That ($null -eq $g.text) ($ev + ' in the parent with -AllDevices: allowed (no isolation)')
        } finally { Remove-Item -Path ('Env:\' + $ev) -ErrorAction SilentlyContinue }
      }
      # llama.cpp config files: not the launcher's concern any more; the isolated server gets --standalone and reads none (the server refuses
      # router mode itself, see tools/server/server.cpp). With -AllDevices the server is started without --standalone, as upstream.
      $savedPd = $env:PROGRAMDATA; $savedAd = $env:APPDATA
      $cfgRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('cie-cfg-' + [guid]::NewGuid().ToString('N'))
      try {
        foreach ($which in 'PROGRAMDATA', 'APPDATA') {
          $pd = Join-Path $cfgRoot "$which-pd"; $ad = Join-Path $cfgRoot "$which-ad"
          New-Item -ItemType Directory -Force -Path (Join-Path $pd 'llama.cpp'), (Join-Path $ad 'llama.cpp') | Out-Null
          $env:PROGRAMDATA = $pd; $env:APPDATA = $ad
          $cfg = Join-Path (Join-Path $(if ($which -eq 'PROGRAMDATA') { $pd } else { $ad }) 'llama.cpp') 'config.ini'
          Set-Content -LiteralPath $cfg -Value "[*]`nhf-repo = user/preset" -Encoding ASCII
          $g = Get-GateText @{ Device = 'ROCm1' }
          $pl = $g.plan
          Assert-That ($null -eq $g.text -and @($pl.Args | Where-Object { $_ -eq '--standalone' }).Count -eq 1) "a config.ini under %$which%\llama.cpp with one isolated GPU: started with --standalone (the server reads no config file)"
          $g = Get-GateText @{ Device = 'ROCm1'; AllDevices = $true }
          $pl = $g.plan
          Assert-That ($null -eq $g.text -and @($pl.Args | Where-Object { $_ -eq '--standalone' }).Count -eq 0) "a config.ini under %$which% with -AllDevices: no --standalone (upstream behaviour)"
        }
      } finally { $env:PROGRAMDATA = $savedPd; $env:APPDATA = $savedAd; Remove-Item -LiteralPath $cfgRoot -Recurse -Force -ErrorAction SilentlyContinue }
      $savedHip = $env:HIP_PATH; $savedPath = $env:PATH
      try {
        $hipFake = Join-Path $work ('hipsdk-' + [guid]::NewGuid().ToString('N').Substring(0, 8)); New-Item -ItemType Directory (Join-Path $hipFake 'bin') | Out-Null
        Set-Content -LiteralPath (Join-Path $hipFake 'bin\hipblas.dll') -Value 'x'
        $env:HIP_PATH = $hipFake; $env:PATH = (Join-Path $env:TEMP 'cie-nonexistent-dir') + ';' + $env:PATH
        $cp = Get-CieChildPath (Join-Path $work 'llama-server.exe')
        Assert-That ($cp -notmatch 'cie-nonexistent-dir' -and @($cp -split ';') -contains (Join-Path $hipFake 'bin')) 'child PATH: no inherited PATH entry; HIP_PATH\bin with hipblas.dll is used (any folder: the installation is trusted)'
        Assert-That (($cp -split ';')[0] -eq $work -and $cp -match [regex]::Escape([Environment]::SystemDirectory)) 'child PATH starts with the server folder and has the system folder'
        $env:HIP_PATH = $env:TEMP
        Assert-That (@((Get-CieChildPath (Join-Path $work 'llama-server.exe')) -split ';') -notcontains (Join-Path $env:TEMP 'bin')) 'child PATH: a HIP_PATH whose bin holds no hipblas.dll is not used'
        Remove-Item -LiteralPath $hipFake -Recurse -Force
        $shared = Join-Path $env:TEMP ('cie-shared-' + [guid]::NewGuid().ToString('N')); New-Item -ItemType Directory $shared | Out-Null
        try {
          $threw = $null; try { $null = Get-CieChildPath (Join-Path $shared 'llama-server.exe') } catch { $threw = $_.Exception.Message }
          Assert-That ($null -eq $threw) 'a server folder under TEMP (other accounts may write there on this PC) is accepted: the installation is trusted, not checked'
        } finally { [System.IO.Directory]::Delete($shared, $true) }
        $threw = $null; try { $null = Get-CieChildPath 'C:\a;b\llama-server.exe' } catch { $threw = $_.Exception.Message }
        Assert-That ($threw -match 'contains a ";"') 'a server folder with ";" (would split PATH) is refused with that reason'
      } finally { $env:HIP_PATH = $savedHip; $env:PATH = $savedPath }
      $env:GGML_BACKEND_PATH = 'C:\nonexistent\backend.dll'
      try { $g = Get-GateText @{ Device = 'ROCm1' }; Assert-That ($null -ne $g.text -and $g.code -eq 2 -and $g.text -match 'GGML_BACKEND_PATH') 'GGML_BACKEND_PATH set: refused (exit 2) with one isolated GPU' } finally { Remove-Item Env:\GGML_BACKEND_PATH -ErrorAction SilentlyContinue }
      $env:LLAMA_ARG_CTX_SIZE = '4096'
      try { $g = Get-GateText @{ Device = 'ROCm1' }; Assert-That ($null -eq $g.text) 'an unrelated LLAMA_ARG_ variable (LLAMA_ARG_CTX_SIZE) does not block the launch' } finally { Remove-Item Env:\LLAMA_ARG_CTX_SIZE -ErrorAction SilentlyContinue }
      $g = Get-GateText @{ Device = 'ROCm2' }
      Assert-That ((@($g.dev.Env.Keys | Sort-Object) -join ',') -eq 'CUDA_VISIBLE_DEVICES,HIP_VISIBLE_DEVICES,LLAMA_STANDALONE_DEVICE_ID' -and $g.dev.Env['LLAMA_STANDALONE_DEVICE_ID'] -eq '0000:16:00.0') 'isolated child: the two visibility masks and the PCI identity of the chosen GPU from the probe (no config folder redirect)'
      $env:CIE_MOCK_LIST_NOID = '1'
      try { $g2 = Get-GateText @{ Device = 'ROCm1' }; Assert-That ($null -ne $g2.text -and $g2.code -eq 2 -and $g2.text -match 'PCI identity') 'a probe that reports no PCI identity: isolated launch refused (exit 2)' } finally { Remove-Item Env:\CIE_MOCK_LIST_NOID -ErrorAction SilentlyContinue }
      Assert-That ($null -eq $g.text -and $g.dev.Env['HIP_VISIBLE_DEVICES'] -eq '2' -and $g.dev.Env['CUDA_VISIBLE_DEVICES'] -eq '2') 'no mask in the parent: the child mask is the probe index itself (ROCm2 -> 2)'
      # model sources and router options: refused with one isolated GPU (the model comes only from -Model)
      foreach ($mo in @('-m other.gguf', '--model other.gguf', '--model=other.gguf', '--models-dir models', '--models-dir=models', '--models-preset p.ini', '--models-max 4', '--models-autoload', '--no-models-autoload', '--models-memory-margin 1', '-hf user/repo', '--hf-repo=user/repo', '-hfr user/repo', '-hff f.gguf', '--hf-file f.gguf', '-mu remote-model.gguf', '--model-url remote-model.gguf', '-dr user/model', '--docker-repo user/model', '--service-sock x.sock')) {
        $g = Get-GateText @{ Device = 'ROCm0'; ServerArgs = $mo }
        Assert-That ($null -ne $g.text -and $g.code -eq 2 -and $g.text -match 'model source or turns on the server') ("in-process: '" + $mo + "' with one isolated GPU is refused (exit 2)")
      }
      $g = Get-GateText @{ Device = 'ROCm0'; AllDevices = $true; ServerArgs = '--models-dir models' }
      Assert-That ($null -eq $g.text) '-AllDevices: a router option is the user''s explicit choice and passes'
      $g = Get-GateText @{ Device = 'ROCm1'; AllDevices = $true }; Assert-That ($null -eq $g.text -and $g.dev.Env.Count -eq 0) '-AllDevices with a device: no isolation'
    } finally { Remove-Item Env:\CIE_MOCK_LIST_DEVICES -ErrorAction SilentlyContinue }
    # scope: other GPU backends and RPC devices are refused in isolation mode (exit 2), allowed with -AllDevices
    foreach ($ld in @('ROCm0:A;Vulkan0:B', 'SYCL0:A;SYCL1:B', 'ROCm0:A;RPC0:host:50052', 'ROCm0:A;MTL0:M', 'ROCm0:A;OpenCL0:O')) {
      $env:CIE_MOCK_LIST_DEVICES = $ld
      try {
        $g = Get-GateText; Assert-That ($null -ne $g.text -and $g.code -eq 2 -and $g.text -match 'isolates one HIP or CUDA GPU') ("list '" + $ld + "', no device: exit 2, scope message")
        $g = Get-GateText @{ Device = 'ROCm0' }; Assert-That ($null -ne $g.text -and $g.code -eq 2 -and $g.text -match 'use -AllDevices or start llama-server yourself') ("list '" + $ld + "', -Device ROCm0: exit 2")
        $first = ($ld -split ':')[0]; $g = Get-GateText @{ AllDevices = $true; Device = $first }; Assert-That ($null -eq $g.text) ("list '" + $ld + "', -AllDevices -Device " + $first + ": allowed")
      } finally { Remove-Item Env:\CIE_MOCK_LIST_DEVICES -ErrorAction SilentlyContinue }
    }
    $env:CIE_MOCK_LIST_DEVICES = 'ROCm0:A;ZenDNN:Zen;OpenVINO:CPU;KleidiAI:x'
    try { $g = Get-GateText; Assert-That ($null -eq $g.text -and $g.dev.ChildDevice -eq 'ROCm0' -and $g.dev.Env['HIP_VISIBLE_DEVICES'] -eq '0') 'ROCm0 + ZenDNN/OpenVINO/KleidiAI: not GPUs, starts' } finally { Remove-Item Env:\CIE_MOCK_LIST_DEVICES -ErrorAction SilentlyContinue }
    $env:CIE_MOCK_LIST_DEVICES = 'CUDA0:A;CUDA1:B'
    try { $g = Get-GateText @{ Device = 'CUDA1' }; Assert-That ($null -eq $g.text -and $g.dev.ChildDevice -eq 'CUDA0' -and $g.dev.Env['CUDA_VISIBLE_DEVICES'] -eq '1' -and $g.dev.Env['HIP_VISIBLE_DEVICES'] -eq '1') 'CUDA1: both variables = 1, server -dev CUDA0' } finally { Remove-Item Env:\CIE_MOCK_LIST_DEVICES -ErrorAction SilentlyContinue }
    # a loader failure of the probe (missing DLL) is an internal error, exit 3, not "name a device"
    foreach ($ec in @('-1073741515')) {
      $env:CIE_MOCK_LIST_EXIT = $ec; $env:CIE_MOCK_LIST_GARBAGE = '1'
      try {
        $g = Get-GateText; Assert-That ($g.code -eq 3 -and $g.text -match 'a DLL was not found' -and $g.text -match 'doctor' -and $g.text -match 'HIP_PATH' -and $g.text -match '0xC0000135' -and $g.text -notmatch 'name a device') 'probe exit -1073741515 (0xC0000135): exit 3, missing-DLL message with the hex code'
        $g = Get-GateText @{ Device = 'ROCm1' }; Assert-That ($g.code -eq 3) 'the same with -Device: exit 3'
      } finally { Remove-Item Env:\CIE_MOCK_LIST_EXIT -ErrorAction SilentlyContinue; Remove-Item Env:\CIE_MOCK_LIST_GARBAGE -ErrorAction SilentlyContinue }
      break
    }
    $env:CIE_MOCK_LIST_EXIT = '-1073741701'
    try { $g = Get-GateText; Assert-That ($g.code -eq 3 -and $g.text -match '0xC000007B') 'probe exit 0xC000007B: exit 3' } finally { Remove-Item Env:\CIE_MOCK_LIST_EXIT -ErrorAction SilentlyContinue }
    $env:CIE_MOCK_LIST_EXIT = '7'
    try { $g = Get-GateText; Assert-That ($g.code -eq 2 -and $g.text -match 'exited with code 7') 'an ordinary non-zero probe exit stays exit 2' } finally { Remove-Item Env:\CIE_MOCK_LIST_EXIT -ErrorAction SilentlyContinue }
    # a probe that hangs: killed with its whole tree after the timeout, nothing survives, no launch
    $env:CIE_MOCK_LIST_HANG = '1'; $env:CIE_TEST_PROBE_TIMEOUT_SEC = '4'
    try {
      Remove-Item -LiteralPath (Join-Path $work 'probe-pid.txt') -ErrorAction SilentlyContinue
      Set-FakeAdapters 1
      $sw = [Diagnostics.Stopwatch]::StartNew(); $g = Get-GateText; $sw.Stop()
      Assert-That ($null -ne $g.text -and $g.text -match 'did not finish in time' -and $g.code -eq 2) ('a hanging probe is refused (exit 2) and says so (' + [int]$sw.Elapsed.TotalSeconds + ' s)')
      $hp = 0; if (Test-Path (Join-Path $work 'probe-pid.txt')) { $hp = [int](Get-Content (Join-Path $work 'probe-pid.txt')) }
      Assert-That ($hp -gt 0) 'the hanging mock really ran'
      Assert-That ($hp -gt 0 -and $null -eq (Get-Process -Id $hp -ErrorAction SilentlyContinue)) 'no mock process survives the timed-out probe'
      $left = @(Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match 'mock-server-main' -and $_.CommandLine -match '--list-devices' })
      Assert-Eq $left.Count 0 'no powershell with the mock and --list-devices is left running'
    } finally { Remove-Item Env:\CIE_MOCK_LIST_HANG -ErrorAction SilentlyContinue; Remove-Item Env:\CIE_TEST_PROBE_TIMEOUT_SEC -ErrorAction SilentlyContinue }
    # BLAS / CPU devices are not GPUs
    $env:CIE_MOCK_LIST_DEVICES = 'ROCm0:Mock GPU A;BLAS:OpenBLAS;CPU:Ryzen'
    try {
      $g = Get-GateText; Assert-That ($null -eq $g.text -and $g.dev.ChildDevice -eq 'ROCm0' -and $g.dev.Env['HIP_VISIBLE_DEVICES'] -eq '0') 'probe lists ROCm0 + BLAS + CPU, no device: the one GPU is chosen and isolated'
      $g = Get-GateText @{ Device = 'BLAS' }; Assert-That ($null -eq $g.text -and $g.dev.Env.Count -eq 0) 'a reported non-GPU name is accepted as a device name, no isolation needed'
      $env:CIE_MOCK_LIST_DEVICES = 'ROCm0:A;ROCm1:B;BLAS:OpenBLAS'
      $g = Get-GateText; Assert-That ($null -ne $g.text) 'probe lists two GPUs + BLAS: refused'
      $g = Get-GateText @{ Device = 'ROCm9' }; Assert-That ($g.text -match 'not one that llama-server reports') 'a named device that the probe did not report is refused'
      $g = Get-GateText @{ ServerArgs = '--alias -dev --log-disable' }; Assert-That ($null -ne $g.text -and $g.text -match 'log-disable') 'reviewer example 1 (probe): refused, the selector value is a flag'
      $g = Get-GateText @{ ServerArgs = '-dev ROCm0 --device ROCm0,ROCm1' }; Assert-That ($g.text -match 'device selectors') 'reviewer example 2 (probe): refused'
      $g = Get-GateText @{ ServerArgs = '-dev ROCm1' }
      Assert-That ($null -eq $g.text -and @($g.plan.Args | Where-Object { $_ -eq '-dev' }).Count -eq 1 -and $g.dev.Env['HIP_VISIBLE_DEVICES'] -eq '1') 'a valid -dev in -ServerArgs: moved out, isolated, passed on exactly once'
    } finally { Remove-Item Env:\CIE_MOCK_LIST_DEVICES -ErrorAction SilentlyContinue }
  } finally { Set-Item -Path Function:\Get-CieAdapters -Value $origAdapters }
  # a model path or -ServerArgs value with a cmd metacharacter is refused before anything starts
  Remove-Item -LiteralPath (Join-Path $work 'args.txt'), (Join-Path $work 'pid.txt') -ErrorAction SilentlyContinue
  foreach ($bad in @(@('-Model', '"C:\a&b.gguf"'), @('-Model', '"C:\a^b.gguf"'), @('-ServerArgs', '"--alias a|b"'), @('-ServerArgs', '"--alias a>b"'), @('-Model', '"C:\%PATH%.gguf"'))) {
    $ca = @('run', '-Server', ('"' + $stub + '"'), '-VramBudgetMiB', '10240', '-CacheMiB', '2048', '-Device', 'ROCm1', '-Port', ($port + 14), '-LogDir', ('"' + (Join-Path $work 'meta') + '"'))
    if ($bad[0] -ne '-Model') { $ca += @('-Model', 'x.gguf') }
    $ca += $bad
    $r = Invoke-CieChild $ca
    Assert-That ($r.code -eq 2 -and $r.text -match 'cmd.exe would interpret') ('cmd metacharacter in ' + $bad[0] + ' ' + $bad[1] + ': exit 2')
    Assert-That (-not (Test-Path (Join-Path $work 'args.txt')) -and -not (Test-Path (Join-Path $work 'pid.txt')) -and -not (Test-Path (Join-Path $work 'meta'))) ('cmd metacharacter in ' + $bad[0] + ': nothing started')
  }
  # placement options with one chosen GPU: refused, nothing started (through the real stub)
  Remove-Item -LiteralPath (Join-Path $work 'args.txt'), (Join-Path $work 'pid.txt') -ErrorAction SilentlyContinue
  foreach ($po in @('"-devd ROCm1"', '"--override-tensor=x=ROCm1"', '"--rpc rpc-host-a:50052"', '"-m other.gguf"', '"--models-dir models"', '"--models-preset p.ini"')) {
    $r = Invoke-CieChild @('run', '-Model', 'x.gguf', '-Server', ('"' + $stub + '"'), '-VramBudgetMiB', '10240', '-CacheMiB', '2048', '-Device', 'ROCm0', '-ServerArgs', $po, '-Port', ($port + 16), '-LogDir', ('"' + (Join-Path $work 'plc') + '"'))
    Assert-That ($r.code -eq 2 -and $r.text -match 'places something on a device|model source or turns on the server') ('placement / model-source option ' + $po + ': exit 2')
    Assert-That (-not (Test-Path (Join-Path $work 'args.txt')) -and -not (Test-Path (Join-Path $work 'pid.txt')) -and -not (Test-Path (Join-Path $work 'plc'))) ('placement option ' + $po + ': the mock never started as a model server')
  }
  # one GPU through the real probe: the mock lists ROCm0 and BLAS; a real launch starts with HIP_VISIBLE_DEVICES=0 and -dev ROCm0
  Remove-Item -LiteralPath (Join-Path $work 'args.txt') -ErrorAction SilentlyContinue
  $env:CIE_TEST_FAKE_OWN_MIB = '5000'; $env:CIE_MOCK_LIST_DEVICES = 'ROCm0:Mock GPU A;BLAS:OpenBLAS'
  try { $r = Invoke-CieChild @('run', '-Model', 'x.gguf', '-Server', ('"' + $stub + '"'), '-VramBudgetMiB', '10240', '-CacheMiB', '2048', '-Port', ($port + 15), '-LogDir', ('"' + (Join-Path $work 's15') + '"'), '-StartTimeoutSec', '60', '-MaxRunSec', '3') } finally { Remove-Item Env:\CIE_MOCK_LIST_DEVICES -ErrorAction SilentlyContinue; Remove-Item Env:\CIE_TEST_FAKE_OWN_MIB -ErrorAction SilentlyContinue }
  Assert-That ($r.done -and $r.code -eq 0 -and (Test-Path (Join-Path $work 'args.txt'))) '0b2: ROCm0 + BLAS, no device: the mock was started as a model server'
  Assert-That ((Get-Content (Join-Path $work 'args.txt') -Raw) -match '-dev ROCm0' -and (Get-Content (Join-Path $work 'env.txt') -Raw) -match 'HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0') '0b2: it got -dev ROCm0 and exactly one visible GPU'
  Assert-That ($r.text -match 'devices: ROCm0 is the only GPU the server can see') '0b2: the run output reports the child environment'
  $launch = @(Get-Content (Join-Path $work 's15\decisions.jsonl') | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.event -eq 'launch' })
  Assert-That ($launch.Count -eq 1 -and $launch[0].child_env.HIP_VISIBLE_DEVICES -eq '0' -and $launch[0].child_env.CUDA_VISIBLE_DEVICES -eq '0' -and $launch[0].dev -eq 'ROCm0') '0b2: decisions.jsonl records the launch event (fields read by name)'
  Remove-Item -LiteralPath (Join-Path $work 'args.txt') -ErrorAction SilentlyContinue
  # 0c: plain runs that are allowed do start the mock as a model server (args.txt is written only by that start, not by --list-devices)
  $env:CIE_TEST_FAKE_OWN_MIB = '5000'
  $k = 20
  foreach ($case in @(
      @{ n = 'plain run -Device ROCm1'; a = @('-Device', 'ROCm1'); want = '-dev ROCm0 --standalone'; wantEnv = 'HIP_VISIBLE_DEVICES=1 CUDA_VISIBLE_DEVICES=1' },
      @{ n = 'plain run -ServerArgs "-dev ROCm1"'; a = @('-ServerArgs', '"-dev ROCm1"'); want = '-dev ROCm0 --standalone'; wantEnv = 'HIP_VISIBLE_DEVICES=1 CUDA_VISIBLE_DEVICES=1' },
      @{ n = 'plain run -Device ROCm0'; a = @('-Device', 'ROCm0'); want = '-dev ROCm0 --standalone'; wantEnv = 'HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0' },
      @{ n = 'plain run -Device "ROCm0,ROCm1" -AllDevices'; a = @('-Device', '"ROCm0,ROCm1"', '-AllDevices'); want = '-dev ROCm0,ROCm1'; wantEnv = ('HIP_VISIBLE_DEVICES=' + $env:HIP_VISIBLE_DEVICES + ' CUDA_VISIBLE_DEVICES=' + $env:CUDA_VISIBLE_DEVICES) })) {
    Remove-Item -LiteralPath (Join-Path $work 'args.txt') -ErrorAction SilentlyContinue
    $r = Invoke-CieChild (@('run', '-Model', 'x.gguf', '-Server', ('"' + $stub + '"'), '-VramBudgetMiB', '10240', '-CacheMiB', '2048', '-Port', ($port + $k), '-LogDir', ('"' + (Join-Path $work ('s' + $k)) + '"'), '-StartTimeoutSec', '60', '-MaxRunSec', '3') + $case.a)
    $k++
    Assert-That ($r.done -and $r.code -eq 0) ('0c: ' + $case.n + ': exit code 0')
    Assert-That ((Test-Path (Join-Path $work 'args.txt')) -and ((Get-Content (Join-Path $work 'args.txt') -Raw) -match [regex]::Escape($case.want))) ('0c: ' + $case.n + ': the mock was started as a model server with ' + $case.want)
    Assert-That ((Test-Path (Join-Path $work 'env.txt')) -and ((Get-Content (Join-Path $work 'env.txt') -Raw) -match [regex]::Escape($case.wantEnv))) ('0c: ' + $case.n + ': the child environment has ' + $case.wantEnv)
    Assert-That ($null -eq (Get-Process -Id ([int](Get-Content (Join-Path $work 'pid.txt'))) -ErrorAction SilentlyContinue)) ('0c: ' + $case.n + ': the mock is gone afterwards')
  }
  Assert-That (-not ((Get-Content (Join-Path $work 'args.txt') -Raw) -match '--standalone')) '0c: -AllDevices: the server is started without --standalone (upstream behaviour)'
  # 0d: an isolated server that reports itself as a router after start is stopped (second check after --standalone)
  Remove-Item -LiteralPath (Join-Path $work 'args.txt') -ErrorAction SilentlyContinue
  $env:CIE_MOCK_PROPS_ROLE = 'router'
  try {
    $r = Invoke-CieChild @('run', '-Model', 'x.gguf', '-Server', ('"' + $stub + '"'), '-VramBudgetMiB', '10240', '-CacheMiB', '2048', '-Port', ($port + $k), '-LogDir', ('"' + (Join-Path $work ('s' + $k)) + '"'), '-StartTimeoutSec', '60', '-MaxRunSec', '3', '-Device', 'ROCm1')
    $k++
    Assert-That ($r.done -and $r.code -eq 3 -and $r.text -match 'not a single model instance') '0d: a server answering /props with role router: stopped, exit 3'
    Assert-That ($null -eq (Get-Process -Id ([int](Get-Content (Join-Path $work 'pid.txt'))) -ErrorAction SilentlyContinue)) '0d: the mock is gone afterwards'
  } finally { Remove-Item Env:\CIE_MOCK_PROPS_ROLE -ErrorAction SilentlyContinue }
  # 0e: an API key (the launcher's own requests carry none) and a ! (cmd.exe delayed expansion) are refused before any model server starts
  foreach ($case in @(
      @{ n = '--api-key in -ServerArgs'; a = @('-ServerArgs', '"--api-key secret"'); env = @{} },
      @{ n = 'LLAMA_API_KEY in the environment'; a = @(); env = @{ LLAMA_API_KEY = 'secret' } },
      @{ n = 'a ! in the model path'; a = @(); env = @{}; model = 'x!CIE_MODEL!.gguf' },
      @{ n = 'GGML_BACKEND_PATH with -AllDevices (plain run)'; a = @('-AllDevices'); env = @{ GGML_BACKEND_PATH = 'C:\nonexistent\backend.dll' } },
      @{ n = 'an invalid -AdapterLuid (checked before the start, not after)'; a = @('-AdapterLuid', 'zz-not-hex'); env = @{} })) {
    Remove-Item -LiteralPath (Join-Path $work 'args.txt') -ErrorAction SilentlyContinue
    foreach ($k2 in $case.env.Keys) { Set-Item -Path "Env:\$k2" -Value $case.env[$k2] }
    try {
      $mdlArg = $(if ($case.ContainsKey('model')) { $case['model'] } else { 'x.gguf' })
      $r = Invoke-CieChild (@('run', '-Model', $mdlArg, '-Server', ('"' + $stub + '"'), '-VramBudgetMiB', '10240', '-CacheMiB', '2048', '-Port', ($port + $k), '-LogDir', ('"' + (Join-Path $work ('s' + $k)) + '"'), '-StartTimeoutSec', '60', '-MaxRunSec', '3', '-Device', 'ROCm1') + $case.a)
      $k++
      Assert-That ($r.done -and $r.code -eq 2 -and -not (Test-Path (Join-Path $work 'args.txt'))) ('0e: ' + $case.n + ': refused (exit 2), no model server started')
    } finally { foreach ($k2 in $case.env.Keys) { Remove-Item -Path "Env:\$k2" -ErrorAction SilentlyContinue } }
  }
  Remove-Item Env:\CIE_TEST_FAKE_OWN_MIB -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $work 'args.txt') -ErrorAction SilentlyContinue
  # A: no GPU counters for the stub's pids -> a clear error, exit 3, and the process it started is gone
  $r = Invoke-CieChild @('run', '-Model', 'x.gguf', '-Server', ('"' + $stub + '"'), '-VramBudgetMiB', '10240', '-Auto', '-Device', 'ROCm1', '-Port', $port, '-LogDir', ('"' + (Join-Path $work 'a') + '"'), '-StartTimeoutSec', '60')
  Assert-That $r.done 'A: finished'
  Assert-Eq $r.code 3 'A: exit code 3'
  Assert-That ($r.text -match 'no GPU memory counter') 'A: says no GPU memory counter was found'
  $mockPid = [int](Get-Content (Join-Path $work 'pid.txt'))
  Assert-That ($null -eq (Get-Process -Id $mockPid -ErrorAction SilentlyContinue)) 'A: the server process is already gone when cie.ps1 returns (no grace period needed)'
  Assert-That ($r.text -match 'exited \(code' -and $r.text -match 'after the stop request') 'A: the exit is reported in the log'
  Assert-That ((Get-Content (Join-Path $work 'a\decisions.jsonl') -Raw) -match '"event":"stop"') 'A: a stop event is in decisions.jsonl'
  $args1 = Get-Content (Join-Path $work 'args.txt') -Raw; $tok = (Get-Content (Join-Path $work 'tok.txt') -Raw).Trim()
  Assert-Eq $tok.Length 48 'A: the child received a 48-char token in its environment'
  Assert-That ($args1 -notmatch [regex]::Escape($tok)) 'A: the token is not on the command line'
  Assert-That ($args1 -notmatch 'cache-ram') 'A: --cache-ram is not passed by default'
  Assert-That ($args1 -match '--endpoint-moe-cache' -and $args1 -match '--cpu-moe' -and $args1 -match '--moe-cache-max-mib 9472' -and $args1 -match '--host 127.0.0.1') 'A: the child got the endpoint flags'
  # B: a server that exits at start
  $r = Invoke-CieChild @('run', '-Model', 'x.gguf', '-Server', ('"' + (Join-Path $work 'exit7.cmd') + '"'), '-VramBudgetMiB', '10240', '-Auto', '-Device', 'ROCm1', '-Port', ($port + 1), '-LogDir', ('"' + (Join-Path $work 'b') + '"'), '-StartTimeoutSec', '60')
  Assert-Eq $r.code 2 'B: a server that exits at start never gets past the device probe: exit code 2'
  Assert-That ($r.text -match 'exited with code 7' -and $r.text -match 'Nothing was started') 'B: reports the exit code of the probe'
  # C: constants instead of the WDDM counters: the whole path runs, token authorises the POSTs, the loop ends at the ceiling
  $env:CIE_TEST_FAKE_OWN_MIB = '5000'
  $r = Invoke-CieChild @('run', '-Model', 'x.gguf', '-Server', ('"' + $stub + '"'), '-VramBudgetMiB', '10240', '-Auto', '-Device', 'ROCm1', '-Port', ($port + 2), '-LogDir', ('"' + (Join-Path $work 'c') + '"'), '-StartTimeoutSec', '60', '-MaxRunSec', '3')
  Assert-Eq $r.code 0 'C: exit code 0'
  $chosen = 0; if ($r.text -match 'chosen expert cache: ([\d,]+) MiB') { $chosen = [int]($Matches[1] -replace ',', '') }
  Assert-That ($chosen -gt 3500 -and $chosen -le 4472) ('C: grew from 1024 to fit the budget (fixed 5000 + cache <= 9472), token accepted by the server: ' + $chosen + ' MiB')
  Assert-That (Test-Path (Join-Path $work 'c\decisions.jsonl')) 'C: decisions.jsonl written'
  Assert-That ($null -eq (Get-Process -Id ([int](Get-Content (Join-Path $work 'pid.txt'))) -ErrorAction SilentlyContinue)) 'C: the server is gone when cie.ps1 returns after -MaxRunSec'
  # D: -Detach leaves the server running, exits at once, and does not hang a caller that reads its output pipe
  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = 'powershell.exe'
  $psi.Arguments = '-NoProfile -ExecutionPolicy Bypass -File "' + $cie + '" run -Model x.gguf -Server "' + $stub + '" -VramBudgetMiB 10240 -Auto -Device ROCm1 -Port ' + ($port + 3) + ' -LogDir "' + (Join-Path $work 'd') + '" -StartTimeoutSec 60 -Detach -HostWsCapGiB 2 -CacheRamMiB 0 -TestHooks'
  $psi.UseShellExecute = $false; $psi.RedirectStandardOutput = $true; $psi.CreateNoWindow = $true
  $pr = [System.Diagnostics.Process]::Start($psi)
  $readTask = $pr.StandardOutput.ReadToEndAsync()
  $exited = $pr.WaitForExit(120000)
  $eof = $readTask.Wait(15000)
  $txt = if ($eof) { $readTask.Result } else { '' }
  Assert-That $exited 'D: -Detach returned'
  Assert-That $eof 'D: a caller reading the output pipe sees EOF (the detached server does not inherit the pipe)'
  Assert-That (Test-Path (Join-Path $work 'd\token.txt')) 'D: token.txt written'
  $dpid = [int](Get-Content (Join-Path $work 'pid.txt'))
  Assert-That ((Get-Content (Join-Path $work 'args.txt') -Raw) -match '--cache-ram 0') 'D: -CacheRamMiB 0 reached the server as --cache-ram 0'
  Assert-That ($txt -match 'working-set cap 2\.0 GiB on pid \d+: OK min=268435456 max=2147483648') 'D: the working-set cap is applied and logged'
  $capNow = Get-CieWorkingSetCap $dpid
  Assert-That ($capNow -match 'max=2147483648 flags=0x([0-9a-f]+)' -and ([Convert]::ToInt32($Matches[1], 16) -band 4) -eq 4) ('D: read back from the OS: hard maximum 2 GiB enabled (' + $capNow + ')')
  Assert-That ($null -ne (Get-Process -Id $dpid -ErrorAction SilentlyContinue)) 'D: the detached server is still running'
  foreach ($q in @($dpid)) { Get-Process -Id $q -ErrorAction SilentlyContinue | Stop-Process -Force }   # cleanup of our own test process
  if (-not $eof) { try { $pr.Kill() } catch { } }
} finally {
  Remove-Item Env:\CIE_TEST_FAKE_OWN_MIB -ErrorAction SilentlyContinue
  Remove-Item Env:\CIE_MOCK_OUT -ErrorAction SilentlyContinue
  Start-Sleep -Milliseconds 500
  Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host ''
# the launcher config folders made by the gate calls of this run (unique names; deleted without a prompt)
Write-Host ('{0} passed, {1} failed' -f $script:pass, $script:fail)
exit $(if ($script:fail -gt 0) { 1 } else { 0 })
