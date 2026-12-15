# cie.ps1 - automatic memory configuration and elastic control for a CIE llama-server (Windows PowerShell 5.1, no admin).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\cie\cie.ps1 doctor [-Model <gguf>] [-Server <llama-server.exe>]
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\cie\cie.ps1 run -Model <gguf> -VramBudgetMiB 12288 -Auto [-Elastic] [-DryRun]
#
# The closed loop: start with a small expert cache, MEASURE the server process's dedicated VRAM while a warm-up exercises the
# peak, then grow the cache with POST /moe-cache by (budget - measured peak - margin), warm up and measure again, and shrink
# if the measurement is over budget. The budget is a measured, sampled target. It is NOT an enforced limit: the driver and
# other processes can still change what the GPU holds. See docs/cie/auto-config.md.
#
# Device rule: a llama-server started on a machine with more than one visible GPU gets exactly ONE GPU, and that GPU is the only one it can
# see: the child environment has HIP_VISIBLE_DEVICES/CUDA_VISIBLE_DEVICES = the physical GPU and the server gets -dev ROCm0. Without
# -Device the complete "llama-server --list-devices" must show exactly one GPU; with -Device that name must be in it; a probe that fails,
# hangs or prints anything else refuses the launch (exit 2, nothing started). -AllDevices (plain run only) opts in to several GPUs.
# Device selectors in -ServerArgs are moved out and replaced. The CIE_TEST_* variables act only with the hidden -TestHooks switch.
# See docs/cie/auto-config.md.
#
# Raw llama-server arguments go in -ServerArgs "..." (one string). PowerShell 5.1 does not support a "--" separator for scripts.
[CmdletBinding()]
param(
  [Parameter(Position = 0)][ValidateSet('help', 'doctor', 'run')][string]$Action = 'help',
  [string]$Model = '',
  [string]$Server = '',
  [int]$VramBudgetMiB = 0,
  [int]$Context = 8192,
  [int]$Port = 8080,
  [switch]$Auto,
  [switch]$Elastic,
  [switch]$DryRun,
  [string]$Device = '',
  [switch]$AllDevices,
  [int]$UBatch = 0,
  [int]$Parallel = 1,
  [switch]$Mtp,
  [string]$ServerArgs = '',
  [int]$CacheMiB = 0,
  [int]$InitialCacheMiB = 1024,
  [int]$CacheMaxMiB = 0,
  [int]$MarginMiB = 768,
  [int]$MinGrowMiB = 128,
  [int]$MaxIterations = 6,
  [int]$WarmupDecode = 48,
  [string]$AdapterLuid = '',
  [int]$StartTimeoutSec = 900,
  [string]$LogDir = '',
  [switch]$Detach,
  [ValidateSet('stop', 'leave')][string]$OnExit = 'stop',
  [string]$StopFile = '',
  [int]$LowWaterMiB = 1024,
  [int]$HighWaterMiB = 3072,
  [int]$DwellSec = 30,
  [int]$MinIntervalSec = 30,
  [int]$ShrinkIntervalSec = 5,
  [int]$MaxStepMiB = 2048,
  [int]$ShrinkPadMiB = 256,
  [int]$ElasticMinGrowMiB = 256,
  [int]$PollSec = 1,
  [int]$MaxGrowsPerHour = 20,
  [double]$HostWsCapGiB = 0,
  [int]$CacheRamMiB = -1,
  [int]$MaxRunSec = 0,
  [switch]$NoMain,
  [switch]$TestHooks,   # hidden: lets the CIE_TEST_* environment hooks of tools/cie/tests act; without it they are ignored
  [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)

Set-StrictMode -Version 2
$script:CieTestHooks = [bool]$TestHooks
$ErrorActionPreference = 'Stop'

# ---------------------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------------------

function ConvertTo-CieArgString {
  # joins arguments for a process command line (CommandLineToArgvW rules); PS 5.1 Start-Process does not quote for us
  param([string[]]$Items)
  $out = New-Object System.Collections.Generic.List[string]
  foreach ($a in $Items) {
    if ($a -eq '') { $out.Add('""'); continue }
    if ($a -notmatch '[\s"]') { $out.Add($a); continue }
    $q = $a -replace '(\\*)"', '$1$1\"'
    $q = $q -replace '(\\+)$', '$1$1'
    $out.Add('"' + $q + '"')
  }
  return ($out -join ' ')
}

function Split-CieArgString {
  # splits "-ub 2048 --spec-type draft-mtp" into tokens; double quotes group
  param([string]$Text)
  $tokens = New-Object System.Collections.Generic.List[string]
  if ([string]::IsNullOrWhiteSpace($Text)) { return @() }
  $m = [regex]::Matches($Text, '"([^"]*)"|(\S+)')
  foreach ($x in $m) {
    if ($x.Groups[1].Success) { $tokens.Add($x.Groups[1].Value) } else { $tokens.Add($x.Groups[2].Value) }
  }
  return $tokens.ToArray()
}

function Get-CieArgValue {
  param([string[]]$Tokens, [string[]]$Names)
  for ($i = 0; $i -lt $Tokens.Count; $i++) {
    if ($Names -contains $Tokens[$i] -and ($i + 1) -lt $Tokens.Count) { return $Tokens[$i + 1] }
  }
  return $null
}

function Get-CieDeviceSelectors {
  # Pulls every device selector out of the raw server arguments: "-dev X", "--device X", "-dev=X", "--device=X". Returns the remaining tokens
  # and the selector values (an empty string for a selector without a value). cie.ps1 passes the one validated selector itself.
  param([string[]]$Tokens)
  $rest = New-Object System.Collections.Generic.List[string]
  $vals = New-Object System.Collections.Generic.List[string]
  for ($i = 0; $i -lt $Tokens.Count; $i++) {
    $t = $Tokens[$i]
    if ($t -eq '-dev' -or $t -eq '--device') {
      if (($i + 1) -lt $Tokens.Count) { $vals.Add($Tokens[$i + 1]); $i++ } else { $vals.Add('') }
    } elseif ($t -match '^(?:-dev|--device)=(.*)$') { $vals.Add($Matches[1]) }
    else { $rest.Add($t) }
  }
  return @{ Rest = $rest.ToArray(); Values = $vals.ToArray() }
}

function Test-CieArgPresent {
  param([string[]]$Tokens, [string[]]$Names)
  foreach ($t in $Tokens) { if ($Names -contains $t) { return $true } }
  return $false
}

function New-CieToken {
  $b = New-Object byte[] 24
  $r = [System.Security.Cryptography.RandomNumberGenerator]::Create()
  $r.GetBytes($b)
  $r.Dispose()
  return (($b | ForEach-Object { $_.ToString('x2') }) -join '')
}

function ConvertTo-CieLuidKey {
  # "0x00000000_0x000115B4" parts, or "0x115b4" / "115b4" -> lower-case hex of the 64-bit value without leading zeros
  param([string]$Text)
  if ($Text -match 'luid_0x([0-9a-fA-F]{8})_0x([0-9a-fA-F]{8})') {
    $v = ([Convert]::ToInt64($Matches[1], 16) -shl 32) -bor [Convert]::ToInt64($Matches[2], 16)
    return $v.ToString('x')
  }
  $t = ($Text -replace '^0x', '').Trim()
  if ($t -notmatch '^[0-9a-fA-F]{1,16}$') { throw "not a LUID: '$Text' (expected hex such as 0x14837)" }
  return ([Convert]::ToInt64($t, 16)).ToString('x')
}

# ---------------------------------------------------------------------------------------------------------------------
# GPU readers (WDDM performance counters and the DirectX registry key). Everything below is SAMPLED, not enforced.
# ---------------------------------------------------------------------------------------------------------------------

function Get-CieAdapters {
  # adapters that have a counter instance now, with the dedicated size from HKLM\SOFTWARE\Microsoft\DirectX (matched by LUID)
  $reg = @{}
  try {
    foreach ($k in Get-ChildItem 'HKLM:\SOFTWARE\Microsoft\DirectX' -ErrorAction Stop) {
      $p = Get-ItemProperty $k.PSPath -ErrorAction SilentlyContinue
      if ($null -eq $p -or -not ($p.PSObject.Properties.Name -contains 'Description')) { continue }
      if (-not ($p.PSObject.Properties.Name -contains 'AdapterLuid')) { continue }
      $luid = [int64]$p.AdapterLuid
      if ($luid -eq 0) { continue }
      $ded = 0.0
      if ($p.PSObject.Properties.Name -contains 'DedicatedVideoMemory') { $ded = [double]$p.DedicatedVideoMemory }
      $reg[$luid.ToString('x')] = @{ name = [string]$p.Description; dedicated_bytes = $ded; vendor = ('{0:x4}' -f [int]$p.VendorId) }
    }
  } catch { }
  $list = @()
  $cat = New-Object System.Diagnostics.PerformanceCounterCategory('GPU Adapter Memory')
  foreach ($inst in $cat.GetInstanceNames()) {
    $key = ConvertTo-CieLuidKey $inst
    $used = 0.0
    try {
      $pc = New-Object System.Diagnostics.PerformanceCounter('GPU Adapter Memory', 'Dedicated Usage', $inst, $true)
      $used = [double]$pc.NextValue()
      $pc.Dispose()
    } catch { }
    $name = '(unknown adapter)'; $tot = 0.0; $vendor = ''
    if ($reg.ContainsKey($key)) { $name = $reg[$key].name; $tot = $reg[$key].dedicated_bytes; $vendor = $reg[$key].vendor }
    $list += [pscustomobject]@{ luid = $key; instance = $inst; name = $name; vendor = $vendor; total_mib = [math]::Round($tot / 1MB, 0); used_mib = [math]::Round($used / 1MB, 0) }
  }
  return $list
}

$script:CieProcCounters = @{}
$script:CieProcInstanceStamp = [datetime]::MinValue

function Read-CieOwnVram {
  # dedicated VRAM of the given PIDs per adapter LUID, MiB. Instance names are re-listed at most every 3 s (listing is slow),
  # the counter reads themselves take a few milliseconds.
  param([int[]]$Pids, [switch]$ForceRelist)
  if ($ForceRelist -or ((Get-Date) - $script:CieProcInstanceStamp).TotalSeconds -gt 3) {
    $cat = New-Object System.Diagnostics.PerformanceCounterCategory('GPU Process Memory')
    $names = $cat.GetInstanceNames()
    $script:CieProcInstanceStamp = Get-Date
    foreach ($n in $names) {
      if ($script:CieProcCounters.ContainsKey($n)) { continue }
      if ($n -notmatch '^pid_(\d+)_') { continue }
      if ($Pids -notcontains [int]$Matches[1]) { continue }
      try { $script:CieProcCounters[$n] = New-Object System.Diagnostics.PerformanceCounter('GPU Process Memory', 'Dedicated Usage', $n, $true) } catch { }
    }
  }
  $by = @{}; $total = 0.0
  foreach ($n in @($script:CieProcCounters.Keys)) {
    if ($n -notmatch '^pid_(\d+)_') { continue }
    if ($Pids -notcontains [int]$Matches[1]) { continue }
    try { $v = [double]$script:CieProcCounters[$n].NextValue() } catch { $script:CieProcCounters.Remove($n); continue }
    $key = ConvertTo-CieLuidKey $n
    if (-not $by.ContainsKey($key)) { $by[$key] = 0.0 }
    $by[$key] += $v / 1MB
    $total += $v / 1MB
  }
  return @{ total = $total; byLuid = $by }
}

function Read-CieAdapter {
  # adapter-wide dedicated usage from two WDDM sources, both SAMPLED: the adapter counter and the sum of every process's counter
  # on that LUID. The larger one is used (the smaller free VRAM wins), as a controller should be pessimistic about headroom.
  param([string]$LuidKey)
  $total = 0.0; $name = '(unknown adapter)'
  foreach ($a in (Get-CieAdapters)) { if ($a.luid -eq $LuidKey) { $total = [double]$a.total_mib; $name = $a.name } }
  if ($total -le 0) { return $null }
  $ad = 0.0; $procSum = 0.0
  try {
    $col = (New-Object System.Diagnostics.PerformanceCounterCategory('GPU Adapter Memory')).ReadCategory()['Dedicated Usage']
    foreach ($d in $col.Values) { if ((ConvertTo-CieLuidKey $d.InstanceName) -eq $LuidKey) { $ad += $d.RawValue / 1MB } }
  } catch { }
  try {
    $col = (New-Object System.Diagnostics.PerformanceCounterCategory('GPU Process Memory')).ReadCategory()['Dedicated Usage']
    foreach ($d in $col.Values) { if ($d.InstanceName -match '^pid_\d+_' -and (ConvertTo-CieLuidKey $d.InstanceName) -eq $LuidKey) { $procSum += $d.RawValue / 1MB } }
  } catch { }
  return @{ used_mib = [math]::Max($ad, $procSum); adapter_counter_mib = $ad; process_sum_mib = $procSum; total_mib = $total; name = $name }
}

function Get-CieProcessTree {
  param([int]$RootPid)
  $all = @($RootPid)
  try {
    $procs = @(Get-CimInstance Win32_Process -Property ProcessId, ParentProcessId -ErrorAction Stop)
    $queue = New-Object System.Collections.Queue; $queue.Enqueue($RootPid)
    while ($queue.Count -gt 0) {
      $p = $queue.Dequeue()
      foreach ($c in $procs) { if ([int]$c.ParentProcessId -eq $p -and $all -notcontains [int]$c.ProcessId) { $all += [int]$c.ProcessId; $queue.Enqueue([int]$c.ProcessId) } }
    }
  } catch { }
  return $all
}

# ---------------------------------------------------------------------------------------------------------------------
# HTTP (System.Net.Http; 4xx/5xx do not throw)
# ---------------------------------------------------------------------------------------------------------------------

function New-CieHttpClient {
  param([int]$TimeoutSec)
  Add-Type -AssemblyName System.Net.Http
  $h = New-Object System.Net.Http.HttpClientHandler
  $h.AllowAutoRedirect = $false
  $h.UseProxy = $false
  $c = New-Object System.Net.Http.HttpClient($h)
  $c.Timeout = [TimeSpan]::FromSeconds($TimeoutSec)
  return $c
}

function Send-CieHttp {
  param($Client, [string]$Method, [string]$Url, $Body = $null, [hashtable]$Headers = @{})
  $req = New-Object System.Net.Http.HttpRequestMessage((New-Object System.Net.Http.HttpMethod($Method)), $Url)
  foreach ($k in $Headers.Keys) { [void]$req.Headers.TryAddWithoutValidation($k, [string]$Headers[$k]) }
  if ($null -ne $Body) { $req.Content = New-Object System.Net.Http.StringContent($Body, [Text.Encoding]::UTF8, 'application/json') }
  return $Client.SendAsync($req)
}

function Receive-CieHttp {
  param($Task)
  $r = @{ status = 0; body = ''; json = $null; error = $null }
  try {
    $resp = $Task.Result
    $r.status = [int]$resp.StatusCode
    $r.body = $resp.Content.ReadAsStringAsync().Result
    if ($r.body) { try { $r.json = $r.body | ConvertFrom-Json } catch { } }
  } catch {
    $e = $_.Exception
    while ($null -ne $e.InnerException) { $e = $e.InnerException }
    $r.error = $e.Message
  }
  return $r
}

function Invoke-CieHttp {
  param($Ctx, [string]$Method, [string]$Path, $Body = $null, [hashtable]$Headers = @{})
  return Receive-CieHttp (Send-CieHttp $Ctx.Http $Method ($Ctx.Url + $Path) $Body $Headers)
}

function Get-CieCacheState {
  param($Ctx)
  $r = Invoke-CieHttp $Ctx 'GET' '/moe-cache'
  if ($r.status -ne 200 -or $null -eq $r.json -or -not ($r.json.PSObject.Properties.Name -contains 'moe_cache')) {
    throw ('GET /moe-cache failed: HTTP {0} {1} {2}' -f $r.status, $r.error, $r.body)
  }
  return $r.json.moe_cache
}

function Set-CieCache {
  # POST /moe-cache {"mib": N}. After any failure the state is read again with GET (a resize can be applied yet reported as failed).
  param($Ctx, [int]$Mib)
  $r = Invoke-CieHttp $Ctx 'POST' '/moe-cache' ('{"mib":' + $Mib + '}') @{ 'X-Moe-Cache-Token' = $Ctx.Token }
  $res = @{ ok = ($r.status -eq 200); http = $r.status; error = $null; status = $null; after = $null }
  if ($r.status -eq 200 -and $null -ne $r.json) { $res.status = [int]$r.json.status; $res.after = $r.json.after }
  else { $res.error = ('HTTP {0} {1} {2}' -f $r.status, $r.error, $r.body) }
  if (-not $res.ok) { try { $res.after = Get-CieCacheState $Ctx } catch { } }
  return $res
}

# ---------------------------------------------------------------------------------------------------------------------
# warm-up with sampling
# ---------------------------------------------------------------------------------------------------------------------

function New-CieWarmupPrompt {
  # a prompt of about $Tokens tokens, counted with POST /tokenize when the server answers it
  param($Ctx, [int]$Tokens)
  $words = @('lantern', 'harbor', 'quartz', 'meadow', 'copper', 'violet', 'anchor', 'ember', 'falcon', 'glacier', 'hollow', 'island', 'jasmine', 'kettle', 'marble', 'nectar')
  $n = [int]($Tokens * 0.9)
  for ($try = 0; $try -lt 4; $try++) {
    $sb = New-Object System.Text.StringBuilder
    for ($i = 0; $i -lt $n; $i++) { [void]$sb.Append($words[$i % $words.Count]).Append($i % 97).Append(' ') }
    $text = $sb.ToString()
    $t = Invoke-CieHttp $Ctx 'POST' '/tokenize' ((@{ content = $text } | ConvertTo-Json -Compress))
    if ($t.status -ne 200 -or $null -eq $t.json -or -not ($t.json.PSObject.Properties.Name -contains 'tokens')) { return @{ text = $text; tokens = $null } }
    $have = @($t.json.tokens).Count
    if ($have -ge $Tokens -and $have -le $Tokens * 1.25) { return @{ text = $text; tokens = $have } }
    $n = [int][math]::Ceiling($n * ($Tokens * 1.08) / [math]::Max(1, $have))
  }
  return @{ text = $text; tokens = $have }
}

function Invoke-CieWarmup {
  # Sends $Concurrency prompt(s) of at least one full ubatch (cache_prompt false, so each warm-up really reprocesses it) followed by
  # $NPredict decoded tokens with whatever speculative settings the server was started with, and samples the VRAM of the server
  # process while they run. The sampled maximum is a LOWER bound of the true peak: transients shorter than the sampling interval are invisible.
  param($Ctx, [int]$Ubatch, [int]$NPredict, [int]$Concurrency = 1, [int]$SlotContext = 0)
  $want = $Ubatch + 64
  if ($SlotContext -gt 0 -and $want -gt ($SlotContext - $NPredict - 16)) { $want = $SlotContext - $NPredict - 16 }
  if ($want -lt 32) { $want = 32 }
  $p = New-CieWarmupPrompt $Ctx $want
  $tasks = @()
  $t0 = & $Ctx.Now
  for ($i = 0; $i -lt $Concurrency; $i++) {
    # a different first word per request so that parallel slots do not share a prefix
    $text = ('r' + $i + ' ') + $p.text
    $body = @{ prompt = $text; n_predict = $NPredict; temperature = 0; cache_prompt = $false } | ConvertTo-Json -Compress
    $tasks += , (Send-CieHttp $Ctx.HttpLong 'POST' ($Ctx.Url + '/completion') $body)
  }
  $series = New-Object System.Collections.Generic.List[double]
  $perLuid = @{}
  $take = {
    $s = & $Ctx.ReadOwn
    foreach ($k in $s.byLuid.Keys) { if (-not $perLuid.ContainsKey($k) -or $s.byLuid[$k] -gt $perLuid[$k]) { $perLuid[$k] = $s.byLuid[$k] } }
    if ($Ctx.Luid -and $s.byLuid.ContainsKey($Ctx.Luid)) { $series.Add([double]$s.byLuid[$Ctx.Luid]) } else { $series.Add([double]$s.total) }
  }
  do {
    & $take
    $done = $true
    foreach ($t in $tasks) { if (-not $t.IsCompleted) { $done = $false } }
    if (-not $done) { Start-Sleep -Milliseconds $Ctx.SampleMs }
  } while (-not $done)
  & $take   # one reading after the requests finished
  $resp = @()
  foreach ($t in $tasks) { $resp += , (Receive-CieHttp $t) }
  $secs = (& $Ctx.Now) - $t0
  foreach ($r in $resp) {
    if ($r.status -ne 200) { throw ('warm-up request failed: HTTP {0} {1} {2}' -f $r.status, $r.error, $r.body) }
  }
  # primary adapter: the one given, else the LUID where the process held the most
  if (-not $Ctx.Luid) {
    $best = $null
    foreach ($k in $perLuid.Keys) { if ($null -eq $best -or $perLuid[$k] -gt $perLuid[$best]) { $best = $k } }
    if ($null -eq $best) { throw 'no GPU memory counter found for the server process (is it running on a GPU? is the counter available on this Windows?)' }
    $Ctx.Luid = $best
  }
  $peak = 0.0
  if ($perLuid.ContainsKey($Ctx.Luid)) { $peak = $perLuid[$Ctx.Luid] }
  $promptN = $null; $predN = $null; $tps = $null
  $j = $resp[0].json
  if ($null -ne $j) {
    if ($j.PSObject.Properties.Name -contains 'tokens_evaluated') { $promptN = [int]$j.tokens_evaluated }
    if ($j.PSObject.Properties.Name -contains 'tokens_predicted') { $predN = [int]$j.tokens_predicted }
    if ($j.PSObject.Properties.Name -contains 'timings' -and $null -ne $j.timings -and $j.timings.PSObject.Properties.Name -contains 'predicted_per_second') { $tps = [double]$j.timings.predicted_per_second }
  }
  $full = ($null -ne $promptN -and $promptN -ge $Ubatch)
  return @{ peak_mib = $peak; samples = $series.Count; sample_max_all = $perLuid; prompt_tokens = $promptN; predicted_tokens = $predN; full_ubatch = $full; decode_tps = $tps; seconds = $secs }
}

# ---------------------------------------------------------------------------------------------------------------------
# auto-sizing (pure decision + closed loop)
# ---------------------------------------------------------------------------------------------------------------------

function Get-CieAutoDecision {
  # S: budget, margin, peak (sampled, MiB), cache_req (MiB requested now), ceiling, min_grow, k (MiB of VRAM per MiB of cache, >= 1), gain
  param([hashtable]$S)
  $over = $S.peak + $S.margin - $S.budget
  if ($over -gt 0) {
    if ($S.cache_req -le 0) {
      return @{ action = 'infeasible'; target = 0; reason = ('measured peak {0:N0} MiB + margin {1:N0} MiB exceeds the budget {2:N0} MiB with the expert cache already at 0' -f $S.peak, $S.margin, $S.budget) }
    }
    $cut = [int][math]::Ceiling($over + 64)
    $t = [int][math]::Max(0, $S.cache_req - $cut)
    return @{ action = 'shrink'; target = $t; reason = ('over budget by {0:N0} MiB (peak {1:N0} + margin {2:N0} > {3:N0}): cut {4:N0} MiB' -f $over, $S.peak, $S.margin, $S.budget, $cut) }
  }
  $headroom = $S.budget - $S.margin - $S.peak
  if ($S.cache_req -ge $S.ceiling) {
    return @{ action = 'done'; target = $S.cache_req; reason = ('cache is at the launch ceiling {0:N0} MiB; {1:N0} MiB of budget stay unused' -f $S.ceiling, $headroom) }
  }
  if ($headroom -lt $S.min_grow) {
    return @{ action = 'done'; target = $S.cache_req; reason = ('headroom {0:N0} MiB is below the minimum growth step {1:N0} MiB' -f $headroom, $S.min_grow) }
  }
  $g = [int][math]::Floor($headroom * $S.gain / [math]::Max(1.0, $S.k))
  $t = [int][math]::Min($S.ceiling, $S.cache_req + $g)
  if ($t -le $S.cache_req) { return @{ action = 'done'; target = $S.cache_req; reason = 'growth would be zero' } }
  return @{ action = 'grow'; target = $t; reason = ('headroom {0:N0} MiB (budget {1:N0} - margin {2:N0} - peak {3:N0}); grow by {4:N0} MiB (gain {5}, k {6:N2})' -f $headroom, $S.budget, $S.margin, $S.peak, ($t - $S.cache_req), $S.gain, $S.k) }
}

function Get-CieMultiGpuMessage {
  # $null when /moe-cache shows at most one GPU backend in use, else the INTERNAL ERROR text (used for -Auto and -Elastic)
  param($St, [string]$Mode)
  $gpus = @($St.devices | Where-Object { (Test-CieGpuDeviceName $_.backend) -and ([double]$_.cache_bytes -gt 0 -or [double]$_.compute_bytes -gt 0) })
  if ($gpus.Count -le 1) { return $null }
  return ('INTERNAL ERROR: the server uses {0} GPUs ({1}); {2} measures one adapter and needs exactly one. Start it with -Device <one device>.' -f $gpus.Count, (($gpus | ForEach-Object { $_.backend }) -join ', '), $Mode)
}

function Get-CieGpuCacheMib {
  # The expert cache that sits on the GPU device(s): the per-device cache_bytes of /moe-cache. Its total (cache_mib) also counts staging and
  # host buffers that are not in dedicated GPU memory, so it must not be subtracted from a dedicated-memory sample.
  # Returns $null when the server reports no per-device GPU cache bytes (the aggregate is never a substitute).
  param($St)
  $devs = @($St.devices | Where-Object { (Test-CieGpuDeviceName $_.backend) -and $_.PSObject.Properties.Name -contains 'cache_bytes' })
  if ($devs.Count -eq 0) { return $null }
  $b = 0.0; foreach ($d in $devs) { $b += [double]$d.cache_bytes }
  return $b / 1MB
}

function Invoke-CieAutoSize {
  # Cfg: Budget, Margin, Ceiling, MinGrow, MaxIter, Ubatch, NPredict, Parallel, SlotContext
  param($Ctx, $Cfg)
  $say = $Ctx.Say
  $iters = @()
  $res = @{ ok = $false; infeasible = $false; cache_mib = $null; peak_mib = $null; fixed_mib = $null; iterations = $iters; message = ''; internal = $false }
  $st = Get-CieCacheState $Ctx
  if (-not $st.capable -or -not $st.usable) {
    $res.message = 'the server reports no resizable expert cache (capable/usable false). The model needs MoE experts in host memory (--cpu-moe) and --moe-cache-mib > 0.'
    return $res
  }
  $multi = Get-CieMultiGpuMessage $st '-Auto'
  if ($multi) { $res.internal = $true; $res.message = $multi; return $res }
  $cacheReq = [int][math]::Floor($st.requested_bytes / 1MB)
  & $say ('[auto] launch: cache requested {0:N0} MiB, allocated {1:N0} MiB, ceiling {2:N0} MiB, budget {3:N0} MiB, margin {4:N0} MiB' -f $cacheReq, $st.cache_mib, $Cfg.Ceiling, $Cfg.Budget, $Cfg.Margin)
  $wu = Invoke-CieWarmup $Ctx $Cfg.Ubatch $Cfg.NPredict $Cfg.Parallel $Cfg.SlotContext
  if (-not $wu.full_ubatch) { & $say ('[auto] WARNING: the warm-up processed {0} prompt tokens, fewer than the ubatch {1}; the compute-buffer peak may be under-measured. Raise -Context or lower -UBatch.' -f $wu.prompt_tokens, $Cfg.Ubatch) }
  $peak = $wu.peak_mib
  $prevPeak = $null; $prevReq = $null; $k = 1.0
  $limit = $Cfg.MaxIter + 4
  $ceil = $Cfg.Ceiling
  for ($it = 1; $it -le $limit; $it++) {
    $st = Get-CieCacheState $Ctx
    $alloc = Get-CieGpuCacheMib $st   # the GPU's share only (see Get-CieGpuCacheMib)
    if ($null -eq $alloc) {
      $res.internal = $true; $res.message = 'INTERNAL ERROR: GET /moe-cache reports no per-device GPU cache bytes, so the fixed cost can not be computed (the aggregate cache_mib also counts host and staging buffers and is not used). Not continuing.'
      return $res
    }
    $fixed = $peak - $alloc
    $adTot = 0.0; try { $adm = & $Ctx.ReadAdapter $Ctx.Luid; if ($null -ne $adm) { $adTot = [double]$adm.total_mib } } catch { }
    if ($fixed -lt 0 -or ($adTot -gt 0 -and $fixed -gt $adTot)) {
      # the measured peak is smaller than the cache the engine says it holds, or larger than the whole card: the measurement does not describe this server
      $res.internal = $true; $res.peak_mib = $peak; $res.cache_mib = $cacheReq; $res.fixed_mib = [math]::Round($fixed, 0)
      if ($fixed -lt 0) { $res.message = ('INTERNAL ERROR: implausible fixed cost {0:N0} MiB: the sampled dedicated-memory peak ({1:N0} MiB) is smaller than the expert cache the server holds on the GPU ({2:N0} MiB). The cache does not appear resident in dedicated GPU memory (for example it spilled to shared memory under memory pressure), or the counter belongs to another adapter. Not continuing. Free VRAM, or use a smaller -VramBudgetMiB (a smaller cache), and run again.' -f $fixed, $peak, $alloc) }
      else { $res.message = ('INTERNAL ERROR: implausible fixed cost {0:N0} MiB (sampled peak {1:N0} MiB minus allocated cache {2:N0} MiB; adapter size {3:N0} MiB). The sampled counter does not match the server (wrong adapter, or the server uses several GPUs). Not continuing.' -f $fixed, $peak, $alloc, $adTot) }
      return $res
    }
    $dec = Get-CieAutoDecision @{ budget = $Cfg.Budget; margin = $Cfg.Margin; peak = $peak; cache_req = $cacheReq; ceiling = $ceil; min_grow = $Cfg.MinGrow; k = $k; gain = 0.9 }
    $over = ($peak + $Cfg.Margin) -gt $Cfg.Budget
    $rec = [ordered]@{ iter = $it; cache_requested_mib = $cacheReq; cache_allocated_mib = $alloc; sampled_peak_mib = [math]::Round($peak, 0); fixed_cost_mib = [math]::Round($fixed, 0); decode_tps = $wu.decode_tps; decision = $dec.action; target_mib = $dec.target; reason = $dec.reason }
    $iters += , $rec
    & $say ('[auto] #{0}: cache {1:N0} MiB (allocated {2:N0}), SAMPLED peak {3:N0} MiB, fixed cost ~{4:N0} MiB -> {5}: {6}' -f $it, $cacheReq, $alloc, $peak, $fixed, $dec.action, $dec.reason)
    $res.iterations = $iters
    $res.fixed_mib = [math]::Round($fixed, 0)
    if ($dec.action -eq 'infeasible') {
      $res.infeasible = $true; $res.peak_mib = $peak; $res.cache_mib = $cacheReq
      $res.message = ('INFEASIBLE: with the expert cache at 0 the server process holds a SAMPLED peak of {0:N0} MiB (model weights that are not experts, KV cache, compute buffers, runtime) and the budget is {1:N0} MiB with a margin of {2:N0} MiB. Lower -Context or -UBatch, drop -Mtp, or raise the budget.' -f $peak, $Cfg.Budget, $Cfg.Margin)
      return $res
    }
    if ($dec.action -eq 'done') {
      $res.ok = $true; $res.cache_mib = $cacheReq; $res.peak_mib = $peak
      return $res
    }
    if ($it -gt $Cfg.MaxIter -and -not $over -and $dec.action -eq 'grow') {
      # iteration budget used up while under budget: stop growing, keep the measured state
      $res.ok = $true; $res.cache_mib = $cacheReq; $res.peak_mib = $peak
      $res.message = 'stopped growing after the iteration limit'
      return $res
    }
    $r = Set-CieCache $Ctx ([int]$dec.target)
    if (-not $r.ok) {
      if ($dec.action -eq 'grow' -and $null -ne $r.after -and $r.after.usable) {
        # the engine refused or failed a grow (for example an allocation failure) and kept the previous cache: treat the failed size as too big
        $cacheReq = [int][math]::Floor($r.after.requested_bytes / 1MB)
        $ceil = [int][math]::Max($cacheReq, [math]::Floor(($cacheReq + $dec.target) / 2) - 1)
        & $say ('[auto] grow to {0:N0} MiB failed ({1}); the context stays at {2:N0} MiB; lowering the working ceiling to {3:N0} MiB' -f $dec.target, $r.error, $cacheReq, $ceil)
        $iters[-1]['resize_failed'] = $r.error
        continue
      }
      $res.message = ('resize to {0} MiB failed: {1}' -f $dec.target, $r.error)
      return $res
    }
    $prevPeak = $peak; $prevReq = $cacheReq
    $cacheReq = [int]$dec.target
    $wu = Invoke-CieWarmup $Ctx $Cfg.Ubatch $Cfg.NPredict $Cfg.Parallel $Cfg.SlotContext
    $peak = $wu.peak_mib
    if ($cacheReq -ne $prevReq) {
      $kk = ($peak - $prevPeak) / ($cacheReq - $prevReq)
      $k = [math]::Min(1.6, [math]::Max(1.0, $kk))
    }
  }
  $res.message = ('did not converge within {0} iterations; the last SAMPLED peak was {1:N0} MiB for a budget of {2:N0} MiB' -f $limit, $peak, $Cfg.Budget)
  $res.peak_mib = $peak; $res.cache_mib = $cacheReq
  return $res
}

# ---------------------------------------------------------------------------------------------------------------------
# elastic controller (pure decision + loop)
# ---------------------------------------------------------------------------------------------------------------------

function Get-CieElasticDecision {
  # C: low, high, dwell, min_interval, shrink_interval, max_step, shrink_pad, min_grow, ceiling, budget (0 = none), margin, max_grows (grows per rolling hour, 0 = no cap)
  # S: now, free_mib, own_mib, cache_req, last_resize_at ($null), above_since ($null), grows_hour (grows in the last hour)
  param([hashtable]$C, [hashtable]$S)
  $d = @{ action = 'none'; target = $S.cache_req; reason = ''; above_since = $S.above_since }
  if ($S.free_mib -lt $C.low) {
    $d.above_since = $null
    if ($S.cache_req -le 0) { $d.reason = ('free {0:N0} MiB is below low-water {1:N0} MiB but the cache is already 0: nothing of ours left to release' -f $S.free_mib, $C.low); return $d }
    if ($null -ne $S.last_resize_at -and ($S.now - $S.last_resize_at) -lt $C.shrink_interval) { $d.reason = 'below low-water, shrink rate-limited'; return $d }
    $deficit = $C.low - $S.free_mib
    $step = [int][math]::Min($C.max_step, [math]::Ceiling($deficit + $C.shrink_pad))
    $d.action = 'shrink'
    $d.target = [int][math]::Max(0, $S.cache_req - $step)
    $d.reason = ('free {0:N0} MiB < low-water {1:N0} MiB: shrink by {2:N0} MiB (deficit {3:N0} + pad {4:N0}, max step {5:N0})' -f $S.free_mib, $C.low, ($S.cache_req - $d.target), $deficit, $C.shrink_pad, $C.max_step)
    return $d
  }
  if ($S.free_mib -ge $C.high) {
    if ($null -eq $S.above_since) { $d.above_since = $S.now }
    $held = $S.now - $d.above_since
    if ($held -lt $C.dwell) { $d.reason = ('free above high-water for {0:N0}s of {1}s dwell' -f $held, $C.dwell); return $d }
    if ($null -ne $S.last_resize_at -and ($S.now - $S.last_resize_at) -lt $C.min_interval) { $d.reason = 'above high-water, grow rate-limited'; return $d }
    if ($C.max_grows -gt 0 -and $S.grows_hour -ge $C.max_grows) { $d.reason = ('grow cap reached ({0} grows in the last hour)' -f $S.grows_hour); return $d }
    $room = $S.free_mib - $C.high   # a grow that leaves free at high-water, so our own growth does not push it under low-water
    $cap = $C.ceiling - $S.cache_req
    if ($C.budget -gt 0) { $bh = $C.budget - $C.margin - $S.own_mib; $cap = [math]::Min($cap, $bh) }
    $g = [math]::Min([math]::Min($C.max_step, $room), $cap)
    if ($cap -le 0) { $d.reason = 'at the ceiling or the configured budget'; return $d }
    if ($g -lt $C.min_grow) { $d.reason = ('room to grow {0:N0} MiB is below the minimum grow {1:N0} MiB' -f $g, $C.min_grow); return $d }
    $d.action = 'grow'
    $d.target = [int]($S.cache_req + [math]::Floor($g))
    $d.reason = ('free {0:N0} MiB >= high-water {1:N0} MiB for {2:N0}s: grow by {3:N0} MiB (room {4:N0}, ceiling room {5:N0}, max step {6:N0})' -f $S.free_mib, $C.high, $held, [math]::Floor($g), $room, $cap, $C.max_step)
    return $d
  }
  $d.above_since = $null
  $d.reason = 'inside the low/high band'
  return $d
}

function Write-CieJsonLine {
  param($Ctx, [hashtable]$Obj)
  $Obj['t'] = (Get-Date).ToString('o')
  $line = ($Obj | ConvertTo-Json -Compress -Depth 5)
  if ($Ctx.JsonLog) { try { Add-Content -LiteralPath $Ctx.JsonLog -Value $line -Encoding ASCII } catch { } }
}

function Invoke-CieElastic {
  # runs until the stop file exists, the server exits, MaxRunSec elapses (0 = never) or Ctrl+C
  param($Ctx, $Cfg)
  $say = $Ctx.Say
  $c = @{ low = $Cfg.Low; high = $Cfg.High; dwell = $Cfg.Dwell; min_interval = $Cfg.MinInterval; shrink_interval = $Cfg.ShrinkInterval; max_step = $Cfg.MaxStep; shrink_pad = $Cfg.ShrinkPad; min_grow = $Cfg.MinGrow; ceiling = $Cfg.Ceiling; budget = $Cfg.Budget; margin = $Cfg.Margin; max_grows = $Cfg.MaxGrows }
  $lastAt = $null; $above = $null
  $growTimes = New-Object System.Collections.Generic.List[double]
  $start = & $Ctx.Now
  $n = 0; $resizes = 0; $errs = 0
  & $say ('[elastic] low-water {0:N0} MiB, high-water {1:N0} MiB, dwell {2}s, ceiling {3:N0} MiB, poll {4}s; free = adapter total - max(adapter counter, sum of process counters)' -f $c.low, $c.high, $c.dwell, $c.ceiling, $Cfg.Poll)
  while ($true) {
    if ($Cfg.StopFile -and (Test-Path -LiteralPath $Cfg.StopFile)) { & $say '[elastic] stop file found, leaving the loop'; break }
    if (-not (& $Ctx.Alive)) { & $say '[elastic] the server process is gone, leaving the loop'; break }
    $now = & $Ctx.Now
    if ($Cfg.MaxRun -gt 0 -and ($now - $start) -ge $Cfg.MaxRun) { & $say '[elastic] -MaxRunSec reached'; break }
    $n++
    try {
    $own = (& $Ctx.ReadOwn)
    $ownMib = 0.0; if ($own.byLuid.ContainsKey($Ctx.Luid)) { $ownMib = [double]$own.byLuid[$Ctx.Luid] }
    $ad = & $Ctx.ReadAdapter $Ctx.Luid
    if ($null -eq $ad -or $ad.total_mib -le 0) { & $say '[elastic] adapter total unknown, cannot compute free VRAM; leaving the loop'; Write-CieJsonLine $Ctx @{ event = 'error'; reason = 'adapter total unknown' }; break }
    $free = $ad.total_mib - $ad.used_mib
    $cs = Get-CieCacheState $Ctx
    $req = [int][math]::Floor($cs.requested_bytes / 1MB)
    $growTimes.RemoveAll([Predicate[double]]{ param($x) $x -lt ($now - 3600) }) | Out-Null
    $d = Get-CieElasticDecision $c @{ now = $now; free_mib = $free; own_mib = $ownMib; cache_req = $req; last_resize_at = $lastAt; above_since = $above; grows_hour = $growTimes.Count }
    $above = $d.above_since
    $line = @{ event = 'poll'; action = $d.action; reason = $d.reason; free_mib = [math]::Round($free, 0); adapter_used_mib = [math]::Round($ad.used_mib, 0); adapter_counter_mib = [math]::Round($(if ($ad.ContainsKey('adapter_counter_mib')) { $ad.adapter_counter_mib } else { $ad.used_mib }), 0); process_sum_mib = [math]::Round($(if ($ad.ContainsKey('process_sum_mib')) { $ad.process_sum_mib } else { $ad.used_mib }), 0); own_mib = [math]::Round($ownMib, 0); other_mib = [math]::Round($ad.used_mib - $ownMib, 0); cache_requested_mib = $req; target_mib = $d.target }
    if ($d.action -ne 'none') {
      $r = Set-CieCache $Ctx ([int]$d.target)
      $lastAt = & $Ctx.Now
      if ($d.action -eq 'grow') { $growTimes.Add($lastAt) }
      $line['event'] = 'resize'; $line['ok'] = $r.ok; $line['http'] = $r.http
      if ($r.ok) { $resizes++; $line['status'] = $r.status; $line['cache_allocated_mib'] = $r.after.cache_mib } else { $line['error'] = $r.error }
      & $say ('[elastic] {0} {1} -> {2} MiB ({3}): {4}' -f $d.action, $req, $d.target, $(if ($r.ok) { 'ok' } else { 'FAILED' }), $d.reason)
      $above = $null
    } elseif (($n % 15) -eq 1) {
      & $say ('[elastic] free {0:N0} MiB, own {1:N0} MiB, other {2:N0} MiB, cache {3:N0} MiB: {4}' -f $free, $ownMib, ($ad.used_mib - $ownMib), $req, $d.reason)
    }
    Write-CieJsonLine $Ctx $line
    } catch {
      # a transient failure of one poll (counter read, HTTP) must not take the server down: log it and try again
      $errs++
      Write-CieJsonLine $Ctx @{ event = 'error'; reason = $_.Exception.Message }
      & $say ('[elastic] poll failed: ' + $_.Exception.Message)
      if ($errs -ge 30) { & $say '[elastic] 30 failed polls, leaving the loop (the server is left as it is)'; break }
    }
    & $Ctx.Sleep $Cfg.Poll
  }
  return @{ polls = $n; resizes = $resizes }
}

# ---------------------------------------------------------------------------------------------------------------------
# session: auto-size, elastic or supervise, then exit policy
# ---------------------------------------------------------------------------------------------------------------------

function Invoke-CieSession {
  param($Ctx, $Cfg)
  $say = $Ctx.Say
  $code = 0
  $stopAtEnd = ($Cfg.OnExit -eq 'stop') -and (-not $Cfg.Detach)
  try {
    if ($Cfg.Auto) {
      $auto = Invoke-CieAutoSize $Ctx $Cfg.AutoCfg
      if ($Ctx.JsonLog) { Write-CieJsonLine $Ctx @{ event = 'auto-size'; ok = $auto.ok; infeasible = $auto.infeasible; cache_mib = $auto.cache_mib; peak_mib = $auto.peak_mib; fixed_mib = $auto.fixed_mib; iterations = $auto.iterations } }
      if (-not $auto.ok) {
        & $say ('[auto] FAILED: ' + $auto.message)
        $stopAtEnd = $true
        $code = $(if ($auto.internal) { 3 } else { 2 })
        return $code
      }
      $Ctx.Auto = $auto
      & $say ''
      & $say '=== automatic configuration (all VRAM figures are SAMPLED from the WDDM per-process counter, not enforced) ==='
      & $say ('measured fixed cost (non-expert weights, KV, compute buffers, runtime): ~{0:N0} MiB' -f $auto.fixed_mib)
      & $say ('chosen expert cache: {0:N0} MiB' -f $auto.cache_mib)
      & $say ('sampled peak at that cache: {0:N0} MiB; budget {1:N0} MiB; safety margin {2:N0} MiB; unused budget {3:N0} MiB' -f $auto.peak_mib, $Cfg.AutoCfg.Budget, $Cfg.AutoCfg.Margin, ($Cfg.AutoCfg.Budget - $auto.peak_mib - $Cfg.AutoCfg.Margin))
      if ($auto.cache_mib -lt 512) { & $say 'note: less than 512 MiB of expert cache fits this budget; expect slow decoding' }
      if ($auto.message) { & $say ('note: ' + $auto.message) }
    } else {
      if ($Cfg.Elastic) {   # -Auto checks this itself; -Elastic alone must not read one adapter's counter for a server on several GPUs
        $multi = Get-CieMultiGpuMessage (Get-CieCacheState $Ctx) '-Elastic'
        if ($multi) { & $say ('[elastic] ' + $multi); $stopAtEnd = $true; $code = 3; return $code }
      }
      $wu = Invoke-CieWarmup $Ctx $Cfg.AutoCfg.Ubatch $Cfg.AutoCfg.NPredict $Cfg.AutoCfg.Parallel $Cfg.AutoCfg.SlotContext
      $b = $Cfg.AutoCfg.Budget
      & $say ('[check] SAMPLED peak during warm-up: {0:N0} MiB (budget {1:N0} MiB, margin {2:N0} MiB) -> {3}' -f $wu.peak_mib, $b, $Cfg.AutoCfg.Margin, $(if ($b -gt 0 -and ($wu.peak_mib + $Cfg.AutoCfg.Margin) -gt $b) { 'OVER BUDGET' } else { 'within budget' }))
    }
    if ($Cfg.Elastic) {
      # the controller may only give back what it took: its ceiling is the cache that was just measured (auto) or the one it was launched with
      $cur = Get-CieCacheState $Ctx
      $curMib = [int][math]::Floor($cur.requested_bytes / 1MB)
      if ($curMib -lt $Cfg.ElasticCfg.Ceiling) { $Cfg.ElasticCfg.Ceiling = $curMib }
      $null = Invoke-CieElastic $Ctx $Cfg.ElasticCfg
    } elseif (-not $Cfg.Detach) {
      & $say ('server pid {0} on {1}; press Ctrl+C or create the stop file to {2} it' -f $Ctx.RootPid, $Ctx.Url, $Cfg.OnExit)
      $start = & $Ctx.Now
      while ($true) {
        if ($Cfg.ElasticCfg.StopFile -and (Test-Path -LiteralPath $Cfg.ElasticCfg.StopFile)) { break }
        if (-not (& $Ctx.Alive)) { break }
        if ($Cfg.ElasticCfg.MaxRun -gt 0 -and ((& $Ctx.Now) - $start) -ge $Cfg.ElasticCfg.MaxRun) { break }
        & $Ctx.Sleep 2
      }
    } else {
      & $say ('detached: server pid {0} on {1}; the control token is in {2}' -f $Ctx.RootPid, $Ctx.Url, $Ctx.TokenFile)
    }
  } catch {
    & $say ('[error] ' + $_.Exception.Message)
    if ($_.Exception -isnot [System.Management.Automation.PipelineStoppedException]) { $stopAtEnd = $true }   # Ctrl+C follows -OnExit
    $code = 3
  } finally {
    if ($stopAtEnd) { $null = & $Ctx.StopServer }
  }
  return $code
}

# ---------------------------------------------------------------------------------------------------------------------
# launching (real) and doctor
# ---------------------------------------------------------------------------------------------------------------------

function Find-CieServer {
  param([string]$Explicit)
  if ($Explicit) { if (Test-Path -LiteralPath $Explicit) { return (Resolve-Path -LiteralPath $Explicit).Path }; return $null }
  if ($env:CIE_SERVER -and (Test-Path -LiteralPath $env:CIE_SERVER)) { return (Resolve-Path -LiteralPath $env:CIE_SERVER).Path }
  $root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
  foreach ($c in @((Join-Path $PSScriptRoot 'bin\llama-server.exe'), (Join-Path $root 'build-hip\bin\llama-server.exe'), (Join-Path $root 'build\bin\llama-server.exe'), (Join-Path $root 'build\bin\Release\llama-server.exe'))) {
    if (Test-Path -LiteralPath $c) { return $c }
  }
  # no search of PATH: a llama-server.exe in a folder on PATH that another account can write to would become the probe and the server
  return $null
}

function Get-CieHipBinDirs {
  $dirs = @()
  if ($env:HIP_PATH) { $b = Join-Path $env:HIP_PATH 'bin'; if (Test-Path -LiteralPath $b) { $dirs += $b } }
  foreach ($d in (Get-ChildItem -Path 'C:\Program Files\AMD\ROCm' -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending)) {
    $b = Join-Path $d.FullName 'bin'
    if ((Test-Path -LiteralPath $b) -and ($dirs -notcontains $b)) { $dirs += $b }
  }
  return $dirs
}

function Test-CieAdminOnlyWritable {
  # $true when only SYSTEM, Administrators and TrustedInstaller own, or may write, delete or re-permission, the folder, every DLL in it
  # (hidden ones included) and every folder above it up to and including $StopAt; no item on the way may be a reparse point (junction,
  # symbolic link). An unreadable access list counts as writable.
  param([string]$Dir, [string]$StopAt = '', [switch]$AllowCurrentUser)
  $trusted = @('S-1-5-18', 'S-1-5-32-544', 'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464')
  if ($AllowCurrentUser) { $trusted += [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value }
  $w = [System.Security.AccessControl.FileSystemRights]'WriteData, AppendData, WriteExtendedAttributes, WriteAttributes, Delete, DeleteSubdirectoriesAndFiles, ChangePermissions, TakeOwnership'
  # a folder above: what would let another account rename, replace or relink an existing entry on the way (adding a new subfolder, which
  # every user may do in C:\, does not)
  $wAnc = [System.Security.AccessControl.FileSystemRights]'WriteData, WriteAttributes, Delete, DeleteSubdirectoriesAndFiles, ChangePermissions, TakeOwnership'
  try {
    # DLLs and programs (the server can start helpers such as ffmpeg/ffprobe found on its PATH)
    $items = @((Get-Item -LiteralPath $Dir -Force -ErrorAction Stop)) + @(Get-ChildItem -LiteralPath $Dir -File -Force -ErrorAction Stop | Where-Object { $_.Extension -in '.dll', '.exe' })
    $anc = @()
    if ($StopAt) {
      $cur = Split-Path -Parent $Dir
      while ($cur -and ($cur.TrimEnd('\') + '\').StartsWith($StopAt.TrimEnd('\') + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
        $anc += @(Get-Item -LiteralPath $cur -Force -ErrorAction Stop)
        if ($cur.TrimEnd('\') -ieq $StopAt.TrimEnd('\')) { break }
        $cur = Split-Path -Parent $cur
      }
    }
    foreach ($it in @($items) + @($anc)) {
      $isAnc = $anc -contains $it
      $rights = $(if ($isAnc) { $wAnc } else { $w })
      if (($it.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) { return $false }
      $acl = $it.GetAccessControl('Access, Owner')
      $own = $acl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value
      if ($trusted -notcontains $own) { return $false }
      foreach ($r in $acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier])) {
        if ($r.AccessControlType -ne 'Allow') { continue }
        if (($r.PropagationFlags -band [System.Security.AccessControl.PropagationFlags]::InheritOnly) -ne 0) { continue }   # applies to children only
        if (($r.FileSystemRights -band $rights) -eq 0) { continue }
        if ($trusted -notcontains $r.IdentityReference.Value) { return $false }
      }
    }
    return $true
  } catch { return $false }
}

function Get-CieTrustedHipBin {
  # The one HIP SDK bin folder the probe and the server may load DLLs from (hipblas.dll, rocblas.dll, ...): under Program Files, holding
  # hipblas.dll, with no ';' in its path, and passing Test-CieAdminOnlyWritable from the folder up to Program Files. HIP_PATH is only a
  # hint: the first candidate that passes is used. Returns '' when none qualifies.
  $pf = [Environment]::GetFolderPath('ProgramFiles').TrimEnd('\')
  foreach ($b in (Get-CieHipBinDirs)) {
    try { $full = [System.IO.Path]::GetFullPath($b).TrimEnd('\') } catch { continue }
    if ($full.Contains(';')) { continue }
    if (-not ($full + '\').StartsWith($pf + '\', [System.StringComparison]::OrdinalIgnoreCase)) { continue }
    if (-not (Test-Path -LiteralPath (Join-Path $full 'hipblas.dll'))) { continue }
    if (Test-CieAdminOnlyWritable $full $pf) { return $full }
  }
  return ''
}

function Get-CieChildPath {
  # The server's own folder is first on PATH and is where Windows looks for its DLLs first: it may be the user's own folder (same-user
  # code is out of scope) but no other account may be able to change it, its DLLs or its programs.
  # PATH for the probe and the server: the server's folder, the checked HIP SDK bin folder and the Windows system folders, nothing
  # inherited (a folder on the caller's PATH could hold a DLL that the server would load before any of its checks run)
  param([string]$Exe)
  $sys = [Environment]::SystemDirectory; $win = Split-Path -Parent $sys
  $parts = @((Split-Path -Parent $Exe))
  if ($parts[0].Contains(';')) { throw ('the server folder contains a ";", which would split the PATH: {0}' -f $parts[0]) }
  if (-not (Test-CieAdminOnlyWritable $parts[0] ([System.IO.Path]::GetPathRoot($parts[0])) -AllowCurrentUser)) { throw ('the server folder {0} (or a DLL or program in it) can be changed by another account, or is a link; copy the package to a folder of your own' -f $parts[0]) }
  $hip = Get-CieTrustedHipBin; if ($hip) { $parts += $hip }
  $parts += @($sys, $win, (Join-Path $sys 'Wbem'), (Join-Path $sys 'WindowsPowerShell\v1.0'))
  return ($parts -join ';')
}

function Get-CiePeImports {
  # names of the DLLs a PE file imports (import table and delay-import table); reads headers only, no extra tools
  param([string]$Path)
  $fs = [System.IO.File]::Open($Path, 'Open', 'Read', 'ReadWrite')
  try {
    $br = New-Object System.IO.BinaryReader($fs)
    $fs.Position = 0x3C; $pe = $br.ReadInt32()
    $fs.Position = $pe
    if ($br.ReadUInt32() -ne 0x00004550) { throw 'not a PE file' }
    $fs.Position = $pe + 6;  $nsec = $br.ReadUInt16()
    $fs.Position = $pe + 20; $optSize = $br.ReadUInt16()
    $opt = $pe + 24
    $fs.Position = $opt; $magic = $br.ReadUInt16()
    $dd = if ($magic -eq 0x20B) { $opt + 112 } else { $opt + 96 }
    $fs.Position = $dd + 8;       $impRva = $br.ReadUInt32()
    $fs.Position = $dd + 13 * 8;  $delRva = $br.ReadUInt32()
    $secs = @()
    $fs.Position = $opt + $optSize
    for ($i = 0; $i -lt $nsec; $i++) {
      $s = $fs.Position
      $fs.Position = $s + 8
      $vs = $br.ReadUInt32(); $va = $br.ReadUInt32(); $rs = $br.ReadUInt32(); $rp = $br.ReadUInt32()
      $secs += , @($va, [math]::Max($vs, $rs), $rp)
      $fs.Position = $s + 40
    }
    $toOff = { param([uint32]$rva) foreach ($s in $secs) { if ($rva -ge $s[0] -and $rva -lt ($s[0] + $s[1])) { return [int64]($rva - $s[0] + $s[2]) } } return [int64]-1 }
    $readStr = {
      param([int64]$off)
      $fs.Position = $off; $sb = New-Object System.Text.StringBuilder
      while ($true) { $b = $br.ReadByte(); if ($b -eq 0) { break }; [void]$sb.Append([char]$b); if ($sb.Length -gt 260) { break } }
      return $sb.ToString()
    }
    $names = New-Object System.Collections.Generic.List[string]
    if ($impRva -ne 0) {
      $off = & $toOff $impRva
      while ($off -ge 0) {
        $fs.Position = $off + 12; $nameRva = $br.ReadUInt32()
        if ($nameRva -eq 0) { break }
        $no = & $toOff $nameRva
        if ($no -ge 0) { $names.Add((& $readStr $no)) }
        $off += 20
      }
    }
    if ($delRva -ne 0) {
      $off = & $toOff $delRva
      while ($off -ge 0) {
        $fs.Position = $off; $attr = $br.ReadUInt32(); $nameRva = $br.ReadUInt32()
        if ($nameRva -eq 0) { break }
        $no = & $toOff $nameRva
        if ($no -ge 0) { $names.Add((& $readStr $no)) }
        $off += 32
      }
    }
    return $names.ToArray()
  } finally { $fs.Dispose() }
}

function Find-CieDll {
  param([string]$Name, [string[]]$SearchDirs)
  foreach ($d in $SearchDirs) { if ($d) { $p = Join-Path $d $Name; if (Test-Path -LiteralPath $p) { return $p } } }
  return $null
}

function Invoke-CieDoctor {
  param([string]$ServerPath, [string]$ModelPath)
  $problems = 0
  Write-Host '== CIE doctor =='
  Write-Host ('PowerShell {0}; OS {1}' -f $PSVersionTable.PSVersion, [Environment]::OSVersion.VersionString)
  try {
    $cpu = @(Get-CimInstance Win32_Processor)[0]
    Write-Host ('CPU: {0}; {1} cores / {2} threads' -f $cpu.Name.Trim(), $cpu.NumberOfCores, $cpu.NumberOfLogicalProcessors)
    $os = Get-CimInstance Win32_OperatingSystem
    Write-Host ('RAM: {0:N1} GiB total, {1:N1} GiB free' -f ($os.TotalVisibleMemorySize / 1MB), ($os.FreePhysicalMemory / 1MB))
  } catch { Write-Host 'CPU/RAM: could not be read' }
  Write-Host ''
  Write-Host 'GPUs (dedicated VRAM from the DirectX registry key; usage from the WDDM adapter counter, SAMPLED now):'
  $ads = @(Get-CieAdapters | Where-Object { $_.vendor -ne '1414' })
  if ($ads.Count -eq 0) { Write-Host '  none found (no "GPU Adapter Memory" counter instances). Is a GPU driver installed? Run on a Windows 10 2004+ machine.'; $problems++ }
  foreach ($a in $ads) {
    Write-Host ('  luid 0x{0}  {1}  dedicated {2:N0} MiB, in use now {3:N0} MiB, free {4:N0} MiB' -f $a.luid, $a.name, $a.total_mib, $a.used_mib, ($a.total_mib - $a.used_mib))
  }
  if ($ads.Count -gt 1) { Write-Host '  note: with several GPUs pass -AdapterLuid to run, or let it choose the adapter where the server holds the most memory. The mapping from the backend name (ROCm0, ROCm1) to a LUID is not exposed by Windows; llama-server --list-devices lists the backends.' }
  Write-Host ''
  Write-Host 'HIP runtime:'
  $hipDirs = @(Get-CieHipBinDirs)
  if ($env:HIP_PATH) { Write-Host ('  HIP_PATH = {0}' -f $env:HIP_PATH) } else { Write-Host '  HIP_PATH is not set' }
  if ($hipDirs.Count -gt 0) { Write-Host ('  HIP bin directories found: {0}' -f ($hipDirs -join '; ')) } else { Write-Host '  no HIP SDK bin directory found under HIP_PATH or C:\Program Files\AMD\ROCm' }
  $sys = [Environment]::GetFolderPath('System')
  $pathDirs = @($env:PATH -split ';' | Where-Object { $_ })
  $server = $ServerPath
  if (-not $server) { $server = Find-CieServer '' }
  if ($server -and (Test-Path -LiteralPath $server)) {
    $sdir = Split-Path -Parent $server
    Write-Host ('  server: {0}' -f $server)
    $needed = New-Object System.Collections.Generic.HashSet[string]([StringComparer]::OrdinalIgnoreCase)
    $scanned = @()
    foreach ($f in (Get-ChildItem -LiteralPath $sdir -File -ErrorAction SilentlyContinue | Where-Object { $_.Extension -in '.dll', '.exe' })) {
      try { foreach ($n in (Get-CiePeImports $f.FullName)) { [void]$needed.Add($n) }; $scanned += $f.Name } catch { }
    }
    Write-Host ('  scanned {0} files in the server directory for imported DLLs' -f $scanned.Count)
    $search = @($sdir, $sys) + $hipDirs + $pathDirs
    $missing = @()
    foreach ($n in ($needed | Sort-Object)) {
      if ($n -like 'api-ms-win-*' -or $n -like 'ext-ms-*') { continue }
      $where = Find-CieDll $n $search
      if ($null -eq $where) { $missing += $n }
      elseif ($n -match '^(hipblas|rocblas|amdhip64|hipblaslt|hiprtc|rocsolver)') {
        $inPath = ($pathDirs -contains (Split-Path -Parent $where)) -or ((Split-Path -Parent $where) -eq $sdir)
        Write-Host ('  {0}: {1}{2}' -f $n, $where, $(if ($inPath) { '' } else { '  (found, but not on PATH: run will add its directory to the child PATH)' }))
      }
    }
    # second level: the HIP libraries import each other (hipblas -> rocblas); rocblas also needs its kernel library directory
    $seen = @{}
    foreach ($n in @($needed | Where-Object { $_ -match '^(hipblas|amdhip64)' })) {
      $w = Find-CieDll $n $search
      if ($null -eq $w) { continue }
      try {
        foreach ($m in (Get-CiePeImports $w)) {
          if ($m -notmatch '^(rocblas|hipblaslt|rocsolver|hiprtc|amdhip64|hipblas)' -or $seen.ContainsKey($m)) { continue }
          $seen[$m] = $true
          $w2 = Find-CieDll $m $search
          if ($null -eq $w2) { $missing += $m; continue }
          Write-Host ('  {0} (needed by {1}): {2}' -f $m, $n, $w2)
          if ($m -like 'rocblas*') {
            $lib = Join-Path (Split-Path -Parent $w2) 'rocblas\library'
            if (Test-Path -LiteralPath $lib) { Write-Host ('    rocblas kernel library: {0} ({1} files, {2} for gfx1030)' -f $lib, @(Get-ChildItem -LiteralPath $lib -File).Count, @(Get-ChildItem -LiteralPath $lib -File -Filter '*gfx1030*').Count) }
            else { Write-Host ('    warning: no rocblas\library directory next to rocblas.dll; GPU kernels for your card may be missing') }
          }
        }
      } catch { }
    }
    if ($missing.Count -gt 0) {
      $problems++
      Write-Host ('  MISSING DLLs: {0}' -f ($missing -join ', '))
      if ($missing | Where-Object { $_ -match 'hip|rocblas|amdhip' }) {
        Write-Host '  remedy: install the AMD HIP SDK (6.4 for this build) from AMD, then open a new shell. A llama-server that exits at start with code 0xC0000135 (-1073741515) means a DLL such as hipblas.dll is not on PATH; add <HIP SDK>\bin to PATH or set HIP_PATH.'
      }
    } else { Write-Host '  all imported DLLs were found (server directory, System32, HIP bin or PATH)' }
  } else {
    Write-Host '  no llama-server.exe found (pass -Server or set CIE_SERVER); the DLL check was skipped. A HIP build imports hipblas.dll, rocblas.dll and amdhip64*.dll (HIP SDK bin directory).'
    foreach ($n in @('hipblas.dll', 'rocblas.dll')) {
      $w = Find-CieDll $n (@($sys) + $hipDirs + $pathDirs)
      Write-Host ('  {0}: {1}' -f $n, $(if ($w) { $w } else { 'not found' }))
    }
  }
  if ($ModelPath) {
    Write-Host ''
    if (Test-Path -LiteralPath $ModelPath) {
      $len = (Get-Item -LiteralPath $ModelPath).Length
      $shards = 1
      if ($ModelPath -match '-0*1-of-0*(\d+)\.gguf$') {
        $tot = [int]$Matches[1]; $len = 0
        $miss = @()
        for ($i = 1; $i -le $tot; $i++) {
          $sp = $ModelPath -replace '-0*1-of-(0*\d+)\.gguf$', ('-{0:D5}-of-$1.gguf' -f $i)
          if (Test-Path -LiteralPath $sp) { $len += (Get-Item -LiteralPath $sp).Length } else { $miss += $sp }
        }
        $shards = $tot
        if ($miss.Count -gt 0) { Write-Host ('  model: missing shard(s): {0}' -f ($miss -join '; ')); $problems++ }
      }
      Write-Host ('  model: {0:N1} GiB in {1} file(s)' -f ($len / 1GB), $shards)
      try { $os = Get-CimInstance Win32_OperatingSystem; if (($os.TotalVisibleMemorySize * 1KB) -lt $len * 1.1) { Write-Host '  warning: RAM is smaller than the model; with --cpu-moe the experts live in host memory and the OS will page.'; } } catch { }
    } else { Write-Host ('  model not found: {0}' -f $ModelPath); $problems++ }
  }
  Write-Host ''
  if ($problems -eq 0) { Write-Host 'doctor: no blocking problem found' } else { Write-Host ('doctor: {0} problem(s) found' -f $problems) }
  return $problems
}

function New-CieContext {
  param([string]$Url, [string]$Token, [int[]]$Pids, [string]$Luid, [scriptblock]$Say)
  $ctx = @{
    Url = $Url; Token = $Token; Pids = $Pids; RootPid = $Pids[0]; Luid = $Luid; Auto = $null; JsonLog = $null; TokenFile = $null
    Http = (New-CieHttpClient 60); HttpLong = (New-CieHttpClient 1800)
    SampleMs = 250
    Say = $Say
  }
  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  $ctx.Now = { $sw.Elapsed.TotalSeconds }.GetNewClosure()
  $ctx.Sleep = { param([double]$s) Start-Sleep -Milliseconds ([int]($s * 1000)) }
  $ctx.ReadOwn = { Read-CieOwnVram $ctx.Pids }.GetNewClosure()
  $ctx.ReadAdapter = { param($luid) Read-CieAdapter $luid }
  return $ctx
}

function Stop-CieProcesses {
  # Stops exactly the processes it is given (Process objects that this script captured when it started them, so a reused PID can
  # not be hit), and does not return before every one of them has EXITED: kill, wait up to $WaitSec, kill again, wait again.
  # Then waits (up to $GpuWaitSec) until the GPU counters no longer list those PIDs, because the driver frees VRAM a little after the exit.
  param([System.Diagnostics.Process[]]$Procs, [scriptblock]$Say, [int]$WaitSec = 30, [int]$GpuWaitSec = 15)
  $rep = @{ all_exited = $true; pids = @(); seconds = 0.0; gpu_released = $null }
  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  $live = @($Procs | Where-Object { $null -ne $_ })
  foreach ($p in $live) { try { if (-not $p.HasExited) { $p.Kill() } } catch { } }
  foreach ($p in $live) {
    $id = $p.Id
    $one = [System.Diagnostics.Stopwatch]::StartNew()
    $ok = $false
    try { $ok = $p.WaitForExit($WaitSec * 1000) } catch { $ok = $false }   # a wait that throws is NOT a verified exit
    if (-not $ok) {
      if ($Say) { & $Say ('server pid {0} still alive {1} s after the stop request; killing it again' -f $id, $WaitSec) }
      try { $p.Kill() } catch { }
      try { $ok = $p.WaitForExit($WaitSec * 1000) } catch { $ok = $false }
    }
    $code = $null; try { if ($ok) { $code = $p.ExitCode } } catch { }
    if (-not $ok) { $rep.all_exited = $false }
    $rep.pids += , @{ pid = $id; exited = $ok; exit_code = $code; seconds = [math]::Round($one.Elapsed.TotalSeconds, 1) }
    if ($Say) { & $Say ($(if ($ok) { 'server pid {0} exited (code {1}) {2:N1} s after the stop request' } else { 'server pid {0} DID NOT EXIT (code {1}) after {2:N1} s: it is still running' }) -f $id, $code, $one.Elapsed.TotalSeconds) }
  }
  if ($rep.all_exited -and $GpuWaitSec -gt 0 -and $live.Count -gt 0) {
    $ids = @($live | ForEach-Object { $_.Id })
    $deadline = (Get-Date).AddSeconds($GpuWaitSec)
    $rep.gpu_released = $false
    while ($true) {
      $still = $false
      try {
        $col = (New-Object System.Diagnostics.PerformanceCounterCategory('GPU Process Memory')).ReadCategory()['Dedicated Usage']
        foreach ($d in $col.Values) { if ($d.InstanceName -match '^pid_(\d+)_' -and $ids -contains [int]$Matches[1] -and $d.RawValue -gt 0) { $still = $true } }
      } catch { }
      if (-not $still) { $rep.gpu_released = $true; break }
      if ((Get-Date) -ge $deadline) { break }
      Start-Sleep -Milliseconds 250
    }
    if ($Say) { & $Say ('GPU counters of the stopped process(es): {0} after {1:N1} s' -f $(if ($rep.gpu_released) { 'released' } else { 'STILL LISTED' }), $sw.Elapsed.TotalSeconds) }
  }
  $rep.seconds = [math]::Round($sw.Elapsed.TotalSeconds, 1)
  return $rep
}

function Initialize-CieWsCap {
  if ('CieWsCap' -as [type]) { return }
  Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class CieWsCap {
  [DllImport("kernel32.dll", SetLastError=true)] static extern IntPtr OpenProcess(uint access, bool inherit, int pid);
  [DllImport("kernel32.dll", SetLastError=true)] static extern bool SetProcessWorkingSetSizeEx(IntPtr h, UIntPtr min, UIntPtr max, uint flags);
  [DllImport("kernel32.dll", SetLastError=true)] static extern bool GetProcessWorkingSetSizeEx(IntPtr h, out UIntPtr min, out UIntPtr max, out uint flags);
  [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
  // flags: QUOTA_LIMITS_HARDWS_MIN_DISABLE 0x2 | QUOTA_LIMITS_HARDWS_MAX_ENABLE 0x4. Needs PROCESS_SET_QUOTA and PROCESS_QUERY_INFORMATION on a process of the same user; no admin.
  public static string Apply(int pid, ulong minBytes, ulong maxBytes) {
    IntPtr h = OpenProcess(0x0100 | 0x0400, false, pid);
    if (h == IntPtr.Zero) return "ERR OpenProcess " + Marshal.GetLastWin32Error();
    try {
      if (!SetProcessWorkingSetSizeEx(h, new UIntPtr(minBytes), new UIntPtr(maxBytes), 0x6)) return "ERR SetProcessWorkingSetSizeEx " + Marshal.GetLastWin32Error();
      return Read(h);
    } finally { CloseHandle(h); }
  }
  public static string Get(int pid) {
    IntPtr h = OpenProcess(0x0400, false, pid);
    if (h == IntPtr.Zero) return "ERR OpenProcess " + Marshal.GetLastWin32Error();
    try { return Read(h); } finally { CloseHandle(h); }
  }
  static string Read(IntPtr h) {
    UIntPtr mn, mx; uint fl;
    if (!GetProcessWorkingSetSizeEx(h, out mn, out mx, out fl)) return "ERR GetProcessWorkingSetSizeEx " + Marshal.GetLastWin32Error();
    return "OK min=" + mn.ToUInt64() + " max=" + mx.ToUInt64() + " flags=0x" + fl.ToString("x");
  }
}
'@
}

function Set-CieWorkingSetCap {
  # hard working-set maximum for one process: an OS limit on RESIDENT pages, not a commit limit
  param([int]$ProcessId, [double]$CapGiB)
  Initialize-CieWsCap
  return [CieWsCap]::Apply($ProcessId, 256MB, [uint64]($CapGiB * 1GB))
}

function Get-CieWorkingSetCap {
  param([int]$ProcessId)
  Initialize-CieWsCap
  return [CieWsCap]::Get($ProcessId)
}

function Set-CieWorkingSetCapOnTree {
  # applies the cap to the server process(es): the descendants of the launcher (cmd.exe), polled for up to $WaitSec because the
  # server is created a moment after the launcher. Returns the log lines.
  param([System.Diagnostics.Process]$Root, [double]$CapGiB, [int]$WaitSec = 20, [hashtable]$Done = @{})
  $lines = @()
  $deadline = (Get-Date).AddSeconds($WaitSec)
  do {
    foreach ($id in (Get-CieProcessTree $Root.Id)) {
      if ($id -eq $Root.Id -or $Done.ContainsKey($id)) { continue }
      $r = Set-CieWorkingSetCap $id $CapGiB
      $Done[$id] = $r
      $lines += ('working-set cap {0:N1} GiB on pid {1}: {2}' -f $CapGiB, $id, $r)
    }
    if ($Done.Count -gt 0 -or $Root.HasExited) { break }
    Start-Sleep -Milliseconds 200
  } while ((Get-Date) -lt $deadline)
  if ($Done.Count -eq 0) { $lines += ('working-set cap {0:N1} GiB NOT applied: no server process found under the launcher within {1} s' -f $CapGiB, $WaitSec) }
  return $lines
}

function Find-CieCmdMeta {
  # The server is launched through cmd.exe (it does the redirection to the log files). A value with a cmd metacharacter (& | < > ^ %), a
  # double quote or a line break could end the command or start another one, so every value that reaches that command line is checked.
  param([string[]]$Values)
  # ! too: with delayed expansion turned on for cmd.exe (registry DelayedExpansion) !NAME! would be replaced; cmd also runs with /v:off
  foreach ($v in $Values) { if ($null -ne $v -and $v -match '[&|<>^%!"\r\n]') { return $v } }
  return $null
}

function Start-CieServerProcess {
  # $ExtraEnv: variables set for this child only (for example HIP_VISIBLE_DEVICES), restored afterwards
  param([string]$Exe, [string[]]$ServerArgs, [string]$Token, [string]$OutFile, [string]$ErrFile, [hashtable]$ExtraEnv = @{})
  $badv = Find-CieCmdMeta (@($ServerArgs) + @($Exe, $OutFile, $ErrFile))
  if ($null -ne $badv) { throw "argument contains a character that cmd.exe would interpret (& | < > ^ % ! or a quote): $badv" }
  $oldPath = $env:PATH; $oldTok = $env:LLAMA_MOE_CACHE_TOKEN
  $oldEnv = @{}; foreach ($k in $ExtraEnv.Keys) { $oldEnv[$k] = [Environment]::GetEnvironmentVariable($k, 'Process') }
  try {
    $env:PATH = Get-CieChildPath $Exe   # only for the start of this child (restored below); the inherited PATH is not used
    $oldPw = $env:ProgramW6432; $env:ProgramW6432 = [Environment]::GetFolderPath('ProgramFiles')   # CUDA builds look for NVML there
    $env:LLAMA_MOE_CACHE_TOKEN = $Token
    foreach ($k in $ExtraEnv.Keys) { [Environment]::SetEnvironmentVariable($k, [string]$ExtraEnv[$k], 'Process') }
    # cmd.exe does the redirection to the log files and Start-Process uses ShellExecute, which does not hand our inheritable handles
    # (for example the pipe of a caller that reads our output) to the server: a detached server must not keep that pipe open
    $inner = '"' + $Exe + '" ' + (ConvertTo-CieArgString $ServerArgs) + ' >"' + $OutFile + '" 2>"' + $ErrFile + '"'
    # the system's own cmd.exe (from the Windows API, not the inheritable ComSpec variable)
    $cmdExe = Join-Path ([Environment]::SystemDirectory) 'cmd.exe'
    $p = Start-Process -FilePath $cmdExe -ArgumentList ('/d /v:off /s /c "' + $inner + '"') -WorkingDirectory (Split-Path -Parent $Exe) -WindowStyle Hidden -PassThru
    $null = $p.Handle   # keeps the exit code readable in PS 5.1
    return $p
  } finally {
    $env:PATH = $oldPath; if ($null -ne $oldPw) { $env:ProgramW6432 = $oldPw }
    if ($null -eq $oldTok) { Remove-Item Env:\LLAMA_MOE_CACHE_TOKEN -ErrorAction SilentlyContinue } else { $env:LLAMA_MOE_CACHE_TOKEN = $oldTok }
    foreach ($k in $oldEnv.Keys) { [Environment]::SetEnvironmentVariable($k, $oldEnv[$k], 'Process') }
  }
}

function Get-CieTestHook {
  # CIE_TEST_* environment variables replace real measurements and discovery. They are ignored unless -TestHooks was given.
  param([string]$Name)
  if (-not $script:CieTestHooks) { return $null }
  return [Environment]::GetEnvironmentVariable($Name, 'Process')
}

function Read-CieDeviceList {
  # parses the STDOUT of "llama-server --list-devices": "Available devices:" and then one row per device, such as
  # "  ROCm1: AMD Radeon RX 6800 XT (16368 MiB, 15000 MiB free)". Every non-blank line after the header must be a row (else bad has it).
  param([string]$Text)
  $rows = @(); $bad = @(); $hdr = $false
  foreach ($line in ($Text -split "`r?`n")) {
    if (-not $hdr) { if ($line -match 'Available devices') { $hdr = $true }; continue }
    if ($line -match '^\s*$') { continue }
    # with --standalone the server appends the device's PCI identity: "... (16368 MiB, 15000 MiB free) [pci 0000:06:00.0]"
    if ($line -match '^\s+([^\s:]+):\s+(.+?)\s*$') {
      $nm = $Matches[1]; $ds = $Matches[2]; $id = ''
      if ($ds -match '^(.*?)\s*\[pci ([0-9A-Za-z:.\-]+)\]$') { $ds = $Matches[1]; $id = $Matches[2] }
      $rows += @{ name = $nm; desc = $ds; id = $id }
    } else { $bad += $line }
  }
  return @{ header = $hdr; rows = $rows; bad = $bad }
}

function Test-CieGpuDeviceName {
  # "llama-server --list-devices" also lists CPU-type accelerators, which are not GPUs: CPU, BLAS, Accelerate, AMX, ZenDNN, OpenVINO (CPU),
  # KleidiAI (and names that start with these). Fail closed: any other name counts as a GPU, RPC endpoints included.
  param([string]$Name)
  return ($Name -notmatch '^(?i:CPU|BLAS|Accelerate|AMX|ZenDNN|OpenVINO|KleidiAI)')
}

function Test-CieIsolatableGpuName {
  # isolation (one chosen GPU made the only visible one) works for HIP (ROCm<n>) and CUDA (CUDA<n>) only
  param([string]$Name)
  return ($Name -match '^(?:ROCm|CUDA)\d+$')
}

function Find-CieModelSourceOption {
  # The model comes only from -Model. An option that names a model source, or that turns the server into a router (multi-model service,
  # whose child servers take their own HIP_*/CUDA_* environment), is refused in isolation mode ("--x y" and "--x=y"). Returns the first or $null.
  param([string[]]$Tokens)
  foreach ($t in $Tokens) {
    if ($t -notmatch '^-') { continue }
    $name = (($t -split '=', 2)[0]).ToLowerInvariant().Replace('_', '-')   # the server also accepts '_' for '-' in long option names
    if (@('-m', '--model', '-mu', '--model-url', '-hf', '-hfr', '--hf-repo', '-hff', '--hf-file', '-dr', '--docker-repo', '--service-sock') -contains $name -or $name -match '^--?(no-)?models|^--?hf|^--?docker|^--?model-url|^--service') { return $name }
  }
  return $null
}

function Find-CiePlacementOption {
  # in isolation mode the one -dev that the launcher adds is the only device option the server may see: an option that puts a tensor,
  # a draft model, an RPC endpoint or anything else on a device ("--x y" or "--x=y") is refused. Returns the first such option or $null.
  param([string[]]$Tokens)
  foreach ($t in $Tokens) {
    if ($t -notmatch '^-') { continue }
    $name = (($t -split '=', 2)[0]).ToLowerInvariant().Replace('_', '-')
    if (@('-devd', '--device-draft', '-ot', '--override-tensor', '-otd', '--override-tensor-draft', '--rpc', '-mmproj-device') -contains $name -or $name -match 'device|override-tensor|^--?rpc') { return $name }
  }
  return $null
}

function Get-CieProbeDescendants {
  # The processes below $RootPid that started at or after $RootStart (so a reused PID can not be hit). Throws when they can not be listed.
  param([int]$RootPid, [datetime]$RootStart)
  $out = @()
  $table = @(Get-CimInstance Win32_Process -Property ProcessId, ParentProcessId -ErrorAction Stop)
  $seen = @($RootPid); $queue = New-Object System.Collections.Queue; $queue.Enqueue($RootPid)
  while ($queue.Count -gt 0) {
    $cur = $queue.Dequeue()
    foreach ($c in $table) {
      $cid = [int]$c.ProcessId
      if ([int]$c.ParentProcessId -eq $cur -and $seen -notcontains $cid) {
        $seen += $cid; $queue.Enqueue($cid)
        $gp = Get-Process -Id $cid -ErrorAction SilentlyContinue
        if ($null -ne $gp -and $gp.StartTime -ge $RootStart) { $out += $gp }
      }
    }
  }
  return $out
}

function Stop-CieProbeTree {
  # Collects the probe process and everything below it FIRST (parent links still exist), kills them all and waits for the exits, then lists
  # the descendants once more and kills and verifies any new one. Returns $true only when every listing worked and everything is gone.
  # (A real llama-server.exe is one process; a .cmd stub is not.)
  param([System.Diagnostics.Process]$Root)
  $procs = @($Root); $verified = $true
  try {
    $rootStart = $Root.StartTime
    $procs += @(Get-CieProbeDescendants $Root.Id $rootStart)
  } catch { $verified = $false; $rootStart = $null }
  $rep = Stop-CieProcesses ([System.Diagnostics.Process[]]$procs) $null 10 0
  if (-not $rep.all_exited) { $verified = $false }
  if ($null -ne $rootStart) {
    try {
      $known = @($procs | ForEach-Object { $_.Id })
      $late = @(Get-CieProbeDescendants $Root.Id $rootStart | Where-Object { $known -notcontains $_.Id })
      if ($late.Count -gt 0) { $rep2 = Stop-CieProcesses ([System.Diagnostics.Process[]]$late) $null 10 0; if (-not $rep2.all_exited) { $verified = $false } }
    } catch { $verified = $false }
  }
  return $verified
}

function Invoke-CieDeviceProbe {
  # Runs "llama-server --list-devices" (initializes the GPU backend, loads no model) DIRECTLY (no cmd.exe, no shell): one process, stdout and
  # stderr read asynchronously. On a timeout the process (and any child) is killed and waited for; if that cannot be verified, leftover is set.
  param([string]$Exe)
  $timeout = 40; $th = Get-CieTestHook 'CIE_TEST_PROBE_TIMEOUT_SEC'; if ($th) { $timeout = [int]$th }
  $res = @{ exit_code = $null; timed_out = $false; text = ''; leftover = $false; error = $null }
  $p = $null
  try {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.Arguments = '--standalone --list-devices'   # --standalone: the probe reads no llama.cpp config file either
    $psi.WorkingDirectory = Split-Path -Parent $Exe
    $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true
    $psi.EnvironmentVariables['PATH'] = Get-CieChildPath $Exe
    $psi.EnvironmentVariables['ProgramW6432'] = [Environment]::GetFolderPath('ProgramFiles')   # CUDA builds look for NVML there
    $p = [System.Diagnostics.Process]::Start($psi)
    $outT = $p.StandardOutput.ReadToEndAsync(); $errT = $p.StandardError.ReadToEndAsync()
    $exited = $false
    try { $exited = $p.WaitForExit($timeout * 1000) } catch { $res.leftover = $true }   # a wait that fails: the probe's state is unknown (exit 3)
    if ($exited) {
      $res.exit_code = $p.ExitCode
      $null = $outT.Wait(10000); $null = $errT.Wait(2000)
    } else {
      $res.timed_out = $true
      if (-not (Stop-CieProbeTree $p)) { $res.leftover = $true }   # enumerates the tree before it kills the root
    }
    if ($outT.IsCompleted) { $res.text = [string]$outT.Result }
  } catch { $res.error = $_.Exception.Message }
  finally {
    try { if ($null -ne $p -and -not $p.HasExited) { if (-not (Stop-CieProbeTree $p)) { $res.leftover = $true } } } catch { $res.leftover = $true }
  }
  return $res
}

function Get-CieGpuDevices {
  # The devices that llama-server would see. Sources: the test hook (only with -TestHooks), "llama-server --list-devices" (skipped with
  # -NoServer, a dry run) and, for the REPORT of a dry run only, the GPU adapters that Windows lists.
  # authoritative = a complete list from the server: exit 0 within the timeout, the "Available devices" header, every later non-blank line
  # a device row. The Windows adapter list is never authoritative and a live launch never uses it.
  param([string]$Exe, [switch]$NoServer)
  $fake = Get-CieTestHook 'CIE_TEST_FAKE_DEVICES'
  if ($fake) {   # test hook: "name:description;name:description"
    # a fake device has a fake PCI identity, so a real server refuses it (--standalone checks LLAMA_STANDALONE_DEVICE_ID)
    $d = @(); foreach ($x in ($fake -split ';' | Where-Object { $_ })) { $kv = $x -split ':', 2; $d += @{ name = $kv[0]; desc = $kv[1]; id = ('test-hook-' + $kv[0]) } }
    return @{ source = 'test'; devices = @($d | Where-Object { Test-CieGpuDeviceName $_.name }); names = @($d | ForEach-Object { $_.name }); authoritative = $true; reason = ''; leftover = $false }
  }
  $reason = ''
  if (-not $NoServer) {
    if (-not $Exe -or -not (Test-Path -LiteralPath $Exe)) { $reason = 'no llama-server.exe was found to ask' }
    else {
      $pr = Invoke-CieDeviceProbe $Exe
      if ($pr.leftover) { return @{ source = 'server'; devices = @(); names = @(); authoritative = $false; reason = 'the device probe could not be stopped; a llama-server it started may still be running'; leftover = $true } }
      $lst = Read-CieDeviceList $pr.text
      if ($pr.error) { $reason = 'the device probe could not run: ' + $pr.error }
      elseif ($pr.timed_out) { $reason = 'llama-server --list-devices did not finish in time and was stopped' }
      elseif ($pr.exit_code -lt 0 -or [int64]$pr.exit_code -ge 3221225472) {   # a Windows loader/crash status (0xC0000135, 0xC0000139, 0xC0000142, ...)
        $hex = '0x{0:X8}' -f [BitConverter]::ToUInt32([BitConverter]::GetBytes([int]$pr.exit_code), 0)
        return @{ source = 'server'; devices = @(); names = @(); authoritative = $false; internal = $true; leftover = $false; reason = ('llama-server could not start (missing DLL? run check-deps.ps1): exit code {0}' -f $hex) }
      }
      elseif ($pr.exit_code -ne 0) { $reason = ('llama-server --list-devices exited with code {0}' -f $pr.exit_code) }
      elseif (-not $lst.header) { $reason = 'llama-server --list-devices printed no "Available devices" header' }
      elseif ($lst.bad.Count -gt 0) { $reason = ('llama-server --list-devices printed a line that is not a device row: "{0}"' -f $lst.bad[0]) }
      elseif ($lst.rows.Count -eq 0) { $reason = 'llama-server --list-devices listed no device' }
      else { return @{ source = 'server'; devices = @($lst.rows | Where-Object { Test-CieGpuDeviceName $_.name }); names = @($lst.rows | ForEach-Object { $_.name }); authoritative = $true; reason = ''; leftover = $false; internal = $false } }
    }
  } else { $reason = 'a dry run does not start the server to ask it' }
  $d = @()
  try { foreach ($a in (Get-CieAdapters)) { if ($a.vendor -ne '1414' -and $a.total_mib -ge 1024) { $d += @{ name = ('luid 0x' + $a.luid); desc = ('{0} ({1:N0} MiB dedicated)' -f $a.name, $a.total_mib) } } } } catch { $reason += '; the Windows adapter list could not be read' }
  return @{ source = 'adapters'; devices = $d; names = @(); authoritative = $false; reason = $reason; leftover = $false }
}

function Get-CieParentMaskText {
  # The launcher sets the visibility mask itself. A mask that is already in the environment would renumber the devices (ROCm 6.4 on
  # Windows enumerates a masked list in physical order, not in list order), so isolation mode refuses it. Returns $null or the text.
  $set = @(@('HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES') | Where-Object { [Environment]::GetEnvironmentVariable($_, 'Process') })
  if ($set.Count -gt 0) { return ('{0} is set in the environment. Unset HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES (and ROCR_VISIBLE_DEVICES) and choose the GPU with -Device; the launcher sets the mask itself.' -f ($set -join ', ')) }
  # llama-server also reads its options from LLAMA_ARG_* variables, which the child inherits: the device, model-source, router and
  # placement options that -ServerArgs may not carry may not come from the environment either
  $argEnv = @([Environment]::GetEnvironmentVariables('Process').Keys | ForEach-Object { [string]$_ } |
    Where-Object { $_ -match '(?i)^LLAMA_ARG_' -and $_ -match '(?i)DEVICE|OVERRIDE_TENSOR|RPC|_HF_|HF_REPO|HF_FILE|DOCKER|MODEL|SERVICE' -and [Environment]::GetEnvironmentVariable($_, 'Process') } | Sort-Object)
  if ($argEnv.Count -gt 0) { return ('{0} is set in the environment. llama-server would read it as a device, model or router option, which the launcher does not allow when it isolates one GPU. Unset it (the model comes only from -Model, the GPU only from -Device).' -f ($argEnv -join ', ')) }
  # an out-of-tree ggml backend (GGML_BACKEND_PATH) would be loaded into the probe and the server; the server refuses it with --standalone too
  if ([Environment]::GetEnvironmentVariable('GGML_BACKEND_PATH', 'Process')) { return 'GGML_BACKEND_PATH is set in the environment. llama-server would load that backend library, which the launcher does not allow when it isolates one GPU. Unset it.' }
  # config files (%PROGRAMDATA%\llama.cpp\config.ini, %APPDATA%\llama.cpp\config.ini) are not checked here: the isolated server is
  # started with --standalone, which reads no config file and refuses router mode, remote models and a second device itself
  return $null
}

function Get-CieChildGpuEnv {
  # One chosen GPU "ROCm<N>" / "CUDA<N>" (index N among the devices the probe saw, with no mask in the parent environment) becomes a child
  # environment in which that GPU is the only visible one: HIP_VISIBLE_DEVICES = CUDA_VISIBLE_DEVICES = N. The server is then given
  # -dev <backend>0. Other backends are not isolated (see the gate). Returns @{ ok; error; child_name; env; physical }.
  param([string]$Name, [string]$PciId = '')
  if ($Name -notmatch '^(ROCm|CUDA)(\d+)$') { return @{ ok = $false; error = ("the device '{0}' is not a HIP (ROCm<n>) or CUDA (CUDA<n>) GPU, the only backends this launcher can isolate" -f $Name) } }
  $prefix = $Matches[1]; $phys = [string][int]$Matches[2]
  $envv = [ordered]@{ HIP_VISIBLE_DEVICES = $phys; CUDA_VISIBLE_DEVICES = $phys }
  # the server (--standalone) refuses to load anything unless the one GPU it sees has this PCI identity, so a mask that the runtime maps
  # to another physical GPU (for example when it skips an unsupported device) stops the launch instead of using that GPU
  if ($PciId) { $envv['LLAMA_STANDALONE_DEVICE_ID'] = $PciId }
  return @{ ok = $true; child_name = ($prefix + '0'); env = $envv; physical = $phys }
}

function Resolve-CieLaunchDevice {
  # The gate that runs before anything is started (the only thing it may start is the "--list-devices" probe, which loads no model).
  # Returns @{ ok = $false; code; text } to refuse (2 = refused, 3 = internal error) or
  #         @{ ok = $true; ChildDevice; Env; Note; Authoritative } with the -dev value for the server and the child's environment.
  # Rules: one GPU per launched server, made the ONLY visible one through the child environment. -AllDevices (plain run only) is the
  # explicit opt-in to several (no isolation). A live launch needs a complete list from the server; the Windows adapter list serves a
  # dry run's report only. No device named: the list must show exactly one GPU.
  param([hashtable]$P, [hashtable]$Plan, [string]$Exe)
  $no = { param([string]$t, [int]$c = 2) @{ ok = $false; code = $c; text = $t } }
  if ($Plan.DeviceError) { return (& $no ($Plan.DeviceError + ' Nothing was started.')) }
  $measured = [bool]($P.Auto -or $P.Elastic)
  $all = [bool]$P.AllDevices
  $named = [string]$Plan.Device
  if ($all -and $measured) { return (& $no '-AllDevices splits the model over several GPUs and cannot be combined with -Auto or -Elastic, which budget and measure exactly one GPU. Name one device with -Device, or drop -Auto/-Elastic. Nothing was started.') }
  if ($named -match ',') {
    if ($measured) { return (& $no ("-Auto and -Elastic need exactly one GPU per server instance, but -Device names several ({0}). Name one device, for example -Device ROCm1." -f $named)) }
    if (-not $all) { return (& $no ("-Device names several GPUs ({0}), so the model is split over all of them. Name one device, for example -Device ROCm1, or pass -AllDevices to use several on purpose. Nothing was started." -f $named)) }
  }
  if (-not $all -and $Plan.ModelSource) { return (& $no ("{0} names a model source or turns on the server's router (multi-model) mode; with one isolated GPU the model comes only from -Model. Remove it, or use -AllDevices (plain run). Nothing was started." -f $Plan.ModelSource)) }
  if (-not $all) { $mask = Get-CieParentMaskText; if ($mask) { return (& $no ($mask + ' Nothing was started.')) } }
  if (-not $all -and $Plan.Placement) { return (& $no ("{0} places something on a device, but this launcher gives the server one GPU (the only one it can see) and its own -dev. Remove it, or use -AllDevices (plain run). Nothing was started." -f $Plan.Placement)) }
  if ($all -and -not $named) { return @{ ok = $true; ChildDevice = ''; Env = @{}; Note = '-AllDevices: the server sees every GPU of this machine (no isolation)'; Authoritative = $true } }
  $dry = [bool]$P.DryRun
  $info = Get-CieGpuDevices $Exe -NoServer:$dry
  if ($info.leftover) { return (& $no ('Not starting: ' + $info.reason + '. Nothing was started.') 3) }
  if ($info.ContainsKey('internal') -and $info.internal) { return (& $no ('Not starting: ' + $info.reason + '. Nothing was started.') 3) }
  $complete = [bool]$info.authoritative
  $chosen = $null
  if (-not $complete -and -not $dry) {
    return (& $no ("No complete device list from llama-server ({0}), so it is not known which GPUs a server would see. Check llama-server --list-devices and name a device with -Device (for example -Device ROCm1). Nothing was started." -f $info.reason.TrimStart('; ')))
  }
  if ($complete -and -not $all) {
    $other = @($info.names | Where-Object { (Test-CieGpuDeviceName $_) -and -not (Test-CieIsolatableGpuName $_) })
    if ($other.Count -gt 0) { return (& $no ("This launcher isolates one HIP or CUDA GPU; with other GPU backends or RPC devices use -AllDevices or start llama-server yourself. llama-server lists: {0}. Nothing was started." -f ($other -join ', '))) }
  }
  if ($named) {
    foreach ($nm in ($named -split ',')) {
      if ($complete) { if ($info.names -notcontains $nm) { return (& $no ("The device '{0}' is not one that llama-server reports ({1}). Use one of those names with -Device. Nothing was started." -f $nm, ($info.names -join ', '))) } }
      elseif ($nm -notmatch '^[A-Za-z]+[0-9]+$') { return (& $no ("The device '{0}' does not look like a device name (expected something like ROCm1; llama-server --list-devices lists them). Nothing was started." -f $nm)) }
    }
    $chosen = $named
  } elseif ($complete) {
    if ($info.devices.Count -ne 1) {
      $names = ($info.devices | ForEach-Object { '{0}: {1}' -f $_.name, $_.desc }) -join '; '
      if ($info.devices.Count -eq 0) { return (& $no 'llama-server --list-devices lists no GPU. Name a device with -Device if you mean to run on something else. Nothing was started.') }
      $eg = $info.devices[-1].name
      $why = $(if ($measured) { '-Auto and -Elastic need exactly one GPU per server instance. Without -Device, llama-server splits the model and the expert cache over all of its GPUs, and one process counter would be read for the budget.' } else { 'Without -Device, llama-server splits the model over all of its GPUs, which uses GPUs that may be reserved for something else.' })
      $opt = $(if ($measured) { '' } else { ', or -AllDevices to use all of them on purpose' })
      return (& $no ("{0} This machine has {1} GPUs (from the devices that llama-server reports (--list-devices)): {2}.`nPass -Device <name> to choose one (for example -Device {3}){4}. Nothing was started." -f $why, $info.devices.Count, $names, $eg, $opt))
    }
    $chosen = $info.devices[0].name
  } else {
    # dry run without a server: the Windows adapter list is only a report and is not authoritative
    if ($info.devices.Count -ne 1) {
      $names = ($info.devices | ForEach-Object { '{0}: {1}' -f $_.name, $_.desc }) -join '; '
      return (& $no ("A dry run cannot ask llama-server which GPUs it sees; Windows lists {0} GPU adapter(s) ({1}), which is not authoritative. Name a device with -Device (for example -Device ROCm1; llama-server --list-devices lists the names), or -AllDevices for a plain run. Nothing was started." -f $info.devices.Count, $names))
    }
    return @{ ok = $true; ChildDevice = ''; Env = @{}; Note = 'dry run: Windows lists exactly one GPU adapter (NOT authoritative: a live run asks llama-server, chooses its one GPU and hides the others from the server)'; Authoritative = $false }
  }
  if ($all) { return @{ ok = $true; ChildDevice = $chosen; Env = @{}; Note = ('-AllDevices: the server gets -dev {0} and sees every GPU (no isolation)' -f $chosen); Authoritative = $complete } }
  if (-not (Test-CieGpuDeviceName $chosen)) { return @{ ok = $true; ChildDevice = $chosen; Env = @{}; Note = ('-dev {0}: not a GPU' -f $chosen); Authoritative = $complete } }
  $pci = ''
  if ($complete) {
    $row = @($info.devices | Where-Object { $_.name -eq $chosen } | Select-Object -First 1)
    if ($row.Count -gt 0 -and $row[0].ContainsKey('id')) { $pci = [string]$row[0].id }
    if (-not $pci) { return (& $no ("llama-server did not report the PCI identity of {0} (llama-server --standalone --list-devices), so the launcher cannot check that the server gets that GPU. Use -AllDevices or start llama-server yourself. Nothing was started." -f $chosen)) }
  }
  $ce = Get-CieChildGpuEnv $chosen $pci
  if (-not $ce.ok) {
    return (& $no ("Cannot isolate {0}: {1}. Nothing was started." -f $chosen, $ce.error))
  }
  $envText = (($ce.env.Keys | ForEach-Object { '{0}={1}' -f $_, $ce.env[$_] }) -join ' ')
  return @{ ok = $true; ChildDevice = $ce.child_name; Env = $ce.env; Note = ('{0} is the only GPU the server can see: child environment {1}; the server gets -dev {2}' -f $chosen, $envText, $ce.child_name); Authoritative = $complete }
}

function Get-CieRunPlan {
  # builds the server command line and the configuration of the run from the parameters (no side effects).
  # $ChildDevice is the one -dev value that the gate (Resolve-CieLaunchDevice) chose; without it no -dev is added.
  param([hashtable]$P, [string]$ChildDevice = '')
  $extra = @(Split-CieArgString $P.ServerArgs)
  $badList = @('--port', '--host', '--moe-cache-mib', '--moe-cache-max-mib', '--endpoint-moe-cache', '--sleep-idle-seconds', '--cpu-moe', '-cmoe')
  if ($P.AllDevices) { $badList += @('-m', '--model') }   # without -AllDevices the gate refuses them (exit 2) together with the other model sources
  foreach ($bad in $badList) {
    if (Test-CieArgPresent $extra @($bad)) { throw ("do not pass $bad in -ServerArgs: cie.ps1 sets it (see docs/cie/auto-config.md)") }
  }
  $ctxV = Get-CieArgValue $extra @('-c', '--ctx-size'); $ctx = $P.Context; if ($ctxV) { $ctx = [int]$ctxV }
  $npV = Get-CieArgValue $extra @('-np', '--parallel'); $np = $P.Parallel; if ($npV) { $np = [int]$npV }
  $ubV = Get-CieArgValue $extra @('-ub', '--ubatch-size'); $ub = $P.UBatch; if ($ubV) { $ub = [int]$ubV }
  if ($ub -le 0) { $ub = 512 }   # the server default
  $sel = Get-CieDeviceSelectors $extra
  $extra = @($sel.Rest)
  $dev = ([string]$P.Device).Trim(); $devErr = $null
  if ($sel.Values.Count -gt 1) { $devErr = ('-ServerArgs holds {0} device selectors (-dev/--device: {1}); llama-server would use the last one. Give exactly one device.' -f $sel.Values.Count, ($sel.Values -join ' | ')) }
  elseif ($sel.Values.Count -eq 1) {
    $sv = ([string]$sel.Values[0]).Trim()
    if (-not $sv) { $devErr = '-ServerArgs holds a -dev/--device without a value.' }
    elseif ($dev -and $dev -ne $sv) { $devErr = ('-Device {0} and the -dev/--device {1} in -ServerArgs name different devices. Give one of them.' -f $dev, $sv) }
    else { $dev = $sv }
  }
  $budget = $P.VramBudgetMiB
  $margin = $P.MarginMiB
  $ceiling = $P.CacheMaxMiB
  if ($ceiling -le 0) { $ceiling = [math]::Max(0, $budget - $margin) }
  $initial = if ($P.Auto) { $P.InitialCacheMiB } else { $P.CacheMiB }
  if ($initial -gt $ceiling) { $initial = $ceiling }
  if ($initial -lt 64) { $initial = 64 }
  if ($ceiling -lt $initial) { $ceiling = $initial }
  $al = New-Object System.Collections.Generic.List[string]
  $al.AddRange([string[]]@('-m', $P.Model, '-ngl', '99', '--cpu-moe', '--moe-cache-mib', [string]$initial, '--moe-cache-max-mib', [string]$ceiling, '--endpoint-moe-cache', '--host', '127.0.0.1', '--port', [string]$P.Port, '--no-webui'))
  if (-not (Test-CieArgPresent $extra @('-c', '--ctx-size'))) { $al.AddRange([string[]]@('-c', [string]$ctx)) }
  if (-not (Test-CieArgPresent $extra @('-np', '--parallel'))) { $al.AddRange([string[]]@('-np', [string]$np)) }
  if ($P.UBatch -gt 0 -and -not (Test-CieArgPresent $extra @('-ub', '--ubatch-size'))) { $al.AddRange([string[]]@('-ub', [string]$P.UBatch)) }
  if ($ChildDevice) {
    $al.AddRange([string[]]@('-dev', $ChildDevice))
  }
  if ($ChildDevice -and -not $P.AllDevices) {
    # the one selector the server gets (-ServerArgs holds none); --standalone makes the server itself refuse router mode, remote models,
    # presets, RPC and a second device, and read no config file, before it loads anything (tools/server/server.cpp)
    $al.Add('--standalone')
  }
  if ($P.CacheRamMiB -ge 0) {
    if (Test-CieArgPresent $extra @('--cache-ram', '-cram')) { throw 'give the prompt-cache size either with -CacheRamMiB or in -ServerArgs, not both' }
    $al.AddRange([string[]]@('--cache-ram', [string]$P.CacheRamMiB))
  }
  if ($P.Mtp -and -not (Test-CieArgPresent $extra @('--spec-type'))) { $al.AddRange([string[]]@('--spec-type', 'draft-mtp', '--spec-draft-n-max', '1')) }
  if ($extra.Count -gt 0) { $al.AddRange([string[]]$extra) }
  return @{ Args = $al.ToArray(); Device = $dev; DeviceError = $devErr; Placement = (Find-CiePlacementOption $extra); ModelSource = (Find-CieModelSourceOption $extra); Context = $ctx; Parallel = $np; Ubatch = $ub; Initial = $initial; Ceiling = $ceiling; Budget = $budget; Margin = $margin }
}

function Invoke-CieRun {
  param([hashtable]$P)
  if (-not $P.Model) { throw '-Model is required' }
  if ($P.VramBudgetMiB -le 0) { throw '-VramBudgetMiB is required (for example 12288)' }
  if (-not $P.Auto -and $P.CacheMiB -le 0) { throw 'without -Auto, give the fixed cache size with -CacheMiB' }
  if ($P.Elastic -and $P.Detach) { throw '-Elastic needs the script to stay attached; do not combine it with -Detach' }
  # the launcher's own requests (/health, /props, /moe-cache, /completion) carry no API key, so a server with one would answer them 401.
  # Checked first, and reported by option name only (never the value)
  $akArgs = @(@(Split-CieArgString $P.ServerArgs) | Where-Object { $_ -match '(?i)^--api[-_]key([-_]file)?(=|$)' } | ForEach-Object { ($_ -split '=', 2)[0] })
  $akEnv = @(@('LLAMA_API_KEY', 'LLAMA_ARG_API_KEY_FILE') | Where-Object { [Environment]::GetEnvironmentVariable($_, 'Process') })
  if ($akArgs.Count -gt 0 -or $akEnv.Count -gt 0) { Write-Host ('error: cie.ps1 does not support a server API key in this release ({0} is set): its own requests to the server carry none. Remove it, or start llama-server yourself. Nothing was started.' -f ((@($akArgs) + @($akEnv)) -join ', ')); return 2 }
  $plan = Get-CieRunPlan $P
  $exe = Find-CieServer $P.Server
  $meta = Find-CieCmdMeta (@($plan.Args) + @($exe, $P.LogDir))   # the launch goes through cmd.exe: no metacharacters in anything that reaches it
  if ($null -ne $meta) { Write-Host ('error: a value contains a character that cmd.exe would interpret (& | < > ^ % ! or a double quote): {0}. Nothing was started.' -f $meta); return 2 }

  $dev = Resolve-CieLaunchDevice $P $plan $exe   # before anything that could start a model server (dry run included)
  if (-not $dev.ok) { Write-Host ('error: ' + $dev.text); return $dev.code }
  $plan = Get-CieRunPlan $P $dev.ChildDevice
  if ($plan.Budget -lt ($plan.Margin + 64)) { throw ("the budget {0} MiB is not larger than the margin {1} MiB" -f $plan.Budget, $plan.Margin) }
  if ($P.DryRun) {
    Write-Host '== dry run: nothing is started =='
    Write-Host ('server:  {0}' -f $(if ($exe) { $exe } else { '<llama-server.exe not found: pass -Server or set CIE_SERVER>' }))
    Write-Host ('command: llama-server {0}' -f (ConvertTo-CieArgString $plan.Args))
    Write-Host ('devices: {0}' -f $dev.Note)
    Write-Host 'env:     LLAMA_MOE_CACHE_TOKEN=<random per-launch token, 48 hex chars>; HIP SDK bin directory prepended to PATH for the child only'
    Write-Host ('plan:    budget {0:N0} MiB, margin {1:N0} MiB, initial cache {2:N0} MiB, ceiling {3:N0} MiB, ubatch {4}, parallel {5}, context {6}' -f $plan.Budget, $plan.Margin, $plan.Initial, $plan.Ceiling, $plan.Ubatch, $plan.Parallel, $plan.Context)
    if ($P.HostWsCapGiB -gt 0) { Write-Host ('         host working-set cap: hard maximum of {0:N1} GiB (min 256 MiB) applied to the server process right after it starts (SetProcessWorkingSetSizeEx)' -f $P.HostWsCapGiB) }
    if ($P.CacheRamMiB -ge 0) { Write-Host ('         prompt cache: --cache-ram {0} MiB' -f $P.CacheRamMiB) }
    if ($P.Auto) { Write-Host ('         auto: warm-up of {0} prompt tokens + {1} decoded tokens per iteration; grow by (budget - sampled peak - margin) * 0.9, shrink when over; at most {2} iterations' -f ($plan.Ubatch + 64), $P.WarmupDecode, $P.MaxIterations) }
    if ($P.Elastic) { Write-Host ('         elastic: low-water {0} MiB, high-water {1} MiB, dwell {2}s, min interval {3}s, shrink interval {4}s, max step {5} MiB, poll {6}s' -f $P.LowWaterMiB, $P.HighWaterMiB, $P.DwellSec, $P.MinIntervalSec, $P.ShrinkIntervalSec, $P.MaxStepMiB, $P.PollSec) }
    return 0
  }
  if (-not $exe) { throw 'llama-server.exe not found: pass -Server or set CIE_SERVER' }
  $listening = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() | Where-Object { $_.Port -eq $P.Port }
  if ($listening) { throw ("port {0} is already in use; pick another with -Port (measuring would otherwise attach to the wrong server)" -f $P.Port) }
  $logDir = $P.LogDir
  if (-not $logDir) { $logDir = Join-Path $env:LOCALAPPDATA ('cie\runs\' + (Get-Date -Format 'yyyyMMdd-HHmmss')) }
  New-Item -ItemType Directory -Force -Path $logDir | Out-Null
  $token = New-CieToken
  $say = { param($m) Write-Host $m }
  $outF = Join-Path $logDir 'server.out.log'; $errF = Join-Path $logDir 'server.err.log'
  Write-Host ('starting llama-server (logs in {0})' -f $logDir)
  Write-Host ('devices: {0}' -f $dev.Note)
  $proc = Start-CieServerProcess $exe $plan.Args $token $outF $errF $dev.Env
  $ctx = $null
  try {
    $url = 'http://127.0.0.1:' + $P.Port
    $luid = ''; if ($P.AdapterLuid) { $luid = ConvertTo-CieLuidKey $P.AdapterLuid }
    $ctx = New-CieContext $url $token @($proc.Id) $luid $say
    $ctx.JsonLog = Join-Path $logDir 'decisions.jsonl'
    Write-CieJsonLine $ctx @{ event = 'launch'; child_env = $dev.Env; dev = $dev.ChildDevice; note = $dev.Note }
    $fakeOwn = Get-CieTestHook 'CIE_TEST_FAKE_OWN_MIB'
    if ($fakeOwn) {   # test hook only (needs -TestHooks; used by tools/cie/tests): replaces the WDDM counters with constants
      $fv = [double]$fakeOwn
      $ctx.ReadOwn = { $v = $fv + [double](Get-CieCacheState $ctx).cache_mib; @{ total = $v; byLuid = @{ 'f1' = $v } } }.GetNewClosure()   # fixed cost + the cache the server holds
      $ctx.ReadAdapter = { param($l) @{ used_mib = $fv; total_mib = 16000.0; name = 'fake' } }.GetNewClosure()
    }
    $ctx.Alive = { -not $proc.HasExited }.GetNewClosure()
    # only processes that this script started or that descend from the server it started: Process objects captured at the time
    # (they keep a handle, so a reused PID can never be hit), and every stop waits for the exit
    $started = @{ ($proc.Id) = $proc }
    $ctx.Started = $started
    $rootStart = $proc.StartTime
    $ctx.StopServer = {
      try {
        foreach ($id in (Get-CieProcessTree $proc.Id)) {   # a child that was not captured yet (stop during start-up); its start time must not be older than the launcher's
          if ($started.ContainsKey($id)) { continue }
          $gp = Get-Process -Id $id -ErrorAction SilentlyContinue
          if ($null -ne $gp -and $gp.StartTime -ge $rootStart) { $started[$id] = $gp }
        }
      } catch { }
      $rep = Stop-CieProcesses @($started.Values) $say
      if ($ctx.JsonLog) { Write-CieJsonLine $ctx @{ event = 'stop'; all_exited = $rep.all_exited; seconds = $rep.seconds; gpu_released = $rep.gpu_released; pids = $rep.pids } }
      return $rep.all_exited
    }.GetNewClosure()
    $wsDone = @{}
    if ($P.HostWsCapGiB -gt 0) {
      foreach ($l in (Set-CieWorkingSetCapOnTree $proc $P.HostWsCapGiB 20 $wsDone)) { Write-Host $l; if ($ctx.JsonLog) { Write-CieJsonLine $ctx @{ event = 'ws-cap'; message = $l } } }
      foreach ($id in $wsDone.Keys) { if (-not $started.ContainsKey($id)) { $gp = Get-Process -Id $id -ErrorAction SilentlyContinue; if ($null -ne $gp) { $started[$id] = $gp } } }
    }
    # wait for /health while watching the process
    $deadline = (Get-Date).AddSeconds($P.StartTimeoutSec)
    $ready = $false
    while ((Get-Date) -lt $deadline) {
      if ($proc.HasExited) { break }
      $h = Invoke-CieHttp $ctx 'GET' '/health'
      if ($h.status -eq 200) { $ready = $true; break }
      Start-Sleep -Milliseconds 1000
    }
    if (-not $ready) {
      $tail = ''
      foreach ($f in @($errF, $outF)) { if (Test-Path -LiteralPath $f) { $tail += (Get-Content -LiteralPath $f -Tail 15 -ErrorAction SilentlyContinue) -join "`n" } }
      if ($proc.HasExited) {
        $ec = $proc.ExitCode
        $hint = ''
        if ($ec -eq -1073741515 -or $ec -eq 3221225781) { $hint = ' (0xC0000135, a DLL was not found: hipblas.dll or another HIP runtime DLL; the server gets only a HIP SDK bin folder under Program Files that only administrators can change (HIP_PATH or C:\Program Files\AMD\ROCm\<version>\bin), not the inherited PATH; run "cie.ps1 doctor")' }
        elseif ($ec -eq -1073741701 -or $ec -eq 3221225595) { $hint = ' (0xC000007B, wrong-architecture or damaged DLL)' }
        elseif ($tail -match 'out of memory|failed to allocate|hipMalloc') { $hint = ' (looks like an out-of-memory failure at load: the model, KV cache and compute buffers do not fit on the GPU even with the initial cache; lower -Context or -UBatch, or use a GPU with more memory)' }
        throw ("llama-server exited during start with code {0}{1}`n--- last log lines ---`n{2}" -f $ec, $hint, $tail)
      }
      throw ("llama-server did not become healthy within {0}s`n--- last log lines ---`n{1}" -f $P.StartTimeoutSec, $tail)
    }
    $ctx.Pids = @(Get-CieProcessTree $proc.Id)
    foreach ($id in $ctx.Pids) { if (-not $started.ContainsKey($id)) { $gp = Get-Process -Id $id -ErrorAction SilentlyContinue; if ($null -ne $gp) { $started[$id] = $gp } } }
    if ($P.HostWsCapGiB -gt 0) {   # a server process that appeared after the first pass (for example after the model started loading) gets the cap too
      foreach ($l in (Set-CieWorkingSetCapOnTree $proc $P.HostWsCapGiB 1 $wsDone)) { if ($l -notmatch 'NOT applied') { Write-Host $l } }
    }
    if (-not $P.AllDevices -and $dev -and $dev.Env -and $dev.Env.Count -gt 0) {
      # second check after start (the first is --standalone in the server): an isolated server must be a single model instance, not a router
      $pr = Invoke-CieHttp $ctx 'GET' '/props'
      $role = if ($pr.json -and $pr.json.PSObject.Properties['role']) { [string]$pr.json.role } else { '' }
      $nSrv = @($ctx.Pids | ForEach-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue } | Where-Object { $_.ProcessName -eq 'llama-server' }).Count
      if ($pr.status -ne 200 -or $null -eq $pr.json -or $role -eq 'router' -or $nSrv -gt 1) { throw ('the isolated server is not a single model instance (/props status {0}, role "{1}", {2} llama-server processes); stopped' -f $pr.status, $role, $nSrv) }
    }
    Write-Host ('server healthy (pids {0})' -f ($ctx.Pids -join ','))
    $stopFile = $P.StopFile; if (-not $stopFile) { $stopFile = Join-Path $logDir 'stop' }
    Write-Host ('stop file: {0}' -f $stopFile)
    if ($P.Detach -or $P.OnExit -eq 'leave') { $tf = Join-Path $logDir 'token.txt'; Set-Content -LiteralPath $tf -Value $token -Encoding ASCII; $ctx.TokenFile = $tf }
    $cfg = Get-CieSessionConfig $P $plan $stopFile
    $code = Invoke-CieSession $ctx $cfg
    return $code
  } catch {
    Write-Host ('[error] ' + $_.Exception.Message)
    if ($null -ne $ctx -and $null -ne $ctx.StopServer) { $null = & $ctx.StopServer } elseif ($proc) { $null = Stop-CieProcesses @($proc) $say }
    return 3
  } finally {
    foreach ($pc in $script:CieProcCounters.Values) { try { $pc.Dispose() } catch { } }
    $script:CieProcCounters = @{}
  }
}

function Get-CieSessionConfig {
  param([hashtable]$P, [hashtable]$Plan, [string]$StopFile)
  $slot = [int][math]::Floor($Plan.Context / [math]::Max(1, $Plan.Parallel))
  $auto = @{ Budget = $Plan.Budget; Margin = $Plan.Margin; Ceiling = $Plan.Ceiling; MinGrow = $P.MinGrowMiB; MaxIter = $P.MaxIterations; Ubatch = $Plan.Ubatch; NPredict = $P.WarmupDecode; Parallel = $Plan.Parallel; SlotContext = $slot }
  $el = @{ Low = $P.LowWaterMiB; High = $P.HighWaterMiB; Dwell = $P.DwellSec; MinInterval = $P.MinIntervalSec; ShrinkInterval = $P.ShrinkIntervalSec; MaxStep = $P.MaxStepMiB; ShrinkPad = $P.ShrinkPadMiB; MinGrow = $P.ElasticMinGrowMiB; Ceiling = $Plan.Ceiling; Budget = $Plan.Budget; Margin = $Plan.Margin; Poll = $P.PollSec; StopFile = $StopFile; MaxRun = $P.MaxRunSec; MaxGrows = $P.MaxGrowsPerHour }
  return @{ Auto = [bool]$P.Auto; Elastic = [bool]$P.Elastic; Detach = [bool]$P.Detach; OnExit = $P.OnExit; AutoCfg = $auto; ElasticCfg = $el }
}

# ---------------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------------

function Show-CieHelp {
  @'
cie.ps1 - automatic memory configuration and elastic control for a CIE llama-server

  doctor [-Model <gguf>] [-Server <llama-server.exe>]
      GPUs, dedicated VRAM, HIP runtime DLLs, CPU, RAM, model size; prints remediation.

  run -Model <gguf> -VramBudgetMiB N [-Auto] [-Elastic] [-DryRun] [options]
      -Auto     closed loop: start small, measure the process VRAM during a warm-up, grow the cache to fit the budget
      -Elastic  then watch free VRAM on the adapter and shrink/grow the cache when another workload moves
      -DryRun   print the command and the plan, start nothing
    GPUs: with more than one visible GPU, run starts nothing (exit 2) unless one device is named with -Device ROCm1 or -dev in -ServerArgs.
          -Device "ROCm0,ROCm1" or no device on purpose needs -AllDevices (plain run only; refused with -Auto/-Elastic).
          One GPU per server: the child gets HIP_VISIBLE_DEVICES/CUDA_VISIBLE_DEVICES set to that GPU alone and -dev ROCm0 (no isolation with -AllDevices).
          A live run needs a complete llama-server --list-devices: the name must be in it, or (no -Device) it must show exactly one GPU.
          At most one -dev/--device in -ServerArgs (it is moved out and replaced). Values with & | < > ^ % or a quote are refused.
    options: -Context 8192 -Port 8080 -Device ROCm1 -AllDevices -UBatch 2048 -Parallel 1 -Mtp -ServerArgs "raw llama-server args" -HostWsCapGiB 16 -CacheRamMiB 0
             -InitialCacheMiB 1024 -CacheMaxMiB N -MarginMiB 768 -MinGrowMiB 128 -MaxIterations 6 -WarmupDecode 48
             -AdapterLuid 0x14837 -Server <exe> -LogDir <dir> -StartTimeoutSec 900 -Detach -OnExit stop|leave -StopFile <path>
    elastic: -LowWaterMiB 1024 -HighWaterMiB 3072 -DwellSec 30 -MinIntervalSec 30 -ShrinkIntervalSec 5 -MaxStepMiB 2048
             -ShrinkPadMiB 256 -ElasticMinGrowMiB 256 -PollSec 1 -MaxGrowsPerHour 20 -MaxRunSec 0

The budget is a measured, sampled target, not an enforced limit. Run with: powershell -NoProfile -ExecutionPolicy Bypass -File tools\cie\cie.ps1 ...
'@ | Write-Host
}

if (-not $NoMain) {
  $exit = 0
  try {
    switch ($Action) {
      'doctor' { $n = Invoke-CieDoctor $Server $Model; $exit = if ($n -gt 0) { 1 } else { 0 } }
      'run' {
        $bound = @{}
        foreach ($k in $PSBoundParameters.Keys) { $bound[$k] = $PSBoundParameters[$k] }
        $pp = @{ Model = $Model; Server = $Server; VramBudgetMiB = $VramBudgetMiB; Context = $Context; Port = $Port; Auto = [bool]$Auto; Elastic = [bool]$Elastic; DryRun = [bool]$DryRun
                 Device = $Device; AllDevices = [bool]$AllDevices; UBatch = $UBatch; Parallel = $Parallel; Mtp = [bool]$Mtp; ServerArgs = $ServerArgs; CacheMiB = $CacheMiB; InitialCacheMiB = $InitialCacheMiB
                 CacheMaxMiB = $CacheMaxMiB; MarginMiB = $MarginMiB; MinGrowMiB = $MinGrowMiB; MaxIterations = $MaxIterations; WarmupDecode = $WarmupDecode; AdapterLuid = $AdapterLuid
                 StartTimeoutSec = $StartTimeoutSec; LogDir = $LogDir; Detach = [bool]$Detach; OnExit = $OnExit; StopFile = $StopFile; LowWaterMiB = $LowWaterMiB; HighWaterMiB = $HighWaterMiB
                 DwellSec = $DwellSec; MinIntervalSec = $MinIntervalSec; ShrinkIntervalSec = $ShrinkIntervalSec; MaxStepMiB = $MaxStepMiB; ShrinkPadMiB = $ShrinkPadMiB
                 ElasticMinGrowMiB = $ElasticMinGrowMiB; PollSec = $PollSec; MaxRunSec = $MaxRunSec; MaxGrowsPerHour = $MaxGrowsPerHour; HostWsCapGiB = $HostWsCapGiB; CacheRamMiB = $CacheRamMiB }
        if ($Rest -and $Rest.Count -gt 0) { throw ('unexpected arguments: {0}. Put raw llama-server arguments in -ServerArgs "..." (PowerShell 5.1 has no "--" separator).' -f ($Rest -join ' ')) }
        $exit = Invoke-CieRun $pp
      }
      default { Show-CieHelp }
    }
  } catch {
    Write-Host ('error: ' + $_.Exception.Message)
    $exit = 1
  }
  exit $exit
}
