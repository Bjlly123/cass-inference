# Cassiopeia Inference Engine: elastic MoE expert-cache demo (Windows PowerShell 5.1+).
# Attaches to a running llama-server that was started with --moe-cache-mib N --endpoint-moe-cache and LLAMA_MOE_CACHE_TOKEN set
# (see docs/cie/moe-cache-resize.md). It starts a long generation, shrinks the cache while that generation is running, reads the
# server process's dedicated GPU memory (Windows performance counter), lets the generation finish, then grows the cache back and
# measures decode speed again. Nothing here downloads or starts anything.
# Memory readings: pass the server's process id with -ServerPid. Without it, the script looks for exactly one llama-server.exe
# whose command line contains "--port <the -Server port>", and only when -Server is a loopback address; otherwise it prints "n/a".
# The memory counter is read by its English name, so on localized Windows the readings can also be "n/a".
# If the server was started with --api-key, pass it with -ApiKey.
param(
  [string]$Server = 'http://127.0.0.1:8080',
  [string]$Token = $env:LLAMA_MOE_CACHE_TOKEN,
  [string]$ApiKey = '',
  [ValidateRange(0, 1048576)][int]$ShrinkMib = 2048,
  [ValidateRange(0, 1048576)][int]$GrowMib = 0,   # 0 = the target the server reports when the demo starts (requested_bytes, not the slot-rounded cache_mib)
  [ValidateRange(64, 65536)][int]$NPredict = 512,
  [ValidateRange(0, [int]::MaxValue)][int]$ServerPid = 0
)
$ErrorActionPreference = 'Stop'
if (-not $Token) { throw 'set LLAMA_MOE_CACHE_TOKEN (the same value the server was started with) or pass -Token' }
$uri = $null
if (-not [Uri]::TryCreate($Server, [UriKind]::Absolute, [ref]$uri) -or ($uri.Scheme -ne 'http' -and $uri.Scheme -ne 'https')) {
  throw "-Server must be an absolute http:// or https:// URL, got '$Server'"
}
$Server = $uri.GetLeftPart([UriPartial]::Authority)
$auth = @{}; if ($ApiKey) { $auth['Authorization'] = "Bearer $ApiKey" }
$procId = $ServerPid
if (-not $procId -and $uri.IsLoopback) {
  $proc = @(try { Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" -ErrorAction Stop | Where-Object { $_.CommandLine -match "--port[\s=]+$($uri.Port)(\s|$)" } } catch { })
  if ($proc.Count -eq 1) { $procId = [int]$proc[0].ProcessId }
}
function Get-DedicatedMiB {
  if (-not $procId) { return 'n/a' }
  $c = Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue
  $s = @($c.CounterSamples | Where-Object { $_.InstanceName -like "pid_${procId}_*" })
  if ($s.Count -eq 0) { return 'n/a' }
  [math]::Round((($s | Measure-Object CookedValue -Sum).Sum / 1MB), 0)
}
function Resize([int]$mib) {
  $t = Get-Date
  $h = $auth.Clone(); $h['X-Moe-Cache-Token'] = $Token
  $r = Invoke-RestMethod -UseBasicParsing -MaximumRedirection 0 "$Server/moe-cache" -Method Post -Headers $h -ContentType 'application/json' -Body (@{ mib = $mib } | ConvertTo-Json -Compress)
  '{0,-28} {1,6} ms  status {2}  slots processing {3}  cache {4} MiB  process GPU memory {5} MiB' -f "resize -> $mib MiB", [int]((Get-Date) - $t).TotalMilliseconds, $r.status, $r.slots_processing, $r.after.cache_mib, (Get-DedicatedMiB)
  $script:last = $r
  if ($r.status -ne 0 -and $r.status -ne 1) { throw "resize to $mib MiB failed (status $($r.status))" }
}
function Complete([int]$n) {
  Invoke-RestMethod -UseBasicParsing -MaximumRedirection 0 "$Server/completion" -Method Post -Headers $auth -ContentType 'application/json' -Body (@{ prompt = $prompt; n_predict = $n; temperature = 0 } | ConvertTo-Json -Compress)
}
$prompt = 'Write a long, detailed story about a lighthouse keeper who catalogues the stars, one constellation per night.'
$state = (Invoke-RestMethod -UseBasicParsing -MaximumRedirection 0 "$Server/moe-cache" -Headers $auth).moe_cache
if (-not $state -or -not $state.usable) { throw 'the server reports no usable expert cache (no model loaded, or started without --moe-cache-mib)' }
$startMib = [int][math]::Floor($state.requested_bytes / 1MB)
if ($GrowMib -le 0) { $GrowMib = $startMib }
if ($ShrinkMib -ge $startMib) { throw "-ShrinkMib $ShrinkMib is not smaller than the starting size $startMib MiB" }
'server pid {0}; expert cache {1} MiB (requested {2} MiB); process GPU memory {3} MiB' -f $(if ($procId) { $procId } else { 'n/a' }), $state.cache_mib, $startMib, (Get-DedicatedMiB)
Add-Type -AssemblyName System.Net.Http
$handler = New-Object System.Net.Http.HttpClientHandler; $handler.AllowAutoRedirect = $false
$client = New-Object System.Net.Http.HttpClient($handler); $client.Timeout = [TimeSpan]::FromMinutes(10)
foreach ($k in $auth.Keys) { $null = $client.DefaultRequestHeaders.TryAddWithoutValidation($k, $auth[$k]) }
$body = @{ prompt = $prompt; n_predict = $NPredict; temperature = 0 } | ConvertTo-Json -Compress
$shrunk = $false
try {
  $gen = $client.PostAsync("$Server/completion", (New-Object System.Net.Http.StringContent($body, [Text.Encoding]::UTF8, 'application/json')))
  Start-Sleep -Seconds 5
  if ($gen.IsCompleted) {
    if ($gen.Status -ne 'RanToCompletion' -or -not $gen.Result.IsSuccessStatusCode) { throw 'the generation request failed before the resize' }
    throw 'the generation finished before the resize; raise -NPredict'
  }
  $shrunk = $true; Resize $ShrinkMib
  if ($script:last.slots_processing -lt 1) { 'note: no slot was processing when the resize ran (prompt still queued?), so this was not a live resize' }
  $resp = $gen.Result
  if (-not $resp.IsSuccessStatusCode) { throw "the generation failed: HTTP $([int]$resp.StatusCode)" }
  $res = $resp.Content.ReadAsStringAsync().Result | ConvertFrom-Json
  'completion finished: {0} tokens, {1:N1} tokens/s overall' -f $res.timings.predicted_n, $res.timings.predicted_per_second
  $small = Complete 64
  'at {0} MiB: {1:N1} tokens/s ({2}-token sample)' -f $ShrinkMib, $small.timings.predicted_per_second, $small.timings.predicted_n
  Resize $GrowMib; $shrunk = $false
  $null = Complete 64   # refill the new cache
  $big = Complete 64
  'at {0} MiB again: {1:N1} tokens/s ({3}-token sample, same server process {2})' -f $GrowMib, $big.timings.predicted_per_second, $(if ($procId) { $procId } else { 'n/a' }), $big.timings.predicted_n
} finally {
  if ($shrunk) {
    try { Resize $startMib; "restored the starting size $startMib MiB after an error" }
    catch { "could not restore the starting size $startMib MiB: $($_.Exception.Message)" }
  }
  $client.Dispose()
}
