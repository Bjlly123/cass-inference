# Mock llama-server for cie.ps1 tests (no GPU, no model). Dot-source it.
# It speaks GET /health, GET/POST /moe-cache (token, ceiling, 400/403/500 like the real endpoint), POST /tokenize and POST /completion.
# The VRAM it "uses" is a function of its state (Get-MockOwnMib), so tests read it directly through an injected reader.

function New-MockState {
  param([int]$Port, [string]$Token = 'tok', [int]$CeilingMib = 10000, [int]$InitialMib = 1024, [double]$FixedMib = 5000, [double]$TransientMib = 500,
        [int]$Ubatch = 2048, [double]$Factor = 1.0, [int]$TotalMib = 16000, [int]$CompletionMs = 250)
  return [hashtable]::Synchronized(@{
    port = $Port; token = $Token; ceiling_mib = $CeilingMib; cache_req_mib = $InitialMib; fixed_mib = $FixedMib; transient_mib = $TransientMib
    ubatch = $Ubatch; factor = $Factor; total_mib = $TotalMib; completion_ms = $CompletionMs; slot_mib = 64; staging_mib = 64
    other_mib = 0.0; two_gpus = $false; inflight = 0; transient_active = $false; resizes = 0; failed = 0; fail_next_resize = $false
    log = [System.Collections.ArrayList]::Synchronized((New-Object System.Collections.ArrayList))
    listener = $null; ps = $null; stop = $false
  })
}

function Get-MockCacheVramMib { param($S) if ($S.cache_req_mib -le 0) { return 0.0 }; return [math]::Floor($S.cache_req_mib / $S.slot_mib) * $S.slot_mib * $S.factor }

function Get-MockOwnMib {
  param($S)
  $v = $S.fixed_mib + (Get-MockCacheVramMib $S)
  if ($S.inflight -gt 0 -and $S.transient_active) { $v += $S.transient_mib }
  return $v
}

function Start-MockLlama {
  param($S)
  $listener = New-Object System.Net.HttpListener
  $listener.Prefixes.Add(('http://127.0.0.1:{0}/' -f $S.port))
  $listener.Start()
  $S.listener = $listener
  $rs = [runspacefactory]::CreateRunspace()
  $rs.Open()
  $rs.SessionStateProxy.SetVariable('S', $S)
  $rs.SessionStateProxy.SetVariable('L', $listener)
  $ps = [powershell]::Create()
  $ps.Runspace = $rs
  [void]$ps.AddScript({
    function Own-Cache { if ($S.cache_req_mib -le 0) { return 0.0 }; return [math]::Floor($S.cache_req_mib / $S.slot_mib) * $S.slot_mib }
    function Info {
      $c = Own-Cache
      $mib = if ($S.cache_req_mib -gt 0) { $c + $S.staging_mib } else { 0 }
      return @{ capable = $true; usable = $true; requested_bytes = [int64]$S.cache_req_mib * 1048576; cache_bytes = [int64]$mib * 1048576; cache_mib = [int]$mib
                resizes = $S.resizes; failed = $S.failed; devices = $(if ($S.two_gpus) { @(@{ backend = 'ROCm0'; cache_bytes = [int64]($c / 2) * 1048576; compute_bytes = 600MB }, @{ backend = 'ROCm1'; cache_bytes = [int64]($c / 2) * 1048576; compute_bytes = 600MB }) } else { @(@{ backend = 'ROCm1'; cache_bytes = [int64]$c * 1048576; compute_bytes = 600MB }) }) }
    }
    function Reply($res, [int]$code, $obj) {
      $json = if ($obj -is [string]) { $obj } else { $obj | ConvertTo-Json -Compress -Depth 6 }
      $b = [Text.Encoding]::UTF8.GetBytes($json)
      $res.StatusCode = $code; $res.ContentType = 'application/json'; $res.ContentLength64 = $b.Length
      $res.OutputStream.Write($b, 0, $b.Length); $res.OutputStream.Close()
    }
    while ($L.IsListening) {
      try { $ctx = $L.GetContext() } catch { break }
      $req = $ctx.Request; $res = $ctx.Response
      try {
        $body = ''
        if ($req.HasEntityBody) { $sr = New-Object IO.StreamReader($req.InputStream, [Text.Encoding]::UTF8); $body = $sr.ReadToEnd() }
        $path = $req.Url.AbsolutePath
        [void]$S.log.Add(@{ method = $req.HttpMethod; path = $path; body = $body; token = $req.Headers['X-Moe-Cache-Token'] })
        if ($path -eq '/health') { Reply $res 200 @{ status = 'ok' } }
        elseif ($path -eq '/props') { if ($env:CIE_MOCK_PROPS_ROLE) { Reply $res 200 @{ role = $env:CIE_MOCK_PROPS_ROLE } } else { Reply $res 200 @{ model_path = 'mock.gguf' } } }
        elseif ($path -eq '/moe-cache' -and $req.HttpMethod -eq 'GET') { Reply $res 200 @{ loaded = $true; moe_cache = (Info) } }
        elseif ($path -eq '/moe-cache') {
          $tok = $req.Headers['X-Moe-Cache-Token']
          if (-not $S.token -or $tok -ne $S.token) { Reply $res 403 @{ error = @{ code = 403; message = 'token' } }; continue }
          $j = $null; try { $j = $body | ConvertFrom-Json } catch { }
          if ($null -eq $j -or -not ($j.PSObject.Properties.Name -contains 'mib') -or ($j.mib -isnot [int] -and $j.mib -isnot [long]) -or $j.mib -lt 0) { Reply $res 400 @{ error = @{ code = 400; message = 'bad body' } }; continue }
          if ($j.mib -gt $S.ceiling_mib) { Reply $res 403 @{ error = @{ code = 403; message = 'above the ceiling' } }; continue }
          $before = Info
          if ($S.fail_next_resize) { $S.fail_next_resize = $false; $S.failed++; Reply $res 500 @{ error = @{ code = 500; moe_cache = @{ status = -1; before = $before; after = (Info) } } }; continue }
          $status = 0
          if ([int]$j.mib -ne $S.cache_req_mib) { $S.cache_req_mib = [int]$j.mib; $S.resizes++; $status = 1 }
          Reply $res 200 @{ status = $status; slots_processing = $S.inflight; before = $before; after = (Info) }
        }
        elseif ($path -eq '/tokenize') {
          $j = $body | ConvertFrom-Json
          $n = @($j.content -split '\s+' | Where-Object { $_ }).Count
          Reply $res 200 @{ tokens = @(1..$n) }
        }
        elseif ($path -eq '/completion') {
          $j = $body | ConvertFrom-Json
          $n = @($j.prompt -split '\s+' | Where-Object { $_ }).Count
          $S.transient_active = ($n -ge $S.ubatch)
          $S.inflight++
          Start-Sleep -Milliseconds $S.completion_ms
          $S.inflight--
          Reply $res 200 @{ tokens_evaluated = $n; tokens_predicted = [int]$j.n_predict; content = 'x'; timings = @{ predicted_per_second = 21.5 } }
        }
        else { Reply $res 404 @{ error = 'not found' } }
      } catch { try { $res.StatusCode = 500; $res.Close() } catch { } }
    }
  })
  $S.ps = $ps
  [void]$ps.BeginInvoke()
  return $S
}

function Stop-MockLlama {
  param($S)
  try { $S.listener.Stop(); $S.listener.Close() } catch { }
  try { $S.ps.Stop(); $S.ps.Runspace.Close() } catch { }
}
