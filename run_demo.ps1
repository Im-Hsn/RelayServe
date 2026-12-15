# RelayServe live demo: opens one window per node, then streams an answer through the cluster.
# Usage: .\run_demo.ps1 [-Mode crash|freeze|none] [-Model smollm|gpt2] [-Device cuda|cpu]
# The primary writer fails at token 10 (crash = process dies, freeze = main loop stalls for 8 s); watch the Coordinator window.
param([ValidateSet('crash', 'freeze', 'none')][string]$Mode = 'crash', [string]$Model = 'smollm', [string]$Device = '',
      [string]$Prompt = 'Explain in simple words why distributed systems need heartbeats and failover.')
$ErrorActionPreference = 'Stop'
$env:HF_HUB_OFFLINE = '1'; $env:PYTHONIOENCODING = 'utf-8'
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$dev = if ($Device) { @('--device', $Device) } else { @() }
$fail = if ($Mode -ne 'none') { @('--fail-at', '10', '--fail-mode', $Mode) } else { @() }

function Start-Node($title, $nodeArgs) {
    $cmd = "`$Host.UI.RawUI.WindowTitle = '$title'; & '$py' $($nodeArgs -join ' ')"
    Start-Process powershell -WorkingDirectory $PSScriptRoot -ArgumentList "-NoExit -Command `"$cmd`""
}

Start-Node 'Coordinator' @('coordinator.py')
Start-Sleep 1
Start-Node 'Reader' (@('worker.py', '--role', 'reader', '--model', $Model) + $dev)
Start-Node 'Writer A' (@('worker.py', '--role', 'writer', '--model', $Model) + $dev + $fail)
Start-Node 'Writer B' (@('worker.py', '--role', 'writer', '--model', $Model) + $dev + $fail)

Write-Host 'Waiting 20 s for the nodes to load the model and register...'
Start-Sleep 20
& $py client.py $Prompt --max-new 64 --verify --model $Model @dev
Write-Host "`nClose the node windows when done (or run the script again after closing them)."
