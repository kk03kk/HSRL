[CmdletBinding(DefaultParameterSetName = 'Ensure')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Probe')][switch]$Probe,
    [Parameter(Mandatory, ParameterSetName = 'Verify')][switch]$Verify,
    [Parameter(Mandatory, ParameterSetName = 'Setup')][switch]$Setup
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'tunnel-auth.ps1')

$target = 'xlogin2.comp.nus.edu.sg'
$paths = Get-HsrlTunnelPaths
$ssh = (Get-Command ssh.exe -CommandType Application).Source

function Test-Tunnel([int]$Port, [int]$TimeoutSeconds = 8) {
    if (-not (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)) {
        return $false
    }
    $stamp = Join-Path $env:TEMP ('hsrl-nus-probe-' + [guid]::NewGuid().ToString('N'))
    try {
        $arguments = @('-n', '-p', "$Port", '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
                       '-o', 'StrictHostKeyChecking=yes', 'hsai-nus', 'echo', 'HSRL_TUNNEL_OK')
        $child = Start-Process -FilePath $ssh -ArgumentList $arguments -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput "$stamp.out" -RedirectStandardError "$stamp.err"
        if (-not $child.WaitForExit($TimeoutSeconds * 1000)) {
            $child | Stop-Process -ErrorAction SilentlyContinue
            return $false
        }
        return ((Get-Content -LiteralPath "$stamp.out" -Raw) -match '(?m)^HSRL_TUNNEL_OK\s*$')
    }
    finally {
        Remove-Item -LiteralPath "$stamp.out", "$stamp.err" -ErrorAction SilentlyContinue
    }
}

function New-Tunnel([int]$Port, [string]$Executable = $ssh, [string[]]$ConfigArguments = @()) {
    $askpass = Build-HsrlAskPass
    $log = Join-Path $paths.HelperDir "tunnel-$Port.log"
    $inputPath = Join-Path $paths.HelperDir 'tunnel-stdin.nul'
    if (-not (Test-Path -LiteralPath $inputPath)) {
        $null = New-Item -ItemType File -Path $inputPath -Force
    }
    $arguments = $ConfigArguments + @('-N', '-L', "127.0.0.1:${Port}:${target}:22", '-o', 'ConnectTimeout=20',
                   '-o', 'ExitOnForwardFailure=yes', '-o', 'StrictHostKeyChecking=yes',
                   '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=10',
                   '-o', 'NumberOfPasswordPrompts=1', 'hsai-bastion')
    $settings = @{
        SSH_ASKPASS = $askpass
        SSH_ASKPASS_REQUIRE = 'force'
        DISPLAY = 'localhost:0'
        HSAI_TUNNEL_CRED = $paths.CredPath
    }
    $saved = @{}
    try {
        foreach ($name in $settings.Keys) {
            $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
            [Environment]::SetEnvironmentVariable($name, $settings[$name], 'Process')
        }
        $child = Start-Process -FilePath $Executable -ArgumentList $arguments -WindowStyle Hidden -PassThru `
            -RedirectStandardInput $inputPath -RedirectStandardOutput "$log.out" -RedirectStandardError $log
    }
    finally {
        foreach ($name in $saved.Keys) {
            [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
        }
    }
    return [pscustomobject]@{ Process = $child; Log = $log }
}

function New-WorkingTunnel([int]$Port) {
    $tunnel = New-Tunnel -Port $Port
    if (Wait-Tunnel -Port $Port -Child $tunnel.Process) { return $tunnel }
    $tunnel.Process | Stop-Process -ErrorAction SilentlyContinue
    $git = Get-Command git.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($git -and (Select-String -LiteralPath $tunnel.Log -SimpleMatch 'no matching key exchange method found' -Quiet)) {
        $gitRoot = Split-Path (Split-Path $git.Source -Parent) -Parent
        $alternate = Join-Path $gitRoot 'usr\bin\ssh.exe'
        $config = Join-Path $env:USERPROFILE '.ssh\config'
        $knownHosts = (Join-Path $env:USERPROFILE '.ssh\known_hosts').Replace('\', '/')
        if ((Test-Path -LiteralPath $alternate) -and (Test-Path -LiteralPath $config) -and
            (Test-Path -LiteralPath $knownHosts)) {
            $options = @('-F', ('"' + $config + '"'), '-o', ('"UserKnownHostsFile=' + $knownHosts + '"'))
            $tunnel = New-Tunnel -Port $Port -Executable $alternate -ConfigArguments $options
            if (Wait-Tunnel -Port $Port -Child $tunnel.Process) { return $tunnel }
            $tunnel.Process | Stop-Process -ErrorAction SilentlyContinue
        }
    }
    throw "NUS tunnel recovery failed. See $($tunnel.Log)."
}

function Wait-Tunnel([int]$Port, [Diagnostics.Process]$Child) {
    $timer = [Diagnostics.Stopwatch]::StartNew()
    while (-not $Child.HasExited -and $timer.Elapsed.TotalSeconds -lt 25) {
        $remaining = [int][Math]::Ceiling(25 - $timer.Elapsed.TotalSeconds)
        $listener = Get-NetTCPConnection -LocalPort $Port -State Listen -OwningProcess $Child.Id `
            -ErrorAction SilentlyContinue
        if ($listener -and (Test-Tunnel -Port $Port -TimeoutSeconds ([Math]::Max(1, [Math]::Min(5, $remaining))))) {
            return $true
        }
        Start-Sleep -Milliseconds 350
    }
    return $false
}

function Stop-StaleTunnel([int]$Port) {
    $listeners = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    $owners = @($listeners | Select-Object -ExpandProperty OwningProcess -Unique)
    $known = @()
    $forward = '\s-L\s+"?(?:127\.0\.0\.1:)?{0}:(?:xlogin2?\.comp\.nus\.edu\.sg):22"?(?:\s|$)' -f $Port
    foreach ($owner in $owners) {
        $process = Get-CimInstance Win32_Process -Filter "ProcessId = $owner"
        if ($process.Name -ne 'ssh.exe' -or $process.CommandLine -notmatch '\s-N(?:\s|$)' -or
            $process.CommandLine -notmatch $forward -or
            $process.CommandLine -notmatch '\s(?:hsai-bastion|[\w.-]+@sjump\.comp\.nus\.edu\.sg)(?:\s|$)') {
            throw "Port $Port is held by an unknown listener (PID $owner)."
        }
        $known += Get-Process -Id $owner -ErrorAction SilentlyContinue
    }
    $known | Stop-Process -ErrorAction SilentlyContinue
}

function Test-NewTunnel {
    Assert-HsrlCredential
    $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
    $listener.Start()
    try { $testPort = $listener.LocalEndpoint.Port }
    finally { $listener.Stop() }

    $tunnel = New-WorkingTunnel -Port $testPort
    try {
        Write-Output "New tunnel verified on temporary port $testPort."
    }
    finally {
        $tunnel.Process | Stop-Process -ErrorAction SilentlyContinue
    }
}

if ($Probe) {
    if (-not (Test-Tunnel -Port 2222)) { throw 'NUS tunnel probe failed on port 2222.' }
    Write-Output 'NUS tunnel is ready on port 2222.'
    return
}

if ($Setup) {
    $secret = Read-Host -Prompt 'NUS jump host password' -AsSecureString
    try { $null = Set-HsrlSecret -Secret $secret }
    finally { $secret.Dispose() }
    Test-NewTunnel
    return
}

if ($Verify) {
    Test-NewTunnel
    return
}

$mutex = [Threading.Mutex]::new($false, 'Local\HSRL-NUS-Tunnel-2222')
$locked = $false
try {
    try { $locked = $mutex.WaitOne(35000) }
    catch [Threading.AbandonedMutexException] { $locked = $true }
    if (-not $locked) { throw 'Another HSRL tunnel recovery is still in progress.' }
    if (Test-Tunnel -Port 2222) {
        Write-Output 'NUS tunnel is already ready on port 2222.'
        return
    }
    Assert-HsrlCredential
    Stop-StaleTunnel -Port 2222
    $tunnel = New-WorkingTunnel -Port 2222
    Write-Output "NUS tunnel is ready on port 2222 (PID $($tunnel.Process.Id))."
}
finally {
    if ($locked) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
