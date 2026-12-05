# Adapted from the Windows HSAI tunnel helper. The DPAPI file is shared by both tools.
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$script:NusHelperDir = Join-Path $projectRoot 'runs\nus-tunnel'
if ($script:NusHelperDir -notmatch '^[\x20-\x7E]+$') {
    $script:NusHelperDir = Join-Path $env:ProgramData 'HSRL\nus-tunnel'
}
$script:NusHelperExe = Join-Path $script:NusHelperDir 'hsrl-askpass.exe'
$script:NusCredential = Join-Path $env:LOCALAPPDATA 'HSAI\tunnel.cred'

function Get-HsrlTunnelPaths {
    return [pscustomobject]@{
        HelperDir = $script:NusHelperDir
        CredPath = $script:NusCredential
    }
}

function Assert-HsrlCredential {
    if (-not (Test-Path -LiteralPath $script:NusCredential -PathType Leaf)) {
        throw 'No registered Windows credential. Run tools/nus/tunnel.ps1 -Setup interactively.'
    }
}

function Build-HsrlAskPass {
    if ($script:NusHelperExe -notmatch '^[\x20-\x7E]+$') {
        throw 'Windows OpenSSH requires an ASCII path for the askpass executable.'
    }
    $null = New-Item -ItemType Directory -Path $script:NusHelperDir -Force
    $source = Get-Item -LiteralPath $PSCommandPath
    $existing = Get-Item -LiteralPath $script:NusHelperExe -ErrorAction SilentlyContinue
    if ($existing -and $existing.LastWriteTimeUtc -ge $source.LastWriteTimeUtc) {
        return $existing.FullName
    }
    $program = @'
using System;
using System.IO;
using System.Security.Cryptography;

public class HsrlAskPass
{
    public static int Main()
    {
        string path = Environment.GetEnvironmentVariable("HSAI_TUNNEL_CRED");
        if (String.IsNullOrEmpty(path)) return 2;
        byte[] secret = null;
        try
        {
            secret = ProtectedData.Unprotect(File.ReadAllBytes(path), null, DataProtectionScope.CurrentUser);
            using (Stream output = Console.OpenStandardOutput())
            {
                output.Write(secret, 0, secret.Length);
                output.Flush();
            }
            return 0;
        }
        catch (Exception)
        {
            Console.Error.WriteLine("NUS askpass could not use the registered Windows credential.");
            return 3;
        }
        finally
        {
            if (secret != null) Array.Clear(secret, 0, secret.Length);
        }
    }
}
'@
    $assembly = Join-Path $script:NusHelperDir (([guid]::NewGuid().ToString('N')) + '.exe')
    try {
        Add-Type -TypeDefinition $program -OutputAssembly $assembly -OutputType ConsoleApplication `
            -ReferencedAssemblies 'System.dll', 'System.Security.dll'
        Move-Item -LiteralPath $assembly -Destination $script:NusHelperExe -Force
    }
    finally {
        Remove-Item -LiteralPath $assembly -ErrorAction SilentlyContinue
    }
    return $script:NusHelperExe
}

function Set-HsrlSecret([Security.SecureString]$Secret) {
    if ($Secret.Length -eq 0) { throw 'The password is empty.' }
    Add-Type -AssemblyName System.Security
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($Secret)
    $unicode = New-Object byte[] ($Secret.Length * 2)
    $utf8 = $null
    try {
        [Runtime.InteropServices.Marshal]::Copy($bstr, $unicode, 0, $unicode.Length)
        $utf8 = [Text.Encoding]::Convert([Text.Encoding]::Unicode, [Text.Encoding]::UTF8, $unicode)
        $blob = [Security.Cryptography.ProtectedData]::Protect(
            $utf8, $null, [Security.Cryptography.DataProtectionScope]::CurrentUser)
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
        [Array]::Clear($unicode, 0, $unicode.Length)
        if ($utf8) { [Array]::Clear($utf8, 0, $utf8.Length) }
    }
    $directory = Split-Path -Parent $script:NusCredential
    $null = New-Item -ItemType Directory -Path $directory -Force
    $pending = Join-Path $directory ([guid]::NewGuid().ToString('N') + '.tmp')
    try {
        [IO.File]::WriteAllBytes($pending, $blob)
        $user = [Security.Principal.WindowsIdentity]::GetCurrent().Name
        & icacls $pending /inheritance:r /grant:r "${user}:(M)" | Out-Null
        if ($LASTEXITCODE -ne 0) { throw 'Could not secure the Windows credential file.' }
        if (Test-Path -LiteralPath $script:NusCredential) {
            # Legacy enrollment granted only read/write, which prevents atomic replacement.
            & icacls $script:NusCredential /inheritance:r /grant:r "${user}:(M)" | Out-Null
            if ($LASTEXITCODE -ne 0) { throw 'Could not update the legacy credential permissions.' }
            [IO.File]::Replace($pending, $script:NusCredential, [NullString]::Value)
        }
        else {
            [IO.File]::Move($pending, $script:NusCredential)
        }
    }
    finally {
        [Array]::Clear($blob, 0, $blob.Length)
        Remove-Item -LiteralPath $pending -ErrorAction SilentlyContinue
    }
}
