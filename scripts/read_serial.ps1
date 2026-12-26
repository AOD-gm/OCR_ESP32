param(
  [string]$Port = "COM5",
  [int]$Seconds = 10,
  [string]$OutFile = "",
  [switch]$Reset
)
# Doc log serial tu ESP32-S3. Neu -Reset: toggle DTR/RTS de reset board (co the can
# giu BOOT neu board khong tu vao bootloader, nhung reset thuong thi khong can).
$sp = [System.IO.Ports.SerialPort]::new($Port, 115200, [System.IO.Ports.Parity]::None, 8, [System.IO.Ports.StopBits]::One)
$sp.ReadTimeout = 200
$sp.DtrEnable = $false
$sp.RtsEnable = $false
$sp.Open()
if ($Reset) {
  $sp.DtrEnable = $true
  $sp.RtsEnable = $true
  Start-Sleep -Milliseconds 120
  $sp.DtrEnable = $false
  $sp.RtsEnable = $false
  Start-Sleep -Milliseconds 100
}
$sb = New-Object System.Text.StringBuilder
$sw = [System.Diagnostics.Stopwatch]::StartNew()
while ($sw.Elapsed.TotalSeconds -lt $Seconds) {
  try {
    $chunk = $sp.ReadExisting()
    if ($chunk) { [void]$sb.Append($chunk) }
  } catch {}
  Start-Sleep -Milliseconds 50
}
$sp.Close()
$text = $sb.ToString()
if ($OutFile) {
  $dir = Split-Path -Parent $OutFile
  if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
  [System.IO.File]::WriteAllText($OutFile, $text, [System.Text.Encoding]::UTF8)
}
Write-Output $text
