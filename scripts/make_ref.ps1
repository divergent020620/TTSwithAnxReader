Add-Type -AssemblyName System.Speech
$root = Split-Path -Parent $PSScriptRoot
$textPath = Join-Path $root 'voices\huihui_ref.txt'
$wavPath = Join-Path $root 'voices\huihui_ref.wav'
$text = Get-Content -Raw -Encoding UTF8 $textPath
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice('Microsoft Huihui Desktop')
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$s.SetOutputToWaveFile($wavPath, $fmt)
$s.Speak($text)
$s.Dispose()
Write-Output 'WAV_OK'
