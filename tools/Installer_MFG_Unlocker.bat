@echo off
setlocal
title MFG Unlocker pour ArmOptiScaler

rem Telecharge la derniere version officielle de MFG Unlocker (github.com/dashdogy/MFG-Unlocker)
rem et l'installe comme plugin d'OptiScaler : OptiScaler\plugins\MFGUnlocker.asi

set "HERE=%~dp0"
set "PLUGINS=%HERE%OptiScaler\plugins"
set "WORK=%TEMP%\mfgunlocker_%RANDOM%"

echo ==========================================
echo  MFG Unlocker - installation dans OptiScaler
echo ==========================================
echo.
echo Source : https://github.com/dashdogy/MFG-Unlocker (licence MIT + notices tierces)
echo.
echo [1] Installer ou mettre a jour MFG Unlocker
echo [2] Desinstaller MFG Unlocker
echo.
choice /c 12 /n /m "Ton choix (1 ou 2) : "
if errorlevel 2 goto remove

if not exist "%PLUGINS%" mkdir "%PLUGINS%"
mkdir "%WORK%" 2>nul

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference='Stop';" ^
  "$r = Invoke-RestMethod -Uri 'https://api.github.com/repos/dashdogy/MFG-Unlocker/releases/latest' -Headers @{ 'User-Agent' = 'ArmOptiScaler' };" ^
  "$a = $r.assets | Where-Object { $_.name -match '^MFGUnlocker.*\.zip$' } | Select-Object -First 1;" ^
  "if (-not $a) { throw 'Pas de zip MFGUnlocker dans la derniere version' };" ^
  "Write-Host ('Version trouvee : ' + $r.tag_name + ' (' + $a.name + ')');" ^
  "$zip = Join-Path '%WORK%' $a.name;" ^
  "Invoke-WebRequest -Uri $a.browser_download_url -OutFile $zip -Headers @{ 'User-Agent' = 'ArmOptiScaler' };" ^
  "Expand-Archive -LiteralPath $zip -DestinationPath '%WORK%\x' -Force;" ^
  "$dll = Get-ChildItem -Path '%WORK%\x' -Recurse -Filter 'MFGUnlocker.dll' | Select-Object -First 1;" ^
  "if (-not $dll) { throw 'MFGUnlocker.dll introuvable dans le zip' };" ^
  "Copy-Item $dll.FullName (Join-Path '%PLUGINS%' 'MFGUnlocker.asi') -Force;" ^
  "Get-ChildItem -Path '%WORK%\x' -Recurse -Include 'LICENSE*','NOTICE*' | ForEach-Object { Copy-Item $_.FullName (Join-Path '%PLUGINS%' ('MFGUnlocker_' + $_.Name)) -Force };" ^
  "$ini = Join-Path '%HERE%' 'OptiScaler.ini';" ^
  "if (Test-Path $ini) { $t = Get-Content -Raw $ini; $t = $t -replace '(?m)^LoadAsiPlugins=.*$', 'LoadAsiPlugins=true'; Set-Content -NoNewline -Path $ini -Value $t };" ^
  "Write-Host 'OK : MFGUnlocker.asi installe dans OptiScaler\plugins'"
if errorlevel 1 (
  echo.
  echo ERREUR : l'installation a echoue. Verifie ta connexion internet et reessaie.
  rmdir /s /q "%WORK%" 2>nul
  pause
  exit /b 1
)
rmdir /s /q "%WORK%" 2>nul
echo.
echo Termine. Dans le jeu : menu OptiScaler (Inser) ^> Frame Generation ^> FG Output = DLSSG,
echo puis l'onglet "MFG Unlocker" pour le multiplicateur et le modele DLSS-G (A, B ou C).
echo.
pause
exit /b 0

:remove
del /q "%PLUGINS%\MFGUnlocker.asi" 2>nul
del /q "%PLUGINS%\MFGUnlocker_*" 2>nul
echo MFG Unlocker supprime.
pause
exit /b 0
