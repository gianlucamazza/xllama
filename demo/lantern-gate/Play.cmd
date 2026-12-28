@echo off
setlocal
if "%~1"=="" (
    start "" "%~dp0xllama-lantern-gate.exe" --standalone
) else (
    start "" "%~dp0xllama-lantern-gate.exe" --standalone --model "%~f1"
)
