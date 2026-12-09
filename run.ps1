<#
.SYNOPSIS
  Aurora Chatbot task runner for Windows (PowerShell equivalent of the Makefile).

.EXAMPLE
  .\run.ps1 install     # install runtime dependencies + the package (editable)
  .\run.ps1 dev         # install dev/test dependencies too
  .\run.ps1 check       # validate config, persona, knowledge base, database
  .\run.ps1 run         # start the server on http://127.0.0.1:8000 (uses AURORA_LLM_BACKEND, default openai;
                        #   set OPENAI_API_KEY / OPENAI_BASE_URL / AURORA_OPENAI_MODEL, or ANTHROPIC_API_KEY with backend=anthropic)
  .\run.ps1 demo        # start the server with the offline demo backend (no API key)
  .\run.ps1 chat        # terminal chat using the same engine
  .\run.ps1 test        # run the pytest suite
  .\run.ps1 pdf         # build docs\Aurora_Chatbot_Guide.pdf
  .\run.ps1 docker-up   # docker compose up -d --build
#>
param(
  [Parameter(Position = 0)]
  [ValidateSet("help", "install", "dev", "check", "run", "demo", "chat", "test", "pdf", "docker-build", "docker-up", "docker-down", "clean")]
  [string]$Task = "help"
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
$py = if ($env:PYTHON) { $env:PYTHON } else { "python" }
$env:PYTHONPATH = (Join-Path $PSScriptRoot "src")

switch ($Task) {
  "help"         { Get-Help $MyInvocation.MyCommand.Path -Detailed }
  "install"      { & $py -m pip install -r requirements.txt; if ($?) { & $py -m pip install -e . --no-deps } }
  "dev"          { & $py -m pip install -r requirements-dev.txt; if ($?) { & $py -m pip install -e . --no-deps } }
  "check"        { & $py -m aurora check }
  "run"          { if ((-not $env:AURORA_LLM_BACKEND -or $env:AURORA_LLM_BACKEND -eq "openai") -and -not ($env:OPENAI_API_KEY -or $env:AURORA_OPENAI_API_KEY) -and -not (Test-Path .env)) { Write-Warning "No API key set: set `$env:OPENAI_API_KEY (and OPENAI_BASE_URL / AURORA_OPENAI_MODEL for Groq, Gemini, OpenRouter) or run .\run.ps1 demo. See README." }; & $py -m aurora serve }
  "demo"         { $env:AURORA_LLM_BACKEND = "demo"; & $py -m aurora serve }
  "chat"         { & $py -m aurora chat }
  "test"         { & $py -m pytest -q }
  "pdf"          { & $py docs/build_pdf.py }
  "docker-build" { docker compose build }
  "docker-up"    { docker compose up -d --build }
  "docker-down"  { docker compose down }
  "clean"        { Remove-Item -Recurse -Force -ErrorAction SilentlyContinue .pytest_cache, build, dist, src\aurora_chatbot.egg-info }
}
exit $LASTEXITCODE
