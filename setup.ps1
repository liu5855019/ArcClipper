$ErrorActionPreference = "Stop"

python -m venv .venv
& .\.venv\Scripts\Activate.ps1

Write-Host "Setting up development environment..."

Write-Host "Installing dependencies..."
pip install -r requirements.txt

Write-Host "Setup complete! Activate with: .venv\Scripts\activate"
