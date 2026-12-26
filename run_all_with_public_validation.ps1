Write-Host "Creating Python virtual environment..."
python -m venv .venv

Write-Host "Activating virtual environment..."
.\.venv\Scripts\Activate.ps1

Write-Host "Upgrading pip..."
python -m pip install --upgrade pip

Write-Host "Installing required packages..."
pip install -r requirements.txt

Write-Host "Running internal 1,300-scenario validation..."
python scripts\run_all.py

Write-Host "Creating sample public benchmark files..."
python scripts\create_sample_public_data.py

Write-Host "Running public benchmark validation on sample files..."
python scripts\run_public_validation.py --hotpotqa data\public_raw\sample_hotpotqa.json --ragtruth data\public_raw\sample_ragtruth.jsonl --sample-size 20

Write-Host ""
Write-Host "Done."
Write-Host "Internal outputs:"
Write-Host "  outputs\internal_1300_summary_metrics_ci.csv"
Write-Host "  outputs\internal_1300_pvalue_comparisons.csv"
Write-Host "Public outputs:"
Write-Host "  outputs\public_real_summary_metrics_ci.csv"
Write-Host "  outputs\public_real_pvalue_comparisons.csv"
Write-Host "Reports:"
Write-Host "  reports\final_validation_report.md"
Write-Host "  reports\public_real_validation_report.md"
Write-Host "  reports\validation_report.html"
