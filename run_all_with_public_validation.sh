#!/bin/bash
set -e

echo "Creating Python virtual environment..."
python3 -m venv .venv

echo "Activating virtual environment..."
source .venv/bin/activate

echo "Upgrading pip..."
python -m pip install --upgrade pip

echo "Installing required packages..."
pip install -r requirements.txt

echo "Running internal 1,300-scenario validation..."
python scripts/run_all.py

echo "Creating sample public benchmark files..."
python scripts/create_sample_public_data.py

echo "Running public benchmark validation on sample files..."
python scripts/run_public_validation.py \
  --hotpotqa data/public_raw/sample_hotpotqa.json \
  --ragtruth data/public_raw/sample_ragtruth.jsonl \
  --sample-size 20

echo ""
echo "Done."
echo "Internal outputs:"
echo "  outputs/internal_1300_summary_metrics_ci.csv"
echo "  outputs/internal_1300_pvalue_comparisons.csv"
echo "Public outputs:"
echo "  outputs/public_real_summary_metrics_ci.csv"
echo "  outputs/public_real_pvalue_comparisons.csv"
echo "Reports:"
echo "  reports/final_validation_report.md"
echo "  reports/public_real_validation_report.md"
echo "  reports/validation_report.html"
