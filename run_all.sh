#!/usr/bin/env bash
# One command: statistics, figures and tests on the REAL data log.
# Usage: bash run_all.sh [path/to/raw.jsonl]    (default: data/raw/real_run.jsonl)
set -euo pipefail
cd "$(dirname "$0")"
RAW="${1:-data/raw/real_run.jsonl}"
[ -f "$RAW" ] || { echo "MISSING: $RAW  (see docs/data_collection_and_provenance.md)"; exit 1; }
python src/process_data.py --raw "$RAW" --require-real
python src/visualize.py --raw "$RAW" --require-real
python -m unittest discover -s tests
python src/make_paper_numbers.py
echo "DONE: data/processed/metrics_summary.csv, reports/figures/*, paper/results_macros.tex"
