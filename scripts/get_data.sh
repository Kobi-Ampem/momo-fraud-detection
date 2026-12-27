#!/usr/bin/env bash
# Download PaySim (ealaxi/paysim1, CC BY-SA 4.0) from Kaggle into data/. Needs a Kaggle API
# token (~/.kaggle/access_token or kaggle.json).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
kaggle datasets download -d ealaxi/paysim1 -p data --unzip
mv data/PS_20174392719_1491204439457_log.csv data/paysim.csv
