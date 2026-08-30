#!/bin/bash
# Download PolymerTL datasets and embeddings from Google Drive.
# Requires: pip install gdown

set -e

# Check for gdown
if ! command -v gdown &> /dev/null; then
    echo "gdown not found. Installing with pip..."
    pip install gdown
fi

mkdir -p data/datasets data/embeddings data/raw

# --- Final dataset (copolymers, homopolymers, fingerprint mappings) ---
echo "Downloading final dataset..."
gdown --id "17aDPxsuEtF1i4NDhrC9DSWgb12YGoBnl" -O "final_dataset.zip"
unzip -o "final_dataset.zip" -d data/datasets
rm "final_dataset.zip"
echo "Final dataset downloaded to data/datasets/"

# --- Raw data collection ---
echo "Downloading raw data collection..."
gdown --id "1Ldz9qyPMyD8kYtxDx_p2tjo2x3Kj977j" -O "data_collect.zip"
unzip -o "data_collect.zip" -d data/raw
rm "data_collect.zip"
echo "Raw data downloaded to data/raw/"

echo ""
echo "Done! Place embedding files (chemberta.csv, etc.) in data/embeddings/"
