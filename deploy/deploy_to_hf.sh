#!/bin/bash
# ============================================================================
# Deploy PLN TerraMind Demo to Hugging Face Spaces
# ============================================================================
#
# Prerequisites:
#   1. Create a HF account at https://huggingface.co
#   2. Create a new Space:
#      - Go to https://huggingface.co/new-space
#      - Name: terajana-demo
#      - SDK: Docker
#      - Visibility: Public
#   3. Create an access token:
#      - Go to https://huggingface.co/settings/tokens
#      - Create a token with "Write" permission
#   4. Install huggingface-hub:
#      pip install huggingface-hub
#   5. Login:
#      huggingface-cli login
#
# Usage:
#   bash deploy/deploy_to_hf.sh <your-hf-username>
#
# Example:
#   bash deploy/deploy_to_hf.sh kuntumseroja
# ============================================================================

set -e

HF_USER="${1:?Usage: bash deploy/deploy_to_hf.sh <hf-username>}"
SPACE_NAME="terajana-demo"
REPO_URL="https://huggingface.co/spaces/${HF_USER}/${SPACE_NAME}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
DEPLOY_DIR="${SCRIPT_DIR}/hf-spaces"
TEMP_DIR=$(mktemp -d)

echo "=============================================="
echo "  PLN TerraMind -> Hugging Face Spaces"
echo "=============================================="
echo "  HF User  : ${HF_USER}"
echo "  Space    : ${SPACE_NAME}"
echo "  Space URL: ${REPO_URL}"
echo "  Temp dir : ${TEMP_DIR}"
echo "=============================================="

# Clone the HF Space repo
echo ""
echo "[1/5] Cloning HF Space repo..."
git clone "${REPO_URL}" "${TEMP_DIR}" 2>/dev/null || {
    echo "  Could not clone. Make sure the Space exists at:"
    echo "  ${REPO_URL}"
    echo ""
    echo "  Create it at: https://huggingface.co/new-space"
    echo "  Settings: Name=${SPACE_NAME}, SDK=Docker, Public"
    rm -rf "${TEMP_DIR}"
    exit 1
}

# Copy deployment files
echo "[2/5] Copying deployment files..."

# HF Space config files
cp "${DEPLOY_DIR}/Dockerfile" "${TEMP_DIR}/"
cp "${DEPLOY_DIR}/requirements.txt" "${TEMP_DIR}/"
cp "${DEPLOY_DIR}/README.md" "${TEMP_DIR}/"
mkdir -p "${TEMP_DIR}/.streamlit"
cp "${DEPLOY_DIR}/.streamlit/config.toml" "${TEMP_DIR}/.streamlit/"

# Application code
cp -r "${PROJECT_ROOT}/pln_demo" "${TEMP_DIR}/"
rm -rf "${TEMP_DIR}/pln_demo/__pycache__" "${TEMP_DIR}/pln_demo/demo_output" "${TEMP_DIR}/pln_demo/output"

# Data files (Indonesia satellite data only — keeps image small)
mkdir -p "${TEMP_DIR}/demo_data/indonesia"
cp "${PROJECT_ROOT}/demo_data/indonesia/"*.tif "${TEMP_DIR}/demo_data/indonesia/"

# Config files
mkdir -p "${TEMP_DIR}/configs"
cp "${PROJECT_ROOT}/configs/pln_"*.yaml "${TEMP_DIR}/configs/"

# Examples directory (needed by app.py for generic examples)
if [ -d "${PROJECT_ROOT}/examples" ]; then
    cp -r "${PROJECT_ROOT}/examples" "${TEMP_DIR}/"
fi

# Notebooks directory (referenced by pln_analysis.py sys.path)
mkdir -p "${TEMP_DIR}/notebooks"

echo "  Copied files:"
find "${TEMP_DIR}" -type f | grep -v ".git/" | wc -l | xargs echo "    Total files:"
du -sh "${TEMP_DIR}" | cut -f1 | xargs echo "    Total size:"

# Commit and push
echo "[3/5] Staging files..."
cd "${TEMP_DIR}"
git add -A

echo "[4/5] Committing..."
git commit -m "Deploy PLN TerraMind demo with 5 Indonesia satellite sites

- Streamlit dashboard with interactive map and analysis
- Real Sentinel-2 L2A data: Aceh, Sumbar, Jabar, Suralaya, Paiton
- TerraMind AI: vegetation, flood, land use, terrain analysis
- Docker-based deployment with CPU PyTorch" 2>/dev/null || {
    echo "  No changes to commit."
}

echo "[5/5] Pushing to Hugging Face..."
git push origin main 2>&1

echo ""
echo "=============================================="
echo "  DEPLOYED SUCCESSFULLY!"
echo "=============================================="
echo ""
echo "  Your Space will be available at:"
echo "  https://huggingface.co/spaces/${HF_USER}/${SPACE_NAME}"
echo ""
echo "  Build takes 5-15 minutes for the first time."
echo "  Check build logs at:"
echo "  https://huggingface.co/spaces/${HF_USER}/${SPACE_NAME}/logs/build"
echo ""
echo "=============================================="

# Cleanup
rm -rf "${TEMP_DIR}"
