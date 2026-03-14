#!/usr/bin/env bash
# setup.sh — one-shot environment setup for PINN-GRN
# Run from the project root:
#   bash setup.sh

set -e

PYTHON=${PYTHON:-python3}
VENV_DIR="$HOME/pinn_grn_env"

echo "=================================="
echo "  Physics-Informed GRN — Setup"
echo "=================================="

# Create venv outside project directory (avoids the colon-in-path issue)
echo "Creating venv at $VENV_DIR ..."
$PYTHON -m venv "$VENV_DIR"

PY="$VENV_DIR/bin/python"
PIP="$VENV_DIR/bin/pip"

echo "Upgrading pip..."
$PIP install --quiet --upgrade pip

echo "Installing dependencies..."
$PIP install torch numpy scipy matplotlib seaborn networkx scikit-learn pandas pyyaml tqdm jupyter ipykernel

echo ""
echo "✅  Setup complete!"
echo ""
echo "   Activate the environment:"
echo "     source $VENV_DIR/bin/activate"
echo ""
echo "   Then run the full pipeline:"
echo '     python main.py generate --n_genes 5 --n_timepoints 50 --noise 0.05'
echo '     python main.py train --epochs 2000 --lambda_physics 0.1'
echo '     python main.py evaluate --threshold 0.1'
echo '     python main.py visualize'
echo ""
echo "   Or launch the notebook:"
echo '     jupyter notebook notebooks/demo.ipynb'
