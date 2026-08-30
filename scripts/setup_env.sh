#!/bin/bash
# Set up the PolymerTL development environment.
#
# Usage:
#   source scripts/setup_env.sh

set -e

ENV_NAME="polymertl"

echo "Setting up $ENV_NAME environment..."

# Option 1: pip install (recommended)
if command -v pip &> /dev/null; then
    pip install -e ".[all]"
    echo "Installed polymertl with all extras."
fi

# Option 2: conda (if pip install is not suitable)
# conda create -n $ENV_NAME python=3.11 -y
# conda activate $ENV_NAME
# pip install -e ".[all]"

echo ""
echo "Environment ready. Run tests with: make test"
echo "Run linting with: make lint"
