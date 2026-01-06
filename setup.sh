#!/bin/bash
#
# Setup script for MobileCLIP2-S4 conversion pipeline
#
# This script creates a Python virtual environment and installs all dependencies.
#

set -e

echo "=========================================="
echo "MobileCLIP2-S4 Conversion Pipeline Setup"
echo "=========================================="
echo

# Check Python version
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 not found. Please install Python 3.9+"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo "Found Python $PYTHON_VERSION"

# Create virtual environment
if [ -d "venv" ]; then
    echo "Virtual environment already exists"
else
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "Installing dependencies..."
pip install -r requirements.txt

# Install ml-mobileclip from GitHub
echo "Installing ml-mobileclip from Apple's GitHub..."
pip install git+https://github.com/apple/ml-mobileclip.git

echo
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo
echo "To activate the environment:"
echo "  source venv/bin/activate"
echo
echo "To run the conversion pipeline:"
echo "  cd scripts"
echo "  python convert_all.py"
echo
