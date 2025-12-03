#!/bin/bash

echo "=============================================="
echo "   Creating Python 3.12 Virtual Environment..."
echo "=============================================="

python3.12 -m venv venv

echo
echo "----------------------------------------------"
echo " Activating Virtual Environment..."
echo "----------------------------------------------"

source venv/bin/activate

echo
echo "----------------------------------------------"
echo " Upgrading pip, setuptools, wheel..."
echo "----------------------------------------------"

python -m pip install --upgrade pip setuptools wheel

echo
echo "----------------------------------------------"
echo " Installing Python 3.12 Compatible ML Packages..."
echo "----------------------------------------------"

pip install pandas==2.2.2 numpy==1.26.4 scikit-learn==1.4.2 imbalanced-learn==0.12.0

echo
echo "=============================================="
echo " Setup Complete! Environment Ready"
echo "=============================================="
