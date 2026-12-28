#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "Starting Snake Lens for all devices..."
python3 serve.py
