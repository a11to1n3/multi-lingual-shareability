#!/bin/bash
# Run the full cross-linguistic topological invariance experiment

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="/home/duypham/Documents/Multi/.venv/bin/python"

echo "=== Step 1: Extract representations ==="
$VENV "$SCRIPT_DIR/extract_representations.py"

echo ""
echo "=== Step 2: Compute topology ==="
$VENV "$SCRIPT_DIR/compute_topology.py"

echo ""
echo "=== Step 3: Analyze invariance ==="
$VENV "$SCRIPT_DIR/analyze_invariance.py"

echo ""
echo "=== Done ==="
echo "Results in: $SCRIPT_DIR/results/"
