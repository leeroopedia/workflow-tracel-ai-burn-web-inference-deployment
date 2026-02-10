#!/usr/bin/env bash
#
# Start a local HTTP server to test the WASM inference demo.
#
# Usage:
#   ./scripts/serve.sh [port]
#
# Arguments:
#   port  - HTTP port (default: 8000)
#
# Prerequisites:
#   - python3
#   - WASM package built via ./scripts/build-wasm.sh
#
# Then open http://localhost:8000/ in your browser.

set -euo pipefail

PORT="${1:-8000}"

# Check for python3
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 is required to run the HTTP server."
    echo "Install it via your package manager (e.g., apt install python3)."
    exit 1
fi

# Check that the WASM package exists
if [ ! -d "web/pkg" ]; then
    echo "Error: web/pkg/ directory not found."
    echo "Run ./scripts/build-wasm.sh first to build the WASM package."
    exit 1
fi

echo "==> Starting HTTP server on port ${PORT}"
echo "==> Open http://localhost:${PORT}/ in your browser"
echo "==> Press Ctrl+C to stop"
echo ""

cd web
python3 -m http.server "${PORT}"
