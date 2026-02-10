#!/usr/bin/env bash
#
# Build the Rust crate as a WASM package for browser deployment.
#
# Usage:
#   ./scripts/build-wasm.sh [backend]
#
# Arguments:
#   backend  - "ndarray" (default, CPU) or "wgpu" (GPU via WebGPU)
#
# Output:
#   web/pkg/  - Directory containing .wasm binary and JS glue code
#
# Prerequisites:
#   - Rust toolchain with wasm32-unknown-unknown target
#   - wasm-pack (will be installed automatically if missing)

set -euo pipefail

BACKEND="${1:-ndarray}"

echo "==> Building WASM package with backend: ${BACKEND}"

# Add wasm32 target for compiler
rustup target add wasm32-unknown-unknown

# Install wasm-pack if not available
if ! command -v wasm-pack &> /dev/null; then
    echo "==> wasm-pack not found. Installing..."
    cargo install wasm-pack
fi

# Set optimization flags for smaller, faster WASM output
export RUSTFLAGS="-C embed-bitcode=yes -C codegen-units=1 -C opt-level=3 --cfg web_sys_unstable_apis --cfg getrandom_backend=\"wasm_js\""

# Build the WASM package into web/pkg/
mkdir -p web/pkg
wasm-pack build \
    --out-dir web/pkg \
    --release \
    --target web \
    --no-typescript \
    --no-default-features \
    --features "${BACKEND}"

echo "==> WASM build complete. Output in web/pkg/"
echo "==> Bundle contents:"
ls -lh web/pkg/*.wasm 2>/dev/null || echo "    (no .wasm files found)"
