# Burn Web Inference Deployment

> Compile trained Burn deep learning models to WebAssembly for real-time, browser-based inference with optional WebGPU GPU acceleration.

## Overview

### What is this?

This project takes a trained neural network built with the [Burn](https://github.com/tracel-ai/burn) deep learning framework and packages it as a WebAssembly (WASM) module that runs directly in web browsers. Users can draw digits on a canvas and get instant predictions — all computation happens client-side with no server needed.

### Why use this?

Deploying ML models for browser inference typically requires large JavaScript runtimes (TensorFlow.js, ONNX Runtime JS). Burn's Rust-to-WASM approach produces much smaller bundles because the compiler only includes code the model actually uses. For this MNIST demo, the entire inference engine (model weights + all computation code) fits in under 2 MB, compared to multi-megabyte downloads for JS-based alternatives.

### When to use this?

Use this workflow when you need:
- **Low-latency predictions** without server round-trips
- **Privacy-preserving inference** where data never leaves the user's device
- **Offline-capable ML** that works without network connectivity
- **Minimal bundle size** compared to JavaScript ML runtimes

**Example use cases:**
- Interactive digit/character recognition in educational apps
- Client-side image classification for photo tagging
- On-device anomaly detection in IoT dashboards
- Real-time gesture recognition in browser games

---

## Quick Start

### Prerequisites

- [Rust](https://rustup.rs/) (stable toolchain)
- [wasm-pack](https://rustwasm.github.io/wasm-pack/installer/) (`cargo install wasm-pack`)
- Python 3 (for the local HTTP server)
- A pre-trained `model.bin` file (place at the project root)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-tracel-ai-burn-web-inference-deployment.git
cd workflow-tracel-ai-burn-web-inference-deployment
```

### Build and Run

```bash
# Build the WASM package (use "ndarray" for CPU or "wgpu" for WebGPU)
./scripts/build-wasm.sh ndarray

# Start the local development server
./scripts/serve.sh

# Open http://localhost:8000/ in your browser
```

---

## Project Structure

```
workflow-tracel-ai-burn-web-inference-deployment/
├── README.md                    # This file
├── Cargo.toml                   # Rust package manifest with WASM dependencies
├── model.bin                    # Pre-trained model weights (embedded at compile time)
├── .gitignore
├── config/
│   └── build_config.toml        # Build parameter documentation
├── src/                         # Rust source code
│   ├── lib.rs                   # Crate root with module declarations
│   ├── model/
│   │   ├── mod.rs               # Model module exports
│   │   └── cnn.rs               # CNN architecture (Conv2d, BatchNorm, Linear)
│   ├── inference/
│   │   ├── mod.rs               # Inference module exports
│   │   └── state.rs             # Backend selection and model weight loading
│   └── wasm/
│       ├── mod.rs               # WASM module exports
│       └── interface.rs         # wasm-bindgen JavaScript interface
├── web/                         # Web frontend
│   ├── index.html               # Demo page with drawing canvas and chart
│   └── js/
│       └── image_utils.js       # Image preprocessing (crop, scale, grayscale)
└── scripts/
    ├── build-wasm.sh            # WASM compilation script
    └── serve.sh                 # Local HTTP development server
```

**Why this structure?**

This is an inference/serving workflow, so the code is organized around three concerns:
- **`src/model/`** — The neural network architecture (what computes predictions)
- **`src/inference/`** — Backend selection and weight loading (how the model is initialized)
- **`src/wasm/`** — The JavaScript interop boundary (how the browser calls the model)
- **`web/`** — The browser frontend (what the user interacts with)

---

## Configuration

### Backend Selection

The inference backend is selected at **compile time** via Cargo feature flags:

| Backend | Feature Flag | Description | Browser Support |
|---------|-------------|-------------|-----------------|
| NdArray | `ndarray` (default) | CPU-only, pure Rust computation | All modern browsers |
| WGPU | `wgpu` | GPU-accelerated via WebGPU | Chrome 113+, Edge 113+, Firefox (flag) |

```bash
# CPU backend (default, universal compatibility)
./scripts/build-wasm.sh ndarray

# GPU backend (requires WebGPU support)
./scripts/build-wasm.sh wgpu
```

### Model Normalization

Input images are normalized using MNIST training statistics:

| Parameter | Value | Description |
|-----------|-------|-------------|
| Mean | `0.1307` | MNIST pixel mean |
| Std | `0.3081` | MNIST pixel standard deviation |

The normalization formula: `(pixel / 255 - 0.1307) / 0.3081`

### WASM Build Optimization

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `opt-level` | `3` | Maximum runtime performance |
| `lto` | `yes` | Smaller binary via cross-crate optimization |
| `codegen-units` | `1` | Better optimization (slower compile) |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare a Trained Model

Train a model using Burn's MNIST training example or any compatible training pipeline. Export the trained weights using `BinBytesRecorder`:

```rust
use burn::record::{BinFileRecorder, FullPrecisionSettings};

// After training:
model
    .save_file("model", &BinFileRecorder::<FullPrecisionSettings>::new())
    .expect("Failed to save model");
```

Place the resulting `model.bin` at the project root.

#### 2. Build the WASM Package

```bash
./scripts/build-wasm.sh ndarray
```

This produces `web/pkg/` containing:
- `burn_web_inference_bg.wasm` — The compiled WASM binary
- `burn_web_inference.js` — JavaScript glue code for loading the module

#### 3. Integrate with Your Web App

Import the WASM module in your JavaScript:

```javascript
import init, { Mnist } from './pkg/burn_web_inference.js';

// Initialize the WASM module
await init();

// Create an inference instance
const mnist = new Mnist();

// Run inference on a 784-element Float32Array (28x28 grayscale image)
const probabilities = await mnist.inference(imageData);
// Returns: Array of 10 floats (softmax probabilities for digits 0-9)
```

#### 4. Serve the Application

The WASM file must be served over HTTP (not `file://`) due to browser security policies:

```bash
./scripts/serve.sh 8000
# Open http://localhost:8000/
```

For production, ensure your web server sets the correct MIME type:
- `.wasm` files → `application/wasm`

### Advanced Options

#### Custom Port

```bash
./scripts/serve.sh 3000
```

#### Production Deployment

For HTTPS deployment (required for WebGPU in production):

```bash
# Build with GPU backend
./scripts/build-wasm.sh wgpu

# Copy web/ directory to your web server's document root
cp -r web/ /var/www/html/mnist-demo/
```

---

## Model Architecture

| Layer | Type | Output Shape |
|-------|------|-------------|
| Input | — | [batch, 1, 28, 28] |
| ConvBlock 1 | Conv2d(3x3, 64ch) + BatchNorm + ReLU + MaxPool(2x2) | [batch, 64, 13, 13] |
| ConvBlock 2 | Conv2d(3x3, 64ch) + BatchNorm + ReLU + MaxPool(2x2) | [batch, 64, 5, 5] |
| Flatten | — | [batch, 1600] |
| FC 1 | Linear(1600, 128) + GELU + Dropout(0.25) | [batch, 128] |
| FC 2 | Linear(128, 128) + GELU + Dropout(0.25) | [batch, 128] |
| FC 3 | Linear(128, 10) | [batch, 10] |
| Output | Softmax | [batch, 10] |

Total parameters: **260,810**

---

## Development

### Project Dependencies

```bash
# Install Rust WASM target
rustup target add wasm32-unknown-unknown

# Install wasm-pack
cargo install wasm-pack
```

### Code Organization

- **Rust code** in `src/` follows Burn's module pattern (`#[derive(Module)]`)
- **JavaScript** in `web/js/` handles canvas interaction and image preprocessing
- **Build scripts** in `scripts/` automate the WASM compilation and serving

---

## References

- [Burn Deep Learning Framework](https://github.com/tracel-ai/burn)
- [Burn Book: WebAssembly](https://burn.dev/book/advanced/web-assembly.html)
- [wasm-pack Documentation](https://rustwasm.github.io/wasm-pack/)
- [wasm-bindgen Guide](https://rustwasm.github.io/wasm-bindgen/)
- [WebGPU Browser Support](https://caniuse.com/webgpu)
- [Rust and WebAssembly Book](https://rustwasm.github.io/docs/book/)

---

## License

This project is licensed under either of:

- [MIT License](https://opensource.org/licenses/MIT)
- [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

at your option.

Based on the [Burn MNIST inference web example](https://github.com/tracel-ai/burn/tree/main/examples/mnist-inference-web).
