//! Backend selection and model weight loading.
//!
//! This module handles:
//! - Compile-time backend selection via Cargo feature flags (`wgpu` or `ndarray`)
//! - Embedding pre-trained model weights into the WASM binary at compile time
//! - Asynchronous model initialization (required for WebGPU setup)

mod state;

pub use state::{Backend, build_and_load_model};
