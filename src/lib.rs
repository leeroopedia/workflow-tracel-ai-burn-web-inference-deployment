//! # Burn Web Inference
//!
//! Compile trained Burn deep learning models to WebAssembly for browser-based inference.
//!
//! This crate provides:
//! - A CNN model architecture for MNIST digit classification
//! - Backend selection (NdArray CPU or WGPU/WebGPU GPU)
//! - Model weight loading from embedded binary data
//! - A `wasm-bindgen` interface for calling inference from JavaScript

#![cfg_attr(not(test), no_std)]

pub mod model;
pub mod inference;
pub mod wasm;

extern crate alloc;
