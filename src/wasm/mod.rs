//! WASM-bindgen interface for browser-based inference.
//!
//! Exposes the `Mnist` struct to JavaScript. The `inference` method accepts
//! a `&[f32]` slice of 784 pixel values (28x28 image) and returns a
//! `js_sys::Array` of 10 softmax probabilities.

mod interface;

pub use interface::Mnist;
