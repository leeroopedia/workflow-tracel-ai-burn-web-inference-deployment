//! Model architecture definitions.
//!
//! Contains the CNN model and convolutional block used for MNIST digit classification.
//! The architecture is designed to be compact for efficient WASM deployment.

mod cnn;

pub use cnn::{ConvBlock, Model};
