//! JavaScript-facing inference interface via `wasm-bindgen`.
//!
//! The `Mnist` struct wraps the Burn model and provides:
//! - `new()` — constructor called from JavaScript with `new Mnist()`
//! - `inference(input)` — async method accepting a Float32Array of 784 pixel values,
//!   returning an Array of 10 prediction probabilities

#![allow(clippy::new_without_default)]

use alloc::string::String;
use js_sys::Array;

#[cfg(target_family = "wasm")]
use wasm_bindgen::prelude::*;

use crate::model::Model;
use crate::inference::{Backend, build_and_load_model};

use burn::tensor::Tensor;

/// Called on WASM module initialization to set up the panic hook.
///
/// This enables better error messages in the browser console when a Rust
/// panic occurs.
#[cfg_attr(target_family = "wasm", wasm_bindgen(start))]
pub fn start() {
    console_error_panic_hook::set_once();
}

/// MNIST inference wrapper exposed to JavaScript.
///
/// Holds an optional model that is lazily initialized on the first
/// inference call. This allows the WASM module to load quickly and
/// defer the (potentially async) model initialization.
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
pub struct Mnist {
    model: Option<Model<Backend>>,
}

#[cfg_attr(target_family = "wasm", wasm_bindgen)]
impl Mnist {
    /// Create a new `Mnist` instance.
    ///
    /// The model is not loaded until the first call to `inference()`.
    #[cfg_attr(target_family = "wasm", wasm_bindgen(constructor))]
    pub fn new() -> Self {
        console_error_panic_hook::set_once();
        Self { model: None }
    }

    /// Run inference on a 28x28 grayscale image.
    ///
    /// # Arguments
    ///
    /// * `input` - A Float32Array of 784 pixel values (0-255 range).
    ///
    /// # Returns
    ///
    /// An Array of 10 floats representing the softmax probability for each
    /// digit class (0-9), or an error string.
    ///
    /// # Normalization
    ///
    /// The input is normalized using MNIST training statistics:
    /// `(pixel / 255 - 0.1307) / 0.3081`
    pub async fn inference(&mut self, input: &[f32]) -> Result<Array, String> {
        if self.model.is_none() {
            self.model = Some(build_and_load_model().await);
        }

        let model = self.model.as_ref().unwrap();

        let device = Default::default();
        // Reshape from 1D array (784 values) to 3D tensor [batch=1, height=28, width=28]
        let input = Tensor::<Backend, 1>::from_floats(input, &device).reshape([1, 28, 28]);

        // Normalize: scale to [0,1] then standardize with MNIST mean/std
        // Values mean=0.1307, std=0.3081 from PyTorch MNIST example
        let input = ((input / 255) - 0.1307) / 0.3081;

        // Forward pass through the model
        let output: Tensor<Backend, 2> = model.forward(input);

        // Convert logits to probability distribution
        let output = burn::tensor::activation::softmax(output, 1);

        // Flatten [1, 10] tensor to JavaScript Array
        let output = output.into_data_async().await.unwrap();

        let array = Array::new();
        for value in output.iter::<f32>() {
            array.push(&value.into());
        }

        Ok(array)
    }
}
