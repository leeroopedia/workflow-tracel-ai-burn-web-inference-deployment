//! Backend type alias and model loading logic.
//!
//! The `Backend` type is selected at compile time based on Cargo feature flags:
//! - `wgpu`: Uses the WGPU backend for WebGPU-accelerated inference
//! - `ndarray` (default): Uses the NdArray backend for CPU-only inference
//!
//! Model weights are embedded in the binary via `include_bytes!` and loaded
//! using Burn's `BinBytesRecorder`.

use crate::model::Model;
use burn::{
    module::Module,
    record::{BinBytesRecorder, FullPrecisionSettings, Recorder},
};

#[cfg(feature = "wgpu")]
use burn::backend::wgpu::{Wgpu, WgpuDevice, graphics::AutoGraphicsApi, init_setup_async};

/// Backend type alias — WGPU (GPU) when the `wgpu` feature is enabled.
#[cfg(feature = "wgpu")]
pub type Backend = Wgpu<f32, i32>;

/// Backend type alias — NdArray (CPU) when only the `ndarray` feature is enabled.
#[cfg(all(feature = "ndarray", not(feature = "wgpu")))]
pub type Backend = burn::backend::ndarray::NdArray<f32>;

/// Pre-trained model weights embedded at compile time.
///
/// The `model.bin` file should be placed at the crate root. It is serialized
/// using Burn's `BinBytesRecorder` format during the training phase.
static STATE_ENCODED: &[u8] = include_bytes!("../../model.bin");

/// Build the model and load pre-trained weights.
///
/// This function is `async` because the WGPU backend requires asynchronous
/// initialization of the graphics adapter. For the NdArray backend, the async
/// wrapper has no meaningful overhead.
///
/// # Returns
///
/// A `Model<Backend>` with loaded weights, ready for inference.
///
/// # Panics
///
/// Panics if the model binary cannot be decoded (e.g., corrupted or mismatched architecture).
pub async fn build_and_load_model() -> Model<Backend> {
    #[cfg(feature = "wgpu")]
    init_setup_async::<AutoGraphicsApi>(&WgpuDevice::default(), Default::default()).await;

    let model: Model<Backend> = Model::new(&Default::default());
    let record = BinBytesRecorder::<FullPrecisionSettings, &'static [u8]>::default()
        .load(STATE_ENCODED, &Default::default())
        .expect("Failed to decode model state");

    model.load_record(record)
}
