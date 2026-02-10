//! CNN model for MNIST digit classification.
//!
//! A compact convolutional neural network with two convolutional blocks followed
//! by fully connected layers. Total parameters: ~260,810.
//!
//! Architecture:
//!   Input (28x28x1)
//!   -> ConvBlock(1->64, 3x3, BatchNorm, ReLU, MaxPool2x2) -> [batch, 64, 13, 13]
//!   -> ConvBlock(64->64, 3x3, BatchNorm, ReLU, MaxPool2x2) -> [batch, 64, 5, 5]
//!   -> Flatten -> Linear(1600, 128) -> GELU -> Dropout
//!   -> Linear(128, 128) -> GELU -> Dropout
//!   -> Linear(128, 10) -> logits

use burn::{
    nn::{
        BatchNorm, PaddingConfig2d,
        pool::{MaxPool2d, MaxPool2dConfig},
    },
    prelude::*,
};

/// Number of output classes (digits 0-9).
const NUM_CLASSES: usize = 10;

/// CNN model for MNIST inference.
///
/// Two convolutional blocks with batch normalization and max pooling,
/// followed by three fully connected layers with GELU activation and dropout.
#[derive(Module, Debug)]
pub struct Model<B: Backend> {
    conv1: ConvBlock<B>,
    conv2: ConvBlock<B>,
    dropout: nn::Dropout,
    fc1: nn::Linear<B>,
    fc2: nn::Linear<B>,
    fc3: nn::Linear<B>,
    activation: nn::Gelu,
}

impl<B: Backend> Model<B> {
    /// Create a new model with default architecture on the given device.
    ///
    /// # Arguments
    ///
    /// * `device` - The backend device for tensor placement.
    ///
    /// # Returns
    ///
    /// An initialized `Model<B>` ready for weight loading or inference.
    pub fn new(device: &B::Device) -> Self {
        let conv1 = ConvBlock::new([1, 64], [3, 3], device, true);
        let conv2 = ConvBlock::new([64, 64], [3, 3], device, true);
        let hidden_size = 64 * 5 * 5;
        let fc1 = nn::LinearConfig::new(hidden_size, 128).init(device);
        let fc2 = nn::LinearConfig::new(128, 128).init(device);
        let fc3 = nn::LinearConfig::new(128, NUM_CLASSES).init(device);
        let dropout = nn::DropoutConfig::new(0.25).init();

        Self {
            conv1,
            conv2,
            dropout,
            fc1,
            fc2,
            fc3,
            activation: nn::Gelu::new(),
        }
    }

    /// Run forward inference on a batch of images.
    ///
    /// # Arguments
    ///
    /// * `input` - A tensor of shape `[batch_size, 28, 28]` with normalized pixel values.
    ///
    /// # Returns
    ///
    /// Logits tensor of shape `[batch_size, 10]` (one score per digit class).
    pub fn forward(&self, input: Tensor<B, 3>) -> Tensor<B, 2> {
        let [batch_size, height, width] = input.dims();

        let x = input.reshape([batch_size, 1, height, width]).detach();
        let x = self.conv1.forward(x);
        let x = self.conv2.forward(x);

        let [batch_size, channels, height, width] = x.dims();
        let x = x.reshape([batch_size, channels * height * width]);

        let x = self.fc1.forward(x);
        let x = self.activation.forward(x);
        let x = self.dropout.forward(x);
        let x = self.fc2.forward(x);
        let x = self.activation.forward(x);
        let x = self.dropout.forward(x);

        self.fc3.forward(x)
    }
}

/// A convolutional block: Conv2d -> BatchNorm -> ReLU -> optional MaxPool2d.
#[derive(Module, Debug)]
pub struct ConvBlock<B: Backend> {
    conv: nn::conv::Conv2d<B>,
    norm: BatchNorm<B>,
    pool: Option<MaxPool2d>,
    activation: nn::Relu,
}

impl<B: Backend> ConvBlock<B> {
    /// Create a new convolutional block.
    ///
    /// # Arguments
    ///
    /// * `channels` - `[in_channels, out_channels]`
    /// * `kernel_size` - `[height, width]` of the convolution kernel
    /// * `device` - Backend device for tensor placement
    /// * `pool` - Whether to apply 2x2 max pooling after activation
    pub fn new(
        channels: [usize; 2],
        kernel_size: [usize; 2],
        device: &B::Device,
        pool: bool,
    ) -> Self {
        let conv = nn::conv::Conv2dConfig::new(channels, kernel_size)
            .with_padding(PaddingConfig2d::Valid)
            .init(device);
        let norm = nn::BatchNormConfig::new(channels[1]).init(device);
        let pool = if pool {
            Some(MaxPool2dConfig::new([2, 2]).with_strides([2, 2]).init())
        } else {
            None
        };

        Self {
            conv,
            norm,
            pool,
            activation: nn::Relu::new(),
        }
    }

    /// Run the convolutional block forward pass.
    ///
    /// # Arguments
    ///
    /// * `input` - A 4D tensor of shape `[batch, channels, height, width]`.
    ///
    /// # Returns
    ///
    /// Output tensor after convolution, normalization, activation, and optional pooling.
    pub fn forward(&self, input: Tensor<B, 4>) -> Tensor<B, 4> {
        let x = self.conv.forward(input);
        let x = self.norm.forward(x);
        let x = self.activation.forward(x);

        if let Some(pool) = &self.pool {
            pool.forward(x)
        } else {
            x
        }
    }
}
