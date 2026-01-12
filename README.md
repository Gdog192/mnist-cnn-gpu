# MNIST CNN with GPU Support

A convolutional neural network (CNN) for handwritten digit classification on the MNIST dataset, optimized for GPU training on RTX 5090.

## Overview

This project implements a CNN classifier that achieves ~99% accuracy on the MNIST test set. It demonstrates core computer vision concepts including convolutional layers, pooling, and fully connected layers for image classification.

## Model Architecture

The CNN consists of:

1. **Convolutional Block 1**:
   - Conv2d: 1 → 32 channels, 3x3 kernel, padding=1
   - ReLU activation
   - MaxPool2d: 2x2, stride=2 (28x28 → 14x14)

2. **Convolutional Block 2**:
   - Conv2d: 32 → 64 channels, 3x3 kernel, padding=1
   - ReLU activation
   - MaxPool2d: 2x2, stride=2 (14x14 → 7x7)

3. **Fully Connected Layers**:
   - Flatten: 64 × 7 × 7 = 3136 features
   - Linear: 3136 → 128
   - ReLU activation
   - Linear: 128 → 10 (output logits for 10 digits)

**Total Parameters**: ~1.2M

## Key Concepts

- **Convolutional Layers**: Learn spatial feature detectors (edges, shapes, patterns)
- **Pooling**: Downsample feature maps to reduce computation and add translation invariance
- **Feature Extractor vs Classifier**: Conv layers extract features, FC layers classify
- **Logits**: Raw model outputs before softmax (class scores)
- **Cross-Entropy Loss**: Standard loss for multi-class classification

## Requirements

- Python 3.8+
- PyTorch (with CUDA support recommended)
- torchvision
- Matplotlib
- Pillow (PIL)

## Installation

```bash
pip install -r requirements.txt
```

## Training

Train the model on MNIST:

```bash
python src/mnist_cnn.py
```

### Training Details

- **Dataset**: MNIST (60,000 train, 10,000 test images)
- **Batch Size**: 64
- **Epochs**: 3
- **Learning Rate**: 0.001
- **Optimizer**: Adam
- **Loss**: Cross-Entropy
- **Device**: Automatically uses CUDA if available (RTX 5090), falls back to CPU

### Expected Results

- Training loss decreases steadily over 3 epochs
- Test accuracy: **~99%** (approximately 9,900/10,000 correct)
- Model saved to `mnist_cnn.pt`
- Training loss plot saved to `plots/mnist_cnn_loss.png`

## Inference

Predict a single digit image:

```bash
python src/mnist_predict_one.py
```

Or modify the script to use your own image:

```python
predict_image("path/to/your/digit.png")
```

### Input Requirements

- Grayscale image (28×28 pixels recommended)
- Similar to MNIST format (white digit on black background)
- The script automatically resizes and normalizes the image

### Expected Output

```
Predicted digit: 7 (confidence: 0.998)
```

## Project Structure

```
mnist-cnn-gpu/
├── src/
│   ├── mnist_cnn.py          # Training script
│   └── mnist_predict_one.py  # Inference script
├── plots/
│   └── mnist_cnn_loss.png    # Training loss curve
├── mnist_cnn.pt              # Trained model weights (generated)
├── README.md
└── requirements.txt
```

## What You'll Learn

- How CNNs process images through convolutional and pooling layers
- The difference between feature extraction (conv layers) and classification (FC layers)
- How to structure a complete training pipeline (data loading, training loop, evaluation)
- Model saving and loading for inference
- GPU acceleration with PyTorch and CUDA

## Hardware

This model was trained on an **NVIDIA RTX 5090** GPU, but will work on:
- Any CUDA-enabled GPU (automatic detection)
- CPU (slower but functional)

Training time: ~2-3 minutes on RTX 5090 for 3 epochs.

## Model Performance

- **Test Accuracy**: ~99%
- **Common Mistakes**: Often confuses similar digits (e.g., 3 vs 8, 5 vs 6)
- **Robustness**: Works well on clean, centered digits similar to MNIST format

## Extensions

Potential improvements:
- Data augmentation (rotation, translation, scaling)
- Deeper architecture (more conv layers)
- Batch normalization
- Dropout for regularization
- Learning rate scheduling
