# Handwritten Digit Classfier CNN
I wrote a CNN that should recognzie handwritten digits in using the pytorch library in python.

This is my first pytorch project for getting grasp of the library.

## Network Overview
A 3-layer Convolutional Neural Network for handwritten digit recognition (28×28 → 10 classes).

## Architecture

### Convolutional Layers
- **Conv1**: 1→32 channels, 3×3 kernel + ReLU + MaxPool → Extract basic edges/lines
- **Conv2**: 32→64 channels, 3×3 kernel + ReLU + MaxPool → Combine into patterns  
- **Conv3**: 64→128 channels, 3×3 kernel + ReLU → Learn digit-specific features

### Fully Connected
- **Flatten**: 7×7×128 → 6,272 features
- **Linear1**: 6,272→512 + ReLU → Dimensionality reduction
- **Dropout**: 50% → Prevent overfitting
- **Linear2**: 512→10 → Final classification

## Data Flow
```
[28×28×1] → [14×14×32] → [7×7×64] → [7×7×128] → [6272] → [512] → [10]
```

**Key Design**: Progressive feature extraction (simple→complex) with spatial reduction via pooling.

## Usage

```bash
# Train model
python main.py --train

# Predict image
python main.py --predict image.png

# Show help
python main.py
```