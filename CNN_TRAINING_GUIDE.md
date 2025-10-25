# 🎯 Set Card CNN Training Guide

## Overview
This guide will help you train a CNN to classify Set card symbols (shape + shading combinations).

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Create Synthetic Training Data (for testing)
```bash
python train_cnn.py --create-synthetic
```
This creates 180 synthetic training images (20 per class) for testing the training pipeline.

### 3. Train the Model
```bash
python train_cnn.py
```
This will train the CNN using the synthetic data and save the model as `set_card_model.h5`.

### 4. Test the Trained Model
The trained model will automatically be used by your Set Solver app. The app will:
- Try to load the trained CNN model
- Fall back to rule-based classification if no model is found
- Use CNN predictions when confidence > 0.5

## Real Training Data Collection

### Option 1: Interactive Data Collection
```bash
python collect_training_data.py
```
This script helps you:
- Load Set card images
- Extract individual symbols
- Label them interactively
- Save to the correct class directories

### Option 2: Manual Data Collection
1. Create the directory structure:
   ```
   training_data/
   ├── oval_solid/
   ├── oval_striped/
   ├── oval_empty/
   ├── diamond_solid/
   ├── diamond_striped/
   ├── diamond_empty/
   ├── squiggle_solid/
   ├── squiggle_striped/
   └── squiggle_empty/
   ```

2. Add training images to each directory:
   - Take photos of individual Set card symbols
   - Crop and resize to 64x64 pixels
   - Convert to grayscale
   - Save as PNG files

3. Aim for at least 50-100 images per class for good performance

## Model Architecture

The CNN has:
- **Input**: 64x64 grayscale images
- **Architecture**: 4 convolutional blocks + dense layers
- **Output**: 9 classes (3 shapes × 3 shadings)
- **Features**: Batch normalization, dropout, data augmentation

## Training Process

1. **Data Augmentation**: Rotation, shifting, zooming, shearing
2. **Validation Split**: 20% of data for validation
3. **Callbacks**: Early stopping, learning rate reduction, model checkpointing
4. **Output**: Best model saved as `set_card_model.h5`

## Performance Tips

### For Better Accuracy:
- Collect diverse training data (different lighting, angles, card conditions)
- Include edge cases (worn cards, unusual lighting)
- Aim for balanced classes (similar number of images per class)
- Use data augmentation during training

### For Faster Training:
- Use GPU if available (TensorFlow will automatically detect)
- Reduce batch size if you have limited memory
- Start with fewer epochs and increase if needed

## Troubleshooting

### "No training data found"
- Make sure you have images in the `training_data/` subdirectories
- Check file extensions (.png, .jpg, .jpeg are supported)

### "Training failed"
- Ensure you have enough training data (at least 10 images per class)
- Check that images are properly formatted (grayscale, 64x64)
- Verify TensorFlow installation

### "Low CNN confidence"
- The model falls back to rule-based classification
- Consider retraining with more diverse data
- Check if the symbol extraction is working correctly

## File Structure
```
set-solver/
├── cnn_model.py              # CNN architecture and training
├── train_cnn.py              # Training script
├── collect_training_data.py  # Data collection helper
├── opencv_helpers.py         # Updated with CNN integration
├── training_data/            # Training images (created automatically)
│   ├── oval_solid/
│   ├── oval_striped/
│   └── ...
├── set_card_model.h5         # Trained model (created after training)
└── CNN_TRAINING_GUIDE.md     # This guide
```

## Next Steps

1. **Start with synthetic data** to test the pipeline
2. **Collect real training data** from your Set cards
3. **Train the model** with your data
4. **Test the app** with the trained model
5. **Iterate** by collecting more data for difficult cases

The CNN will significantly improve shape and shading detection accuracy compared to rule-based methods!
