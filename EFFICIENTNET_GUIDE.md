# 🎯 EfficientNet Set Card Detection Guide

## Overview
This guide implements a **hybrid approach** for Set card detection:
- **Classical CV**: Number and color detection (already working well)
- **EfficientNet**: Shape and shading classification (the hard problems)

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Create Synthetic Training Data (for testing)
```bash
python train_efficientnet.py --create-synthetic
```
This creates 270 synthetic training images (30 per class) for testing.

### 3. Train EfficientNet
```bash
python train_efficientnet.py
```
Two-stage training:
- **Stage 1**: Feature extraction (20 epochs)
- **Stage 2**: Fine-tuning (20 epochs)
- **Total time**: 1-2 hours

### 4. Test Your App
```bash
python app.py
```
Your Set Solver app will now automatically use:
- Classical CV for number/color detection
- EfficientNet for shape/shading classification

## 📊 Training Data Requirements

### Directory Structure
```
training_data/
├── oval_solid/      (aim for 50-100 images)
├── oval_striped/    (aim for 50-100 images)
├── oval_empty/      (aim for 50-100 images)
├── diamond_solid/   (aim for 50-100 images)
├── diamond_striped/ (aim for 50-100 images)
├── diamond_empty/   (aim for 50-100 images)
├── squiggle_solid/  (aim for 50-100 images)
├── squiggle_striped/(aim for 50-100 images)
└── squiggle_empty/  (aim for 50-100 images)
```

### Data Collection
```bash
python collect_shape_shading_data.py
```
Interactive tool to:
- Load Set card images
- Extract individual symbols
- Label as `{shape}_{shading}`
- Save to correct directories

## 🎯 Hybrid Pipeline Architecture

### Stage 1: Card Detection (Classical CV)
- Preprocessing and contour detection
- Perspective correction
- Card extraction

### Stage 2: Classical Feature Extraction
- **Number detection**: Connected components analysis
- **Color detection**: HSV color space analysis

### Stage 3: EfficientNet Classification
- **Shape classification**: Oval, Diamond, Squiggle
- **Shading classification**: Solid, Striped, Empty
- **9 total classes**: 3 shapes × 3 shadings

### Stage 4: Result Combination
- Merge classical CV and EfficientNet results
- Confidence scoring
- Validation

### Stage 5: Post-processing
- Card count validation
- Quality assessment
- Fallback handling

## 🔧 Model Architecture

### EfficientNet-B0
- **Input**: 128×128 RGB images
- **Pre-trained**: ImageNet weights
- **Architecture**: EfficientNet-B0 + custom classifier
- **Output**: 9 classes (shape + shading combinations)
- **Size**: ~5MB model file

### Two-Stage Training
1. **Feature Extraction**: Train classifier on frozen EfficientNet
2. **Fine-tuning**: Unfreeze some layers, lower learning rate

## 📈 Performance Expectations

### Training Time
- **Feature extraction**: 30-60 minutes
- **Fine-tuning**: 30-60 minutes
- **Total**: 1-2 hours

### Accuracy
- **With 50 images/class**: 85-90% accuracy
- **With 100 images/class**: 90-95% accuracy
- **Much better than rule-based**: 60-70% accuracy

### Inference Speed
- **EfficientNet prediction**: ~20ms per symbol
- **Classical CV**: ~5ms per card
- **Total pipeline**: ~50ms per card

## 🎨 Data Collection Tips

### Best Practices
1. **Take clear photos** of individual Set card symbols
2. **Good lighting** - avoid shadows and glare
3. **Consistent background** - white or neutral
4. **Multiple angles** - slight variations help
5. **Different card conditions** - new and worn cards

### Data Augmentation
The training automatically applies:
- Rotation (±20°)
- Translation (±10%)
- Brightness variation (±20%)
- Zoom variation (±10%)
- **No horizontal flip** (Set symbols aren't symmetric)

## 🔄 Integration with Your App

### Automatic Detection
Your app automatically:
1. **Tries to load** `set_card_efficientnet.h5`
2. **Uses EfficientNet** for shape/shading if available
3. **Falls back** to rule-based if model not found
4. **Combines results** with classical CV for number/color

### Confidence Thresholds
- **EfficientNet**: Confidence > 0.7 (high threshold)
- **Classical CV**: Always used (already reliable)
- **Fallback**: Rule-based if CNN confidence too low

## 🧪 Testing and Validation

### Test the Model
```bash
python train_efficientnet.py --test
```

### Test with Your App
1. Take photos of Set cards
2. Upload to your app
3. Check detection accuracy
4. Compare with/without EfficientNet

### Debugging
- Check console output for confidence scores
- Look for "✅ Loaded trained EfficientNet model"
- Monitor fallback usage

## 📁 File Structure
```
set-solver/
├── efficientnet_model.py           # EfficientNet architecture
├── train_efficientnet.py           # Training script
├── collect_shape_shading_data.py   # Data collection tool
├── opencv_helpers.py               # Updated with EfficientNet integration
├── training_data/                  # Training images (created automatically)
│   ├── oval_solid/
│   ├── oval_striped/
│   └── ...
├── set_card_efficientnet.h5        # Trained model (created after training)
└── EFFICIENTNET_GUIDE.md           # This guide
```

## 🚨 Troubleshooting

### "No trained model found"
- Train the model first: `python train_efficientnet.py`
- Check if `set_card_efficientnet.h5` exists

### "Training failed"
- Ensure you have training data in `training_data/` subdirectories
- Check that images are properly formatted (PNG/JPG)
- Verify TensorFlow installation

### "Low EfficientNet confidence"
- Model falls back to rule-based classification
- Consider retraining with more diverse data
- Check if symbol extraction is working correctly

### "No training data found"
- Run data collection: `python collect_shape_shading_data.py`
- Or create synthetic data: `python train_efficientnet.py --create-synthetic`

## 🎯 Next Steps

1. **Start with synthetic data** to test the pipeline
2. **Collect real training data** from your Set cards
3. **Train EfficientNet** with your data
4. **Test the complete pipeline** with your app
5. **Iterate** by collecting more data for difficult cases

The hybrid approach gives you the best of both worlds - reliable classical CV for the easy problems, and powerful EfficientNet for the tricky shape/shading classification!
