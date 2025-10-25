"""
Training script for Set Card EfficientNet
Hybrid approach: Classical CV for number/color + EfficientNet for shape/shading
"""

import os
import numpy as np
from efficientnet_model import SetCardEfficientNet
import matplotlib.pyplot as plt

def main():
    """Main training function"""
    print("Set Card EfficientNet Training")
    print("=" * 50)
    print("Hybrid Approach: Classical CV (number/color) + EfficientNet (shape/shading)")
    print()
    
    # Initialize EfficientNet
    efficientnet = SetCardEfficientNet(input_size=(128, 128), num_classes=9)
    
    # Create model
    print("Creating EfficientNet architecture...")
    model = efficientnet.create_model()
    model.summary()
    
    # Check if training data exists
    data_dir = 'training_data'
    if not os.path.exists(data_dir):
        print(f"❌ Training data directory '{data_dir}' not found!")
        print("Please create the directory structure and add training images.")
        return
    
    # Check if we have data in each class
    classes = [
        'oval_solid', 'oval_striped', 'oval_empty',
        'diamond_solid', 'diamond_striped', 'diamond_empty',
        'squiggle_solid', 'squiggle_striped', 'squiggle_empty'
    ]
    
    total_images = 0
    print("📊 Training Data Statistics:")
    for class_name in classes:
        class_dir = os.path.join(data_dir, class_name)
        if os.path.exists(class_dir):
            count = len([f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            print(f"  {class_name}: {count} images")
            total_images += count
        else:
            print(f"  {class_name}: 0 images (directory missing)")
    
    if total_images == 0:
        print("No training images found!")
        print("Please add images to the training_data subdirectories.")
        return
    
    print(f"\nTotal training images: {total_images}")
    
    if total_images < 100:
        print("Warning: Very few training images. Consider collecting more data.")
    elif total_images < 450:
        print("Warning: Limited training data. Aim for 50+ images per class for best results.")
    else:
        print("Good amount of training data!")
    
    # Train model
    print("\nStarting two-stage training...")
    try:
        history1, history2 = efficientnet.train_complete(
            data_dir=data_dir,
            epochs_feature=20,  # Stage 1: Feature extraction
            epochs_fine=20,     # Stage 2: Fine-tuning
            batch_size=16,      # Smaller batch size for limited data
            validation_split=0.2
        )
        
        # Plot training history
        efficientnet.plot_training_history(history1, history2)
        
        print("\nTraining completed successfully!")
        print("Model saved as 'set_card_efficientnet.h5'")
        print("\nNext steps:")
        print("1. Test the model with your Set Solver app")
        print("2. The app will automatically use EfficientNet for shape/shading")
        print("3. Classical CV will still handle number/color detection")
        
    except Exception as e:
        print(f"Training failed: {e}")
        print("Make sure you have enough training data and proper directory structure.")

def create_synthetic_data():
    """Create synthetic training data for testing"""
    print("Creating synthetic training data for EfficientNet...")
    
    import cv2
    import numpy as np
    
    data_dir = 'training_data'
    os.makedirs(data_dir, exist_ok=True)
    
    # Create synthetic symbols
    def create_oval(image_size=128):
        img = np.ones((image_size, image_size, 3), dtype=np.uint8) * 255
        center = (image_size // 2, image_size // 2)
        axes = (image_size // 3, image_size // 4)
        cv2.ellipse(img, center, axes, 0, 0, 360, (0, 0, 0), -1)
        return img
    
    def create_diamond(image_size=128):
        img = np.ones((image_size, image_size, 3), dtype=np.uint8) * 255
        center = image_size // 2
        points = np.array([
            [center, center - 25],
            [center + 25, center],
            [center, center + 25],
            [center - 25, center]
        ], np.int32)
        cv2.fillPoly(img, [points], (0, 0, 0))
        return img
    
    def create_squiggle(image_size=128):
        img = np.ones((image_size, image_size, 3), dtype=np.uint8) * 255
        # Create a wavy line
        y_center = image_size // 2
        for x in range(15, image_size - 15):
            y = y_center + int(15 * np.sin(x * 0.2))
            cv2.circle(img, (x, y), 4, (0, 0, 0), -1)
        return img
    
    def add_shading(img, shading_type):
        if shading_type == 'solid':
            return img
        elif shading_type == 'striped':
            # Add horizontal stripes
            for y in range(0, img.shape[0], 10):
                img[y:y+5, :] = 128
            return img
        elif shading_type == 'empty':
            # Make outline only
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            contours, _ = cv2.findContours(255 - gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            img = np.ones_like(img) * 255
            cv2.drawContours(img, contours, -1, (0, 0, 0), 3)
            return img
        return img
    
    def add_color_variation(img, color_type):
        """Add color variations to make it more realistic"""
        if color_type == 'red':
            # Make symbols red
            mask = (img[:, :, 0] < 200) & (img[:, :, 1] < 200) & (img[:, :, 2] < 200)
            img[mask] = [0, 0, 255]  # Red
        elif color_type == 'green':
            # Make symbols green
            mask = (img[:, :, 0] < 200) & (img[:, :, 1] < 200) & (img[:, :, 2] < 200)
            img[mask] = [0, 255, 0]  # Green
        elif color_type == 'purple':
            # Make symbols purple
            mask = (img[:, :, 0] < 200) & (img[:, :, 1] < 200) & (img[:, :, 2] < 200)
            img[mask] = [128, 0, 128]  # Purple
        return img
    
    # Generate synthetic data
    shapes = ['oval', 'diamond', 'squiggle']
    shadings = ['solid', 'striped', 'empty']
    colors = ['red', 'green', 'purple']  # For variety
    
    for shape in shapes:
        for shading in shadings:
            class_name = f"{shape}_{shading}"
            class_dir = os.path.join(data_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            
            # Create 30 variations of each class
            for i in range(30):
                if shape == 'oval':
                    img = create_oval()
                elif shape == 'diamond':
                    img = create_diamond()
                else:  # squiggle
                    img = create_squiggle()
                
                # Add shading
                img = add_shading(img, shading)
                
                # Add color variation
                color = colors[i % 3]
                img = add_color_variation(img, color)
                
                # Add some noise and variations
                noise = np.random.normal(0, 15, img.shape).astype(np.uint8)
                img = cv2.add(img, noise)
                
                # Add slight rotation
                angle = np.random.uniform(-10, 10)
                h, w = img.shape[:2]
                center = (w // 2, h // 2)
                rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                img = cv2.warpAffine(img, rotation_matrix, (w, h))
                
                # Save image
                filename = os.path.join(class_dir, f"{class_name}_{i:03d}.png")
                cv2.imwrite(filename, img)
    
    print(f"Created synthetic training data in {data_dir}")
    print("Each class has 30 synthetic images for testing.")
    print("Total: 270 images (30 per class x 9 classes)")

def test_model():
    """Test the trained model"""
    print("Testing trained EfficientNet model...")
    
    if not os.path.exists('set_card_efficientnet.h5'):
        print("No trained model found. Train the model first.")
        return
    
    try:
        efficientnet = SetCardEfficientNet()
        efficientnet.load_model('set_card_efficientnet.h5')
        
        # Test with a sample image
        test_dir = 'training_data'
        if os.path.exists(test_dir):
            # Find a test image
            for class_name in efficientnet.class_names:
                class_dir = os.path.join(test_dir, class_name)
                if os.path.exists(class_dir):
                    images = [f for f in os.listdir(class_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
                    if images:
                        test_image_path = os.path.join(class_dir, images[0])
                        import cv2
                        test_image = cv2.imread(test_image_path)
                        
                        shape, shading, confidence = efficientnet.predict_symbol(test_image)
                        print(f"Test image: {class_name}")
                        print(f"Predicted: {shape}_{shading} (confidence: {confidence:.3f})")
                        break
        
        print("Model test completed!")
        
    except Exception as e:
        print(f"Model test failed: {e}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == '--create-synthetic':
            create_synthetic_data()
        elif sys.argv[1] == '--test':
            test_model()
        else:
            print("Usage: python train_efficientnet.py [--create-synthetic|--test]")
    else:
        main()
