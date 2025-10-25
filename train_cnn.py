"""
Training script for Set Card CNN
"""

import os
import numpy as np
from cnn_model import SetCardCNN
import matplotlib.pyplot as plt

def main():
    """Main training function"""
    print("🎯 Set Card CNN Training")
    print("=" * 50)
    
    # Initialize CNN
    cnn = SetCardCNN(input_size=(64, 64), num_classes=9)
    
    # Create model
    print("Creating CNN architecture...")
    model = cnn.create_model()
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
    for class_name in classes:
        class_dir = os.path.join(data_dir, class_name)
        if os.path.exists(class_dir):
            count = len([f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            print(f"  {class_name}: {count} images")
            total_images += count
        else:
            print(f"  {class_name}: 0 images (directory missing)")
    
    if total_images == 0:
        print("❌ No training images found!")
        print("Please add images to the training_data subdirectories.")
        return
    
    print(f"\n📊 Total training images: {total_images}")
    
    if total_images < 100:
        print("⚠️  Warning: Very few training images. Consider collecting more data.")
    
    # Train model
    print("\n🚀 Starting training...")
    try:
        history = cnn.train(
            data_dir=data_dir,
            epochs=50,
            batch_size=16,  # Smaller batch size for limited data
            validation_split=0.2
        )
        
        # Save model
        cnn.save_model('set_card_model.h5')
        
        # Plot training history
        cnn.plot_training_history(history)
        
        print("\n✅ Training completed successfully!")
        print("Model saved as 'set_card_model.h5'")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        print("Make sure you have enough training data and proper directory structure.")

def create_synthetic_data():
    """Create synthetic training data for testing"""
    print("🎨 Creating synthetic training data...")
    
    import cv2
    import numpy as np
    
    data_dir = 'training_data'
    os.makedirs(data_dir, exist_ok=True)
    
    # Create synthetic symbols
    def create_oval(image_size=64):
        img = np.ones((image_size, image_size), dtype=np.uint8) * 255
        center = (image_size // 2, image_size // 2)
        axes = (image_size // 3, image_size // 4)
        cv2.ellipse(img, center, axes, 0, 0, 360, 0, -1)
        return img
    
    def create_diamond(image_size=64):
        img = np.ones((image_size, image_size), dtype=np.uint8) * 255
        center = image_size // 2
        points = np.array([
            [center, center - 20],
            [center + 20, center],
            [center, center + 20],
            [center - 20, center]
        ], np.int32)
        cv2.fillPoly(img, [points], 0)
        return img
    
    def create_squiggle(image_size=64):
        img = np.ones((image_size, image_size), dtype=np.uint8) * 255
        # Create a wavy line
        y_center = image_size // 2
        for x in range(10, image_size - 10):
            y = y_center + int(10 * np.sin(x * 0.3))
            cv2.circle(img, (x, y), 3, 0, -1)
        return img
    
    def add_shading(img, shading_type):
        if shading_type == 'solid':
            return img
        elif shading_type == 'striped':
            # Add horizontal stripes
            for y in range(0, img.shape[0], 8):
                img[y:y+4, :] = 128
            return img
        elif shading_type == 'empty':
            # Make outline only
            contours, _ = cv2.findContours(255 - img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            img = np.ones_like(img) * 255
            cv2.drawContours(img, contours, -1, 0, 2)
            return img
        return img
    
    # Generate synthetic data
    shapes = ['oval', 'diamond', 'squiggle']
    shadings = ['solid', 'striped', 'empty']
    
    for shape in shapes:
        for shading in shadings:
            class_name = f"{shape}_{shading}"
            class_dir = os.path.join(data_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            
            # Create 20 variations of each class
            for i in range(20):
                if shape == 'oval':
                    img = create_oval()
                elif shape == 'diamond':
                    img = create_diamond()
                else:  # squiggle
                    img = create_squiggle()
                
                # Add shading
                img = add_shading(img, shading)
                
                # Add some noise and variations
                noise = np.random.normal(0, 10, img.shape).astype(np.uint8)
                img = cv2.add(img, noise)
                
                # Save image
                filename = os.path.join(class_dir, f"{class_name}_{i:03d}.png")
                cv2.imwrite(filename, img)
    
    print(f"✅ Created synthetic training data in {data_dir}")
    print("Each class has 20 synthetic images for testing.")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--create-synthetic':
        create_synthetic_data()
    else:
        main()
