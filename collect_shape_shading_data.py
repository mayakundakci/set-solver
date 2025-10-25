"""
Data Collection Script for Set Card Shape and Shading Training
Focuses on collecting data for EfficientNet training (9 classes)
"""

import cv2
import numpy as np
import os
import json
from opencv_helpers import detect_cards_with_validation, extract_symbol_regions

class ShapeShadingDataCollector:
    def __init__(self):
        self.data_dir = 'training_data'
        self.current_image = None
        self.current_symbols = []
        self.current_symbol_index = 0
        self.labels = {}
        
        # Create directory structure for 9 classes
        self.create_directories()
        
    def create_directories(self):
        """Create directory structure for shape/shading training data"""
        classes = [
            'oval_solid', 'oval_striped', 'oval_empty',
            'diamond_solid', 'diamond_striped', 'diamond_empty',
            'squiggle_solid', 'squiggle_striped', 'squiggle_empty'
        ]
        
        os.makedirs(self.data_dir, exist_ok=True)
        for class_name in classes:
            os.makedirs(os.path.join(self.data_dir, class_name), exist_ok=True)
        
        print(f"✅ Created directory structure in {self.data_dir}")
        print("📁 Classes for EfficientNet training:")
        for class_name in classes:
            print(f"  - {class_name}")
    
    def load_image(self, image_path):
        """Load and process an image to extract symbols"""
        self.current_image = cv2.imread(image_path)
        if self.current_image is None:
            print(f"❌ Could not load image: {image_path}")
            return False
        
        print(f"📸 Loaded image: {image_path}")
        
        # Extract symbols from the image
        self.current_symbols = extract_symbol_regions(self.current_image)
        print(f"🔍 Extracted {len(self.current_symbols)} symbols")
        self.current_symbol_index = 0
        
        return True
    
    def show_current_symbol(self):
        """Display current symbol for labeling"""
        if not self.current_symbols or self.current_symbol_index >= len(self.current_symbols):
            print("❌ No more symbols to label")
            return False
        
        symbol = self.current_symbols[self.current_symbol_index]
        
        # Resize for display
        display_symbol = cv2.resize(symbol, (200, 200))
        cv2.imshow('Current Symbol - Label Shape and Shading', display_symbol)
        
        print(f"\n📋 Symbol {self.current_symbol_index + 1}/{len(self.current_symbols)}")
        print("Label this symbol:")
        print("  Shape: O (oval), D (diamond), S (squiggle)")
        print("  Shading: 1 (solid), 2 (striped), 3 (empty)")
        print("  Skip: SPACE, Quit: Q")
        
        return True
    
    def label_symbol(self, key):
        """Label current symbol based on key press"""
        if not self.current_symbols or self.current_symbol_index >= len(self.current_symbols):
            return False
        
        # Parse key
        key = key.upper()
        
        if key == 'Q':
            return False
        elif key == ' ':
            # Skip this symbol
            self.current_symbol_index += 1
            return True
        
        # Determine shape
        if key == 'O':
            shape = 'oval'
        elif key == 'D':
            shape = 'diamond'
        elif key == 'S':
            shape = 'squiggle'
        else:
            print("❌ Invalid shape key. Use O, D, or S")
            return True
        
        # Get shading
        print("Enter shading (1=solid, 2=striped, 3=empty):")
        shading_key = input().strip()
        
        if shading_key == '1':
            shading = 'solid'
        elif shading_key == '2':
            shading = 'striped'
        elif shading_key == '3':
            shading = 'empty'
        else:
            print("❌ Invalid shading. Use 1, 2, or 3")
            return True
        
        # Save labeled symbol
        class_name = f"{shape}_{shading}"
        self.save_symbol(symbol, class_name)
        
        print(f"✅ Labeled as {class_name}")
        self.current_symbol_index += 1
        
        return True
    
    def save_symbol(self, symbol, class_name):
        """Save symbol to appropriate class directory"""
        class_dir = os.path.join(self.data_dir, class_name)
        
        # Count existing files
        existing_files = [f for f in os.listdir(class_dir) if f.endswith('.png')]
        filename = f"{class_name}_{len(existing_files):04d}.png"
        
        filepath = os.path.join(class_dir, filename)
        
        # Resize to EfficientNet input size (128x128)
        resized = cv2.resize(symbol, (128, 128))
        
        # Save as RGB (EfficientNet expects RGB)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        cv2.imwrite(filepath, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        
        print(f"💾 Saved to {filepath}")
    
    def interactive_labeling(self, image_path):
        """Interactive labeling session"""
        if not self.load_image(image_path):
            return
        
        cv2.namedWindow('Current Symbol - Label Shape and Shading', cv2.WINDOW_AUTOSIZE)
        
        while self.current_symbol_index < len(self.current_symbols):
            if not self.show_current_symbol():
                break
            
            key = cv2.waitKey(0) & 0xFF
            if key == ord('q') or key == ord('Q'):
                break
            
            # Convert key to character
            key_char = chr(key).upper()
            
            if not self.label_symbol(key_char):
                break
        
        cv2.destroyAllWindows()
        print(f"\n✅ Labeling session complete!")
        print(f"Labeled {self.current_symbol_index} symbols")
    
    def batch_process_images(self, image_dir):
        """Process multiple images in a directory"""
        if not os.path.exists(image_dir):
            print(f"❌ Directory not found: {image_dir}")
            return
        
        image_files = [f for f in os.listdir(image_dir) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if not image_files:
            print(f"❌ No images found in {image_dir}")
            return
        
        print(f"📁 Found {len(image_files)} images to process")
        
        for i, image_file in enumerate(image_files):
            image_path = os.path.join(image_dir, image_file)
            print(f"\n🔄 Processing image {i+1}/{len(image_files)}: {image_file}")
            
            self.interactive_labeling(image_path)
            
            # Ask if user wants to continue
            if i < len(image_files) - 1:
                continue_processing = input("\nContinue to next image? (y/n): ").strip().lower()
                if continue_processing != 'y':
                    break
    
    def show_statistics(self):
        """Show current training data statistics"""
        print("\n📊 Training Data Statistics:")
        classes = [
            'oval_solid', 'oval_striped', 'oval_empty',
            'diamond_solid', 'diamond_striped', 'diamond_empty',
            'squiggle_solid', 'squiggle_striped', 'squiggle_empty'
        ]
        
        total_images = 0
        for class_name in classes:
            class_dir = os.path.join(self.data_dir, class_name)
            if os.path.exists(class_dir):
                count = len([f for f in os.listdir(class_dir) if f.endswith('.png')])
                print(f"  {class_name}: {count} images")
                total_images += count
        
        print(f"\nTotal training images: {total_images}")
        
        if total_images >= 450:  # 50 per class
            print("✅ Excellent! Ready for EfficientNet training.")
        elif total_images >= 180:  # 20 per class
            print("✅ Good amount of data! You can start training.")
        elif total_images >= 90:  # 10 per class
            print("⚠️  Minimum data collected. Consider collecting more for better results.")
        else:
            print("⚠️  Need more training data. Aim for at least 20 images per class.")

def main():
    """Main function for data collection"""
    print("🎯 Set Card Shape & Shading Data Collector")
    print("=" * 50)
    print("Collecting data for EfficientNet training (9 classes)")
    print()
    
    collector = ShapeShadingDataCollector()
    
    # Show current statistics
    collector.show_statistics()
    
    print("\n📋 Data Collection Options:")
    print("1. Process single image")
    print("2. Process directory of images")
    print("3. Show statistics only")
    
    choice = input("\nEnter your choice (1-3): ").strip()
    
    if choice == '1':
        image_path = input("Enter path to Set card image: ").strip()
        if os.path.exists(image_path):
            collector.interactive_labeling(image_path)
        else:
            print(f"❌ Image not found: {image_path}")
    
    elif choice == '2':
        image_dir = input("Enter path to directory with Set card images: ").strip()
        collector.batch_process_images(image_dir)
    
    elif choice == '3':
        pass  # Statistics already shown
    
    else:
        print("❌ Invalid choice")
        return
    
    # Show final statistics
    collector.show_statistics()
    
    print("\n🎯 Next Steps:")
    print("1. Collect more data if needed (aim for 50+ per class)")
    print("2. Run: python train_efficientnet.py")
    print("3. Test with your Set Solver app")

if __name__ == "__main__":
    main()
