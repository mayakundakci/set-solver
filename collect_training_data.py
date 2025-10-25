"""
Data Collection Script for Set Card Training
Helps you collect and label training data from your Set cards
"""

import cv2
import numpy as np
import os
import json
from opencv_helpers import detect_cards_with_validation, extract_symbol_regions

class TrainingDataCollector:
    def __init__(self):
        self.data_dir = 'training_data'
        self.current_image = None
        self.current_cards = []
        self.current_symbols = []
        self.current_symbol_index = 0
        self.labels = {}
        
        # Create directory structure
        self.create_directories()
        
    def create_directories(self):
        """Create directory structure for training data"""
        classes = [
            'oval_solid', 'oval_striped', 'oval_empty',
            'diamond_solid', 'diamond_striped', 'diamond_empty',
            'squiggle_solid', 'squiggle_striped', 'squiggle_empty'
        ]
        
        os.makedirs(self.data_dir, exist_ok=True)
        for class_name in classes:
            os.makedirs(os.path.join(self.data_dir, class_name), exist_ok=True)
        
        print(f"✅ Created directory structure in {self.data_dir}")
    
    def load_image(self, image_path):
        """Load and process an image"""
        self.current_image = cv2.imread(image_path)
        if self.current_image is None:
            print(f"❌ Could not load image: {image_path}")
            return False
        
        print(f"📸 Loaded image: {image_path}")
        
        # Detect cards
        self.current_cards = detect_cards_with_validation(self.current_image)
        print(f"🎯 Detected {len(self.current_cards)} cards")
        
        # Extract symbols from all cards
        self.current_symbols = []
        for i, card_attrs in enumerate(self.current_cards):
            # Get card region (you might need to modify this based on your detection)
            # For now, we'll extract symbols from the full image
            symbols = extract_symbol_regions(self.current_image)
            self.current_symbols.extend(symbols)
        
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
        cv2.imshow('Current Symbol - Press key to label', display_symbol)
        
        print(f"\n📋 Symbol {self.current_symbol_index + 1}/{len(self.current_symbols)}")
        print("Press key to label:")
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
        
        # Resize to standard size
        resized = cv2.resize(symbol, (64, 64))
        
        # Save as grayscale
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        cv2.imwrite(filepath, gray)
        
        print(f"💾 Saved to {filepath}")
    
    def interactive_labeling(self, image_path):
        """Interactive labeling session"""
        if not self.load_image(image_path):
            return
        
        cv2.namedWindow('Current Symbol - Press key to label', cv2.WINDOW_AUTOSIZE)
        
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

def main():
    """Main function for data collection"""
    print("🎯 Set Card Training Data Collector")
    print("=" * 50)
    
    collector = TrainingDataCollector()
    
    # Get image path from user
    image_path = input("Enter path to Set card image: ").strip()
    
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return
    
    # Start interactive labeling
    collector.interactive_labeling(image_path)
    
    # Show statistics
    print("\n📊 Training Data Statistics:")
    classes = [
        'oval_solid', 'oval_striped', 'oval_empty',
        'diamond_solid', 'diamond_striped', 'diamond_empty',
        'squiggle_solid', 'squiggle_striped', 'squiggle_empty'
    ]
    
    total_images = 0
    for class_name in classes:
        class_dir = os.path.join(collector.data_dir, class_name)
        if os.path.exists(class_dir):
            count = len([f for f in os.listdir(class_dir) if f.endswith('.png')])
            print(f"  {class_name}: {count} images")
            total_images += count
    
    print(f"\nTotal training images: {total_images}")
    
    if total_images >= 100:
        print("✅ Good amount of training data! You can now run: python train_cnn.py")
    else:
        print("⚠️  Consider collecting more training data for better model performance")

if __name__ == "__main__":
    main()
