"""
CNN Model for Set Card Symbol Classification
Classifies shape and shading combinations (9 classes total)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import cv2
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

class SetCardCNN:
    def __init__(self, input_size=(64, 64), num_classes=9):
        self.input_size = input_size
        self.num_classes = num_classes
        self.model = None
        self.label_encoder = LabelEncoder()
        self.class_names = [
            'oval_solid', 'oval_striped', 'oval_empty',
            'diamond_solid', 'diamond_striped', 'diamond_empty', 
            'squiggle_solid', 'squiggle_striped', 'squiggle_empty'
        ]
        
    def create_model(self):
        """Create CNN architecture for symbol classification"""
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=(*self.input_size, 1)),
            
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth convolutional block
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),
            
            # Dense layers
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def create_data_generator(self, data_dir, batch_size=32, validation_split=0.2):
        """Create data generators with augmentation"""
        # Data augmentation for training
        train_datagen = keras.preprocessing.image.ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=False,  # Don't flip Set symbols
            fill_mode='nearest',
            validation_split=validation_split
        )
        
        # No augmentation for validation
        val_datagen = keras.preprocessing.image.ImageDataGenerator(
            validation_split=validation_split
        )
        
        # Training generator
        train_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=self.input_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='training',
            color_mode='grayscale'
        )
        
        # Validation generator
        val_generator = val_datagen.flow_from_directory(
            data_dir,
            target_size=self.input_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='validation',
            color_mode='grayscale'
        )
        
        return train_generator, val_generator
    
    def train(self, data_dir, epochs=50, batch_size=32, validation_split=0.2):
        """Train the CNN model"""
        if self.model is None:
            self.create_model()
        
        # Create data generators
        train_gen, val_gen = self.create_data_generator(
            data_dir, batch_size, validation_split
        )
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                'best_set_model.h5',
                monitor='val_accuracy',
                save_best_only=True
            )
        ]
        
        # Train model
        history = self.model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def predict_symbol(self, symbol_image):
        """Predict shape and shading for a single symbol"""
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        # Preprocess image
        processed = self.preprocess_symbol(symbol_image)
        
        # Make prediction
        prediction = self.model.predict(processed, verbose=0)
        class_idx = np.argmax(prediction[0])
        confidence = prediction[0][class_idx]
        
        # Decode prediction
        class_name = self.class_names[class_idx]
        shape, shading = class_name.split('_')
        
        return shape, shading, confidence
    
    def preprocess_symbol(self, symbol_image):
        """Preprocess symbol image for prediction"""
        # Resize to model input size
        resized = cv2.resize(symbol_image, self.input_size)
        
        # Convert to grayscale if needed
        if len(resized.shape) == 3:
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        else:
            gray = resized
        
        # Normalize to 0-1
        normalized = gray.astype(np.float32) / 255.0
        
        # Add batch and channel dimensions
        return normalized.reshape(1, *self.input_size, 1)
    
    def save_model(self, filepath):
        """Save trained model"""
        if self.model is not None:
            self.model.save(filepath)
            print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load trained model"""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
    
    def plot_training_history(self, history):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot accuracy
        ax1.plot(history.history['accuracy'], label='Training Accuracy')
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        
        # Plot loss
        ax2.plot(history.history['loss'], label='Training Loss')
        ax2.plot(history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig('training_history.png')
        plt.show()

def create_sample_data_structure():
    """Create directory structure for training data"""
    base_dir = 'training_data'
    classes = [
        'oval_solid', 'oval_striped', 'oval_empty',
        'diamond_solid', 'diamond_striped', 'diamond_empty',
        'squiggle_solid', 'squiggle_striped', 'squiggle_empty'
    ]
    
    os.makedirs(base_dir, exist_ok=True)
    for class_name in classes:
        os.makedirs(os.path.join(base_dir, class_name), exist_ok=True)
    
    print(f"Created directory structure in {base_dir}")
    print("Please add your training images to the appropriate subdirectories:")
    for class_name in classes:
        print(f"  - {base_dir}/{class_name}/")

if __name__ == "__main__":
    # Create sample data structure
    create_sample_data_structure()
    
    # Example usage:
    print("\nTo train the model:")
    print("1. Add training images to the created directories")
    print("2. Run: python train_cnn.py")
