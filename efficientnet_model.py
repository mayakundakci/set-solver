"""
EfficientNet Model for Set Card Shape and Shading Classification
Hybrid approach: Classical CV for number/color + CNN for shape/shading
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB0
import numpy as np
import cv2
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

class SetCardEfficientNet:
    def __init__(self, input_size=(128, 128), num_classes=9):
        self.input_size = input_size
        self.num_classes = num_classes
        self.model = None
        self.base_model = None
        self.class_names = [
            'oval_solid', 'oval_striped', 'oval_empty',
            'diamond_solid', 'diamond_striped', 'diamond_empty', 
            'squiggle_solid', 'squiggle_striped', 'squiggle_empty'
        ]
        
    def create_model(self):
        """Create EfficientNet-based model for shape and shading classification"""
        # Load pre-trained EfficientNet (no top layers)
        self.base_model = EfficientNetB0(
            input_shape=(*self.input_size, 3),
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze base model initially
        self.base_model.trainable = False
        
        # Add custom classifier
        x = self.base_model.output
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        predictions = layers.Dense(self.num_classes, activation='softmax')(x)
        
        self.model = Model(inputs=self.base_model.input, outputs=predictions)
        
        return self.model
    
    def create_data_generator(self, data_dir, batch_size=32, validation_split=0.2):
        """Create data generators with EfficientNet-specific preprocessing"""
        # Data augmentation for training
        train_datagen = keras.preprocessing.image.ImageDataGenerator(
            preprocessing_function=tf.keras.applications.efficientnet.preprocess_input,
            rotation_range=20,
            width_shift_range=0.1,
            height_shift_range=0.1,
            brightness_range=[0.8, 1.2],
            zoom_range=0.1,
            horizontal_flip=False,  # Don't flip Set symbols
            fill_mode='nearest',
            validation_split=validation_split
        )
        
        # No augmentation for validation
        val_datagen = keras.preprocessing.image.ImageDataGenerator(
            preprocessing_function=tf.keras.applications.efficientnet.preprocess_input,
            validation_split=validation_split
        )
        
        # Training generator
        train_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=self.input_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='training',
            color_mode='rgb'
        )
        
        # Validation generator
        val_generator = val_datagen.flow_from_directory(
            data_dir,
            target_size=self.input_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='validation',
            color_mode='rgb'
        )
        
        return train_generator, val_generator
    
    def train_feature_extraction(self, data_dir, epochs=20, batch_size=16, validation_split=0.2):
        """Stage 1: Train only the classifier layers (feature extraction)"""
        if self.model is None:
            self.create_model()
        
        # Compile model for feature extraction
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Create data generators
        train_gen, val_gen = self.create_data_generator(
            data_dir, batch_size, validation_split
        )
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=5,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                'efficientnet_feature_extraction.h5',
                monitor='val_accuracy',
                save_best_only=True
            )
        ]
        
        print("🚀 Stage 1: Feature Extraction Training")
        print("=" * 50)
        
        # Train model
        history = self.model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def train_fine_tuning(self, data_dir, epochs=20, batch_size=16, validation_split=0.2):
        """Stage 2: Fine-tune some layers of the base model"""
        if self.model is None:
            raise ValueError("Model not created yet. Run train_feature_extraction first.")
        
        # Unfreeze some layers for fine-tuning
        self.base_model.trainable = True
        fine_tune_at = 100  # Unfreeze last 100 layers
        
        for layer in self.base_model.layers[:fine_tune_at]:
            layer.trainable = False
        
        # Recompile with lower learning rate
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001/10),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Create data generators
        train_gen, val_gen = self.create_data_generator(
            data_dir, batch_size, validation_split
        )
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=5,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                'set_card_efficientnet.h5',
                monitor='val_accuracy',
                save_best_only=True
            )
        ]
        
        print("\n🎯 Stage 2: Fine-tuning Training")
        print("=" * 50)
        
        # Fine-tune model
        history = self.model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def train_complete(self, data_dir, epochs_feature=20, epochs_fine=20, batch_size=16, validation_split=0.2):
        """Complete two-stage training process"""
        print("🎯 Set Card EfficientNet Training")
        print("=" * 50)
        
        # Stage 1: Feature extraction
        history1 = self.train_feature_extraction(
            data_dir, epochs_feature, batch_size, validation_split
        )
        
        # Stage 2: Fine-tuning
        history2 = self.train_fine_tuning(
            data_dir, epochs_fine, batch_size, validation_split
        )
        
        # Save final model
        self.save_model('set_card_efficientnet.h5')
        
        return history1, history2
    
    def predict_symbol(self, symbol_image):
        """Predict shape and shading for a single symbol"""
        if self.model is None:
            raise ValueError("Model not trained yet. Call train_complete() first.")
        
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
        """Preprocess symbol image for EfficientNet prediction"""
        # Resize to model input size
        resized = cv2.resize(symbol_image, self.input_size)
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Apply EfficientNet preprocessing
        processed = tf.keras.applications.efficientnet.preprocess_input(rgb)
        
        # Add batch dimension
        return np.expand_dims(processed, axis=0)
    
    def save_model(self, filepath):
        """Save trained model"""
        if self.model is not None:
            self.model.save(filepath)
            print(f"✅ Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load trained model"""
        self.model = keras.models.load_model(filepath)
        print(f"✅ Model loaded from {filepath}")
    
    def plot_training_history(self, history1, history2):
        """Plot training history for both stages"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Stage 1: Accuracy
        ax1.plot(history1.history['accuracy'], label='Training Accuracy')
        ax1.plot(history1.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Stage 1: Feature Extraction - Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        
        # Stage 1: Loss
        ax2.plot(history1.history['loss'], label='Training Loss')
        ax2.plot(history1.history['val_loss'], label='Validation Loss')
        ax2.set_title('Stage 1: Feature Extraction - Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        
        # Stage 2: Accuracy
        ax3.plot(history2.history['accuracy'], label='Training Accuracy')
        ax3.plot(history2.history['val_accuracy'], label='Validation Accuracy')
        ax3.set_title('Stage 2: Fine-tuning - Accuracy')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Accuracy')
        ax3.legend()
        
        # Stage 2: Loss
        ax4.plot(history2.history['loss'], label='Training Loss')
        ax4.plot(history2.history['val_loss'], label='Validation Loss')
        ax4.set_title('Stage 2: Fine-tuning - Loss')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Loss')
        ax4.legend()
        
        plt.tight_layout()
        plt.savefig('efficientnet_training_history.png', dpi=300, bbox_inches='tight')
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
    
    print(f"✅ Created directory structure in {base_dir}")
    print("Please add your training images to the appropriate subdirectories:")
    for class_name in classes:
        print(f"  - {base_dir}/{class_name}/")

if __name__ == "__main__":
    # Create sample data structure
    create_sample_data_structure()
    
    print("\nTo train the model:")
    print("1. Add training images to the created directories")
    print("2. Run: python train_efficientnet.py")
