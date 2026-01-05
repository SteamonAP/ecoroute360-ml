"""
Waste Classification Model Training
Trains a CNN to classify waste as dry or wet
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Configuration
IMG_SIZE = 224
BATCH_SIZE = 32                                     
EPOCHS = 10
DATASET_DIR = 'dataset'
MODEL_SAVE_PATH = 'model/waste_classifier.h5'

def create_model():
    """
    Create CNN model for binary classification (dry/wet)
    Architecture: Simple but effective for MVP
    """
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        
        # Convolutional blocks
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Flatten and dense layers
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        
        # Output layer (binary classification)
        layers.Dense(2, activation='softmax')  # 2 classes: dry, wet
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_model():
    """
    Train the model on dataset/dry and dataset/wet folders
    """
    print("🚀 Starting model training...")
    
    # Data augmentation for better generalization
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        validation_split=0.2  # 80% train, 20% validation
    )
    
    # Training data
    train_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )
    
    # Validation data
    validation_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )
    
    # Create model
    model = create_model()
    
    # Display model summary
    print("\n📊 Model Architecture:")
    model.summary()
    
    # Train
    print(f"\n🎓 Training for {EPOCHS} epochs...")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator,
        verbose=1
    )
    
    # Save model
    os.makedirs('model', exist_ok=True)
    model.save(MODEL_SAVE_PATH)
    print(f"\n✅ Model saved to {MODEL_SAVE_PATH}")
    
    # Print final metrics
    final_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    print(f"\n📈 Final Training Accuracy: {final_acc:.2%}")
    print(f"📈 Final Validation Accuracy: {final_val_acc:.2%}")
    
    return model, history

if __name__ == '__main__':
    # Check if dataset exists
    if not os.path.exists(DATASET_DIR):
        print("❌ Error: 'dataset' folder not found!")
        print("Please create 'dataset/dry' and 'dataset/wet' folders with images.")
        exit(1)
    
    # Check if dry and wet folders exist
    dry_path = os.path.join(DATASET_DIR, 'dry')
    wet_path = os.path.join(DATASET_DIR, 'wet')
    
    if not os.path.exists(dry_path) or not os.path.exists(wet_path):
        print("❌ Error: 'dataset/dry' and 'dataset/wet' folders are required!")
        exit(1)
    
    # Count images
    dry_count = len([f for f in os.listdir(dry_path) if f.endswith(('.jpg', '.jpeg', '.png'))])
    wet_count = len([f for f in os.listdir(wet_path) if f.endswith(('.jpg', '.jpeg', '.png'))])
    
    print(f"📁 Dataset found:")
    print(f"   - Dry waste: {dry_count} images")
    print(f"   - Wet waste: {wet_count} images")
    
    if dry_count == 0 or wet_count == 0:
        print("⚠️  Warning: One or both categories have no images!")
        print("Please add images to train the model.")
        exit(1)
    
    # Train
    model, history = train_model()
    
    print("\n🎉 Training complete! Model ready for deployment.")
