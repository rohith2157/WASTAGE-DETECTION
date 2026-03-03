"""
Waste Classification - MobileNetV2 Training
============================================
Train a MobileNetV2 model for waste classification using transfer learning.

Uses preprocessed_dataset/ with 224x224 images.
7 Classes: battery, biological, clothes, metal, paper, plastic, white-glass
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import json
from datetime import datetime

# ============================================
# CONFIGURATION
# ============================================

DATASET_PATH = "preprocessed_dataset"
OUTPUT_DIR = "trained_model"

# Model settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
FINE_TUNE_LEARNING_RATE = 0.0001

# Data augmentation settings
AUGMENTATION = True

# ============================================
# DATA GENERATORS
# ============================================

def create_data_generators(dataset_path, batch_size):
    """Create train, validation, and test data generators."""
    
    print("\n" + "="*60)
    print("📊 LOADING DATA")
    print("="*60)
    
    # Training data with augmentation
    if AUGMENTATION:
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            vertical_flip=False,
            zoom_range=0.2,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )
        print("✅ Data augmentation ENABLED")
    else:
        train_datagen = ImageDataGenerator(rescale=1./255)
        print("⚠️  Data augmentation DISABLED")
    
    # Validation and test - only rescale
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Load training data
    train_generator = train_datagen.flow_from_directory(
        os.path.join(dataset_path, 'train'),
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )
    
    # Load validation data
    val_generator = val_test_datagen.flow_from_directory(
        os.path.join(dataset_path, 'val'),
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    # Load test data
    test_generator = val_test_datagen.flow_from_directory(
        os.path.join(dataset_path, 'test'),
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    # Get class names
    class_names = list(train_generator.class_indices.keys())
    num_classes = len(class_names)
    
    print(f"\n📊 Dataset Summary:")
    print(f"   - Training samples: {train_generator.samples}")
    print(f"   - Validation samples: {val_generator.samples}")
    print(f"   - Test samples: {test_generator.samples}")
    print(f"   - Number of classes: {num_classes}")
    print(f"   - Classes: {class_names}")
    
    return train_generator, val_generator, test_generator, class_names, num_classes

# ============================================
# MODEL BUILDING
# ============================================

def build_model(num_classes):
    """Build MobileNetV2 model with transfer learning."""
    
    print("\n" + "="*60)
    print("🏗️  BUILDING MODEL")
    print("="*60)
    
    # Load MobileNetV2 with ImageNet weights (without top layers)
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    # Create model
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"✅ Model built successfully!")
    print(f"   - Base model: MobileNetV2 (frozen)")
    print(f"   - Total parameters: {model.count_params():,}")
    print(f"   - Trainable parameters: {sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]):,}")
    
    return model, base_model

def unfreeze_and_finetune(model, base_model, num_layers_to_unfreeze=30):
    """Unfreeze top layers and fine-tune with lower learning rate."""
    
    print("\n" + "="*60)
    print("🔓 FINE-TUNING: Unfreezing top layers")
    print("="*60)
    
    # Unfreeze base model
    base_model.trainable = True
    
    # Freeze all layers except the last `num_layers_to_unfreeze`
    for layer in base_model.layers[:-num_layers_to_unfreeze]:
        layer.trainable = False
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=Adam(learning_rate=FINE_TUNE_LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    trainable_count = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    print(f"✅ Unfroze last {num_layers_to_unfreeze} layers")
    print(f"   - Trainable parameters: {trainable_count:,}")
    print(f"   - Learning rate: {FINE_TUNE_LEARNING_RATE}")
    
    return model

# ============================================
# TRAINING
# ============================================

def train_model(model, train_gen, val_gen, epochs, phase="initial"):
    """Train the model."""
    
    print("\n" + "="*60)
    print(f"🚀 TRAINING - {phase.upper()} PHASE")
    print("="*60)
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            os.path.join(OUTPUT_DIR, f'best_model_{phase}.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Calculate steps
    steps_per_epoch = train_gen.samples // train_gen.batch_size
    validation_steps = val_gen.samples // val_gen.batch_size
    
    print(f"   - Epochs: {epochs}")
    print(f"   - Steps per epoch: {steps_per_epoch}")
    print(f"   - Validation steps: {validation_steps}")
    
    # Train
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    return history

# ============================================
# EVALUATION
# ============================================

def evaluate_model(model, test_gen, class_names):
    """Evaluate model on test set."""
    
    print("\n" + "="*60)
    print("📊 EVALUATING MODEL")
    print("="*60)
    
    # Evaluate
    test_loss, test_accuracy = model.evaluate(test_gen, verbose=1)
    
    print(f"\n✅ Test Results:")
    print(f"   - Test Loss: {test_loss:.4f}")
    print(f"   - Test Accuracy: {test_accuracy*100:.2f}%")
    
    # Get predictions for confusion matrix
    predictions = model.predict(test_gen, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = test_gen.classes
    
    # Per-class accuracy
    print(f"\n📊 Per-Class Accuracy:")
    print("-" * 40)
    
    for i, cls in enumerate(class_names):
        mask = true_classes == i
        if mask.sum() > 0:
            cls_acc = (predicted_classes[mask] == i).mean() * 100
            print(f"   {cls:15} : {cls_acc:.1f}%")
    
    return test_loss, test_accuracy, predictions, predicted_classes, true_classes

def plot_training_history(history1, history2=None):
    """Plot training history."""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Combine histories if fine-tuning was done
    if history2:
        acc = history1.history['accuracy'] + history2.history['accuracy']
        val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
        loss = history1.history['loss'] + history2.history['loss']
        val_loss = history1.history['val_loss'] + history2.history['val_loss']
        
        # Mark fine-tuning start
        ft_start = len(history1.history['accuracy'])
    else:
        acc = history1.history['accuracy']
        val_acc = history1.history['val_accuracy']
        loss = history1.history['loss']
        val_loss = history1.history['val_loss']
        ft_start = None
    
    epochs_range = range(1, len(acc) + 1)
    
    # Accuracy plot
    axes[0].plot(epochs_range, acc, 'b-', label='Training Accuracy', linewidth=2)
    axes[0].plot(epochs_range, val_acc, 'r-', label='Validation Accuracy', linewidth=2)
    if ft_start:
        axes[0].axvline(x=ft_start, color='g', linestyle='--', label='Fine-tuning Start')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Training and Validation Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss plot
    axes[1].plot(epochs_range, loss, 'b-', label='Training Loss', linewidth=2)
    axes[1].plot(epochs_range, val_loss, 'r-', label='Validation Loss', linewidth=2)
    if ft_start:
        axes[1].axvline(x=ft_start, color='g', linestyle='--', label='Fine-tuning Start')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Training and Validation Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_history.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n📊 Training history saved to '{OUTPUT_DIR}/training_history.png'")

def save_model_and_metadata(model, class_names, test_accuracy):
    """Save model and metadata."""
    
    print("\n" + "="*60)
    print("💾 SAVING MODEL")
    print("="*60)
    
    # Save Keras model
    model_path = os.path.join(OUTPUT_DIR, 'waste_classifier.keras')
    model.save(model_path)
    print(f"✅ Keras model saved: {model_path}")
    
    # Save as TFLite for mobile deployment
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    tflite_path = os.path.join(OUTPUT_DIR, 'waste_classifier.tflite')
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    print(f"✅ TFLite model saved: {tflite_path}")
    
    # Save class names and metadata
    metadata = {
        'class_names': class_names,
        'input_size': [224, 224, 3],
        'test_accuracy': float(test_accuracy),
        'model_type': 'MobileNetV2',
        'normalization': '0-1 (divide by 255)',
        'created': datetime.now().isoformat()
    }
    
    metadata_path = os.path.join(OUTPUT_DIR, 'model_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✅ Metadata saved: {metadata_path}")
    
    # Save class names as simple text file
    labels_path = os.path.join(OUTPUT_DIR, 'labels.txt')
    with open(labels_path, 'w') as f:
        for cls in class_names:
            f.write(f"{cls}\n")
    print(f"✅ Labels saved: {labels_path}")

# ============================================
# MAIN
# ============================================

def main():
    print("\n" + "="*60)
    print("🗑️  WASTE CLASSIFICATION - MOBILENETV2 TRAINING")
    print("="*60)
    print(f"TensorFlow version: {tf.__version__}")
    print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Check dataset
    if not os.path.exists(DATASET_PATH):
        print(f"❌ ERROR: Dataset not found at '{DATASET_PATH}'")
        return
    
    # Load data
    train_gen, val_gen, test_gen, class_names, num_classes = create_data_generators(
        DATASET_PATH, BATCH_SIZE
    )
    
    # Build model
    model, base_model = build_model(num_classes)
    
    # Phase 1: Train with frozen base
    print("\n" + "="*60)
    print("📌 PHASE 1: Training classification head (base frozen)")
    print("="*60)
    history1 = train_model(model, train_gen, val_gen, epochs=15, phase="phase1")
    
    # Phase 2: Fine-tune with unfrozen top layers
    print("\n" + "="*60)
    print("📌 PHASE 2: Fine-tuning top layers")
    print("="*60)
    model = unfreeze_and_finetune(model, base_model, num_layers_to_unfreeze=30)
    history2 = train_model(model, train_gen, val_gen, epochs=EPOCHS-15, phase="phase2")
    
    # Evaluate
    test_loss, test_accuracy, predictions, pred_classes, true_classes = evaluate_model(
        model, test_gen, class_names
    )
    
    # Plot history
    plot_training_history(history1, history2)
    
    # Save model
    save_model_and_metadata(model, class_names, test_accuracy)
    
    # Final summary
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print("="*60)
    print(f"""
📊 Final Results:
   - Test Accuracy: {test_accuracy*100:.2f}%
   - Test Loss: {test_loss:.4f}

📁 Output files in '{OUTPUT_DIR}/':
   - waste_classifier.keras  (Full Keras model)
   - waste_classifier.tflite (Mobile/Edge deployment)
   - model_metadata.json     (Class names & config)
   - labels.txt              (Class labels)
   - training_history.png    (Training curves)

🚀 Ready for OpenCV inference!
""")

if __name__ == "__main__":
    main()
