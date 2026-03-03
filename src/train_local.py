"""
Waste Classification - MobileNetV2 Training (LOCAL - VS Code)
==============================================================
Runs locally on your machine (CPU/GPU if available)
Uses balanced_dataset for training
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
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

DATASET_PATH = "balanced_dataset"  # Use balanced dataset
OUTPUT_DIR = "trained_model_local"

# Model settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16  # Reduced for local machines
EPOCHS = 50
LEARNING_RATE = 0.001
FINE_TUNE_LEARNING_RATE = 0.0001

# ============================================
# SETUP
# ============================================

print("\n" + "="*60)
print("🗑️  WASTE CLASSIFICATION - LOCAL TRAINING (VS CODE)")
print("="*60)
print(f"TensorFlow version: {tf.__version__}")
print(f"Python version: {sys.version}")

# Check GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"✅ GPU detected: {gpus[0].name}")
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("✅ GPU memory growth enabled")
    except RuntimeError as e:
        print(f"⚠️  GPU config error: {e}")
else:
    print("⚠️  No GPU found - will use CPU (slower)")

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================
# 1. LOAD DATA
# ============================================

def load_data():
    """Load training, validation, and test data."""
    print("\n" + "="*60)
    print("📊 LOADING DATA")
    print("="*60)
    
    # Training data with augmentation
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
    
    # Validation and test - only rescale
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Load training data
    train_generator = train_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'train'),
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )
    
    # Load validation data
    val_generator = val_test_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'val'),
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    # Load test data
    test_generator = val_test_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'test'),
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    # Get class names
    class_names = list(train_generator.class_indices.keys())
    num_classes = len(class_names)
    
    print(f"\n✅ Data loaded successfully!")
    print(f"   📦 Train: {train_generator.samples} images")
    print(f"   📦 Val: {val_generator.samples} images")
    print(f"   📦 Test: {test_generator.samples} images")
    print(f"   📂 Classes: {class_names}")
    
    return train_generator, val_generator, test_generator, class_names, num_classes

# ============================================
# 2. BUILD MODEL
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
    
    print(f"✅ Model built!")
    print(f"   Total parameters: {model.count_params():,}")
    trainable = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    print(f"   Trainable parameters: {trainable:,}")
    
    return model, base_model

# ============================================
# 3. TRAINING PHASE 1
# ============================================

def train_phase1(model, train_gen, val_gen, epochs=15):
    """Train with frozen base model."""
    print("\n" + "="*60)
    print("🚀 PHASE 1: Training classification head (base frozen)")
    print("="*60)
    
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
            os.path.join(OUTPUT_DIR, 'best_model_phase1.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=0
        )
    ]
    
    print(f"   Epochs: {epochs}")
    print(f"   Batch size: {BATCH_SIZE}")
    
    history1 = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    print("✅ Phase 1 complete!")
    return history1

# ============================================
# 4. TRAINING PHASE 2
# ============================================

def train_phase2(model, base_model, train_gen, val_gen, epochs=35):
    """Fine-tune top layers."""
    print("\n" + "="*60)
    print("🔓 PHASE 2: Fine-tuning top layers")
    print("="*60)
    
    # Unfreeze base model
    base_model.trainable = True
    
    # Freeze all layers except the last 30
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=Adam(learning_rate=FINE_TUNE_LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    trainable = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    print(f"   Unfroze last 30 layers")
    print(f"   Trainable parameters: {trainable:,}")
    print(f"   Learning rate: {FINE_TUNE_LEARNING_RATE}")
    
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
            min_lr=1e-8,
            verbose=1
        ),
        ModelCheckpoint(
            os.path.join(OUTPUT_DIR, 'best_model_phase2.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=0
        )
    ]
    
    print(f"   Epochs: {epochs}")
    
    history2 = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    print("✅ Phase 2 complete!")
    return history2

# ============================================
# 5. EVALUATION
# ============================================

def evaluate_model(model, test_gen, class_names):
    """Evaluate on test set."""
    print("\n" + "="*60)
    print("📊 EVALUATING ON TEST SET")
    print("="*60)
    
    test_loss, test_accuracy = model.evaluate(test_gen, verbose=1)
    
    print(f"\n✅ Test Results:")
    print(f"   Loss: {test_loss:.4f}")
    print(f"   Accuracy: {test_accuracy*100:.2f}%")
    
    # Get predictions for per-class accuracy
    predictions = model.predict(test_gen, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = test_gen.classes
    
    print(f"\n📊 Per-Class Accuracy:")
    print("-" * 40)
    for i, cls in enumerate(class_names):
        mask = true_classes == i
        if mask.sum() > 0:
            cls_acc = (predicted_classes[mask] == i).mean() * 100
            print(f"   {cls:15}: {cls_acc:6.1f}%")
    
    return test_loss, test_accuracy

# ============================================
# 6. PLOT & SAVE
# ============================================

def plot_training_history(history1, history2):
    """Plot training curves."""
    print("\n📊 Plotting training history...")
    
    # Combine histories
    acc = history1.history['accuracy'] + history2.history['accuracy']
    val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
    loss = history1.history['loss'] + history2.history['loss']
    val_loss = history1.history['val_loss'] + history2.history['val_loss']
    
    ft_start = len(history1.history['accuracy'])
    epochs_range = range(1, len(acc) + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    axes[0].plot(epochs_range, acc, 'b-', label='Train', linewidth=2)
    axes[0].plot(epochs_range, val_acc, 'r-', label='Val', linewidth=2)
    axes[0].axvline(x=ft_start, color='g', linestyle='--', label='Fine-tune start')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].set_title('Training & Validation Accuracy', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Loss
    axes[1].plot(epochs_range, loss, 'b-', label='Train', linewidth=2)
    axes[1].plot(epochs_range, val_loss, 'r-', label='Val', linewidth=2)
    axes[1].axvline(x=ft_start, color='g', linestyle='--', label='Fine-tune start')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].set_title('Training & Validation Loss', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_history.png'), dpi=150, bbox_inches='tight')
    print(f"✅ Training curves saved!")
    plt.close()

def save_model(model, class_names, test_accuracy):
    """Save model and metadata."""
    print("\n" + "="*60)
    print("💾 SAVING MODEL")
    print("="*60)
    
    # Save Keras model
    model_path = os.path.join(OUTPUT_DIR, 'waste_classifier.keras')
    model.save(model_path)
    print(f"✅ Keras model: {model_path}")
    
    # Save TFLite for mobile
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    tflite_path = os.path.join(OUTPUT_DIR, 'waste_classifier.tflite')
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    print(f"✅ TFLite model: {tflite_path}")
    
    # Save metadata
    metadata = {
        'class_names': class_names,
        'input_size': [224, 224, 3],
        'test_accuracy': float(test_accuracy),
        'model_type': 'MobileNetV2',
        'created': datetime.now().isoformat()
    }
    
    metadata_path = os.path.join(OUTPUT_DIR, 'model_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✅ Metadata: {metadata_path}")
    
    # Save labels
    labels_path = os.path.join(OUTPUT_DIR, 'labels.txt')
    with open(labels_path, 'w') as f:
        for cls in class_names:
            f.write(f"{cls}\n")
    print(f"✅ Labels: {labels_path}")

# ============================================
# MAIN
# ============================================

def main():
    try:
        # Load data
        train_gen, val_gen, test_gen, class_names, num_classes = load_data()
        
        # Build model
        model, base_model = build_model(num_classes)
        
        # Phase 1: Train classification head
        history1 = train_phase1(model, train_gen, val_gen, epochs=15)
        
        # Phase 2: Fine-tune
        history2 = train_phase2(model, base_model, train_gen, val_gen, epochs=35)
        
        # Evaluate
        test_loss, test_accuracy = evaluate_model(model, test_gen, class_names)
        
        # Save
        plot_training_history(history1, history2)
        save_model(model, class_names, test_accuracy)
        
        # Summary
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETE!")
        print("="*60)
        print(f"""
📊 RESULTS:
   Test Accuracy: {test_accuracy*100:.2f}%
   Test Loss: {test_loss:.4f}

📁 Models saved in: {OUTPUT_DIR}/
   - waste_classifier.keras (Full model)
   - waste_classifier.tflite (Mobile deployment)
   - labels.txt (Class labels)
   - model_metadata.json (Config)
   - training_history.png (Charts)

🎉 Ready for inference!
""")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user!")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
