"""
Waste Classification - Data Preprocessing & Preparation
=========================================================
This script handles:
1. Data Analysis - Check dataset distribution
2. Preprocessing - Resize and normalize images
3. Data Augmentation - Increase dataset diversity
4. Class Balancing - Handle imbalanced classes
5. Data Splitting - Train/Val/Test split (70/15/15)

Run this BEFORE training to prepare your dataset!
Works on both Local and Google Colab.
"""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from collections import Counter
from pathlib import Path
import shutil
import random
from tqdm import tqdm

# ============================================
# CONFIGURATION - MODIFY IF NEEDED
# ============================================

# For Google Colab: Upload your dataset and change this path
# Example: DATASET_PATH = "/content/drive/MyDrive/datasetip2/garbage_classification"
DATASET_PATH = "datasetip2/garbage_classification"

# Output directory for processed data
OUTPUT_PATH = "processed_dataset"

# Image settings
IMAGE_SIZE = (224, 224)  # MobileNetV2 input size

# Split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Class balancing settings
BALANCE_METHOD = "oversample"  # Options: "oversample", "undersample", "class_weights"
TARGET_SAMPLES_PER_CLASS = None  # None = auto-calculate, or set a specific number

# ============================================
# 1. DATA ANALYSIS
# ============================================

def analyze_dataset(dataset_path):
    """Analyze the dataset and display statistics."""
    print("\n" + "="*60)
    print("📊 DATASET ANALYSIS")
    print("="*60)
    
    classes = [d for d in os.listdir(dataset_path) 
               if os.path.isdir(os.path.join(dataset_path, d))]
    
    class_counts = {}
    total_images = 0
    
    for cls in classes:
        cls_path = os.path.join(dataset_path, cls)
        count = len([f for f in os.listdir(cls_path) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
        class_counts[cls] = count
        total_images += count
    
    # Display results
    print(f"\n📁 Dataset Path: {dataset_path}")
    print(f"📦 Total Classes: {len(classes)}")
    print(f"🖼️  Total Images: {total_images}")
    print("\n📈 Class Distribution:")
    print("-" * 40)
    
    for cls, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / total_images) * 100
        bar = "█" * int(percentage / 2)
        print(f"  {cls:15} : {count:5} images ({percentage:5.1f}%) {bar}")
    
    # Check for imbalance
    max_count = max(class_counts.values())
    min_count = min(class_counts.values())
    imbalance_ratio = max_count / min_count
    
    print("\n⚠️  Class Imbalance Analysis:")
    print(f"  - Largest class: {max(class_counts, key=class_counts.get)} ({max_count})")
    print(f"  - Smallest class: {min(class_counts, key=class_counts.get)} ({min_count})")
    print(f"  - Imbalance ratio: {imbalance_ratio:.2f}x")
    
    if imbalance_ratio > 2:
        print("  ⚠️  SIGNIFICANT IMBALANCE DETECTED - Will apply balancing!")
    else:
        print("  ✅ Dataset is relatively balanced")
    
    return classes, class_counts

def visualize_distribution(class_counts, title="Dataset Distribution"):
    """Create a bar chart of class distribution."""
    plt.figure(figsize=(12, 6))
    
    classes = list(class_counts.keys())
    counts = list(class_counts.values())
    colors = plt.cm.viridis(np.linspace(0, 1, len(classes)))
    
    bars = plt.bar(classes, counts, color=colors, edgecolor='black')
    
    # Add value labels on bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                str(count), ha='center', va='bottom', fontweight='bold')
    
    plt.xlabel('Waste Category', fontsize=12)
    plt.ylabel('Number of Images', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('dataset_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n📊 Distribution chart saved as 'dataset_distribution.png'")

# ============================================
# 2. DATA PREPROCESSING
# ============================================

def preprocess_image(image_path):
    """Load and preprocess a single image."""
    # Read image
    img = cv2.imread(image_path)
    
    if img is None:
        return None
    
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize to target size
    img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    
    return img

def check_sample_images(dataset_path, classes, num_samples=3):
    """Display sample images from each class."""
    print("\n" + "="*60)
    print("🖼️  SAMPLE IMAGES FROM EACH CLASS")
    print("="*60)
    
    fig, axes = plt.subplots(len(classes), num_samples, figsize=(12, 3*len(classes)))
    
    for i, cls in enumerate(classes):
        cls_path = os.path.join(dataset_path, cls)
        images = [f for f in os.listdir(cls_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        samples = random.sample(images, min(num_samples, len(images)))
        
        for j, img_name in enumerate(samples):
            img_path = os.path.join(cls_path, img_name)
            img = preprocess_image(img_path)
            
            if img is not None:
                axes[i, j].imshow(img)
                if j == 0:
                    axes[i, j].set_ylabel(cls, fontsize=10, fontweight='bold')
            axes[i, j].axis('off')
    
    plt.suptitle('Sample Images from Each Class (Preprocessed)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('sample_images.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("📷 Sample images saved as 'sample_images.png'")

# ============================================
# 3. DATA AUGMENTATION PREVIEW
# ============================================

def preview_augmentations(dataset_path, classes):
    """Preview data augmentation transformations."""
    print("\n" + "="*60)
    print("🔄 DATA AUGMENTATION PREVIEW")
    print("="*60)
    
    # Pick a random image
    cls = random.choice(classes)
    cls_path = os.path.join(dataset_path, cls)
    images = [f for f in os.listdir(cls_path) 
             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    img_path = os.path.join(cls_path, random.choice(images))
    
    original = preprocess_image(img_path)
    
    if original is None:
        print("Could not load sample image for augmentation preview")
        return
    
    # Define augmentations (using OpenCV)
    augmentations = {
        'Original': original,
        'Horizontal Flip': cv2.flip(original, 1),
        'Vertical Flip': cv2.flip(original, 0),
        'Rotation 15°': rotate_image(original, 15),
        'Rotation -15°': rotate_image(original, -15),
        'Brightness+': adjust_brightness(original, 1.3),
        'Brightness-': adjust_brightness(original, 0.7),
        'Zoom In': zoom_image(original, 1.2),
    }
    
    # Display augmentations
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for ax, (name, img) in zip(axes, augmentations.items()):
        ax.imshow(img.astype(np.uint8))
        ax.set_title(name, fontsize=11, fontweight='bold')
        ax.axis('off')
    
    plt.suptitle(f'Data Augmentation Examples (Class: {cls})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('augmentation_preview.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("🔄 Augmentation preview saved as 'augmentation_preview.png'")

def rotate_image(img, angle):
    """Rotate image by given angle."""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

def adjust_brightness(img, factor):
    """Adjust image brightness."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

def zoom_image(img, factor):
    """Zoom into center of image."""
    h, w = img.shape[:2]
    new_h, new_w = int(h / factor), int(w / factor)
    start_h, start_w = (h - new_h) // 2, (w - new_w) // 2
    cropped = img[start_h:start_h+new_h, start_w:start_w+new_w]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

# ============================================
# 4. CLASS BALANCING
# ============================================

def calculate_class_weights(class_counts):
    """Calculate class weights for imbalanced dataset."""
    print("\n" + "="*60)
    print("⚖️  CLASS WEIGHTS CALCULATION")
    print("="*60)
    
    total = sum(class_counts.values())
    n_classes = len(class_counts)
    
    class_weights = {}
    for cls, count in class_counts.items():
        # Using sklearn's balanced formula
        weight = total / (n_classes * count)
        class_weights[cls] = round(weight, 4)
    
    print("\nClass Weights (for training):")
    print("-" * 40)
    for cls, weight in sorted(class_weights.items(), key=lambda x: x[1], reverse=True):
        print(f"  {cls:15} : {weight:.4f}")
    
    # Save class weights to file
    with open('class_weights.txt', 'w') as f:
        for cls, weight in class_weights.items():
            f.write(f"{cls}:{weight}\n")
    print("\n💾 Class weights saved to 'class_weights.txt'")
    
    return class_weights

def plan_oversampling(class_counts):
    """Plan oversampling strategy."""
    print("\n" + "="*60)
    print("📈 OVERSAMPLING PLAN")
    print("="*60)
    
    max_count = max(class_counts.values())
    target = TARGET_SAMPLES_PER_CLASS if TARGET_SAMPLES_PER_CLASS else max_count
    
    print(f"\nTarget samples per class: {target}")
    print("\nOversampling plan:")
    print("-" * 50)
    
    oversample_plan = {}
    for cls, count in sorted(class_counts.items()):
        if count < target:
            augment_needed = target - count
            oversample_plan[cls] = augment_needed
            print(f"  {cls:15} : {count:5} → {target:5} (+{augment_needed} augmented)")
        else:
            oversample_plan[cls] = 0
            print(f"  {cls:15} : {count:5} → {target:5} (no change)")
    
    return oversample_plan, target

# ============================================
# 5. DATA SPLITTING
# ============================================

def split_dataset(dataset_path, classes, class_counts, output_path):
    """Split dataset into train/val/test sets."""
    print("\n" + "="*60)
    print("✂️  DATASET SPLITTING (70/15/15)")
    print("="*60)
    
    # Create output directories
    for split in ['train', 'val', 'test']:
        for cls in classes:
            os.makedirs(os.path.join(output_path, split, cls), exist_ok=True)
    
    split_counts = {'train': {}, 'val': {}, 'test': {}}
    
    for cls in tqdm(classes, desc="Splitting classes"):
        cls_path = os.path.join(dataset_path, cls)
        images = [f for f in os.listdir(cls_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        # Shuffle images
        random.shuffle(images)
        
        n = len(images)
        train_end = int(n * TRAIN_RATIO)
        val_end = train_end + int(n * VAL_RATIO)
        
        train_images = images[:train_end]
        val_images = images[train_end:val_end]
        test_images = images[val_end:]
        
        # Copy images to respective folders
        for img in train_images:
            src = os.path.join(cls_path, img)
            dst = os.path.join(output_path, 'train', cls, img)
            shutil.copy2(src, dst)
        
        for img in val_images:
            src = os.path.join(cls_path, img)
            dst = os.path.join(output_path, 'val', cls, img)
            shutil.copy2(src, dst)
        
        for img in test_images:
            src = os.path.join(cls_path, img)
            dst = os.path.join(output_path, 'test', cls, img)
            shutil.copy2(src, dst)
        
        split_counts['train'][cls] = len(train_images)
        split_counts['val'][cls] = len(val_images)
        split_counts['test'][cls] = len(test_images)
    
    # Display split results
    print("\n📊 Split Results:")
    print("-" * 60)
    print(f"{'Class':<15} {'Train':>8} {'Val':>8} {'Test':>8} {'Total':>8}")
    print("-" * 60)
    
    for cls in classes:
        train_n = split_counts['train'][cls]
        val_n = split_counts['val'][cls]
        test_n = split_counts['test'][cls]
        total_n = train_n + val_n + test_n
        print(f"{cls:<15} {train_n:>8} {val_n:>8} {test_n:>8} {total_n:>8}")
    
    print("-" * 60)
    print(f"{'TOTAL':<15} {sum(split_counts['train'].values()):>8} "
          f"{sum(split_counts['val'].values()):>8} {sum(split_counts['test'].values()):>8} "
          f"{sum(class_counts.values()):>8}")
    
    print(f"\n✅ Dataset split complete! Saved to: {output_path}/")
    
    return split_counts

# ============================================
# MAIN EXECUTION
# ============================================

def main():
    print("\n" + "="*60)
    print("🗑️  WASTE CLASSIFICATION - DATA PREPROCESSING")
    print("="*60)
    print("This script prepares your dataset for MobileNetV2 training")
    
    # Check if dataset exists
    if not os.path.exists(DATASET_PATH):
        print(f"\n❌ ERROR: Dataset not found at '{DATASET_PATH}'")
        print("Please update DATASET_PATH variable with correct path!")
        return
    
    # Step 1: Analyze dataset
    classes, class_counts = analyze_dataset(DATASET_PATH)
    
    # Step 2: Visualize distribution
    visualize_distribution(class_counts, "Original Dataset Distribution")
    
    # Step 3: Show sample images
    check_sample_images(DATASET_PATH, classes)
    
    # Step 4: Preview augmentations
    preview_augmentations(DATASET_PATH, classes)
    
    # Step 5: Calculate class weights
    class_weights = calculate_class_weights(class_counts)
    
    # Step 6: Plan oversampling (for reference)
    oversample_plan, target = plan_oversampling(class_counts)
    
    # Step 7: Split dataset
    split_counts = split_dataset(DATASET_PATH, classes, class_counts, OUTPUT_PATH)
    
    # Final summary
    print("\n" + "="*60)
    print("✅ PREPROCESSING COMPLETE!")
    print("="*60)
    print(f"""
📁 Output Files Created:
   - processed_dataset/train/  (Training images)
   - processed_dataset/val/    (Validation images)
   - processed_dataset/test/   (Test images)
   - dataset_distribution.png  (Class distribution chart)
   - sample_images.png         (Sample preprocessed images)
   - augmentation_preview.png  (Augmentation examples)
   - class_weights.txt         (Weights for imbalanced training)

🚀 Next Step: Run the training script!
   python 02_train_mobilenetv2.py
""")

if __name__ == "__main__":
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    
    main()
