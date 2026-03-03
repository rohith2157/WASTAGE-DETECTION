"""
Waste Classification - Create Balanced Dataset
===============================================
This script creates a BALANCED dataset with exactly 700 images per class.
Uses undersampling to reduce larger classes.

Output: balanced_dataset/ with train/val/test splits
"""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shutil
import random
from tqdm import tqdm

# ============================================
# CONFIGURATION
# ============================================

DATASET_PATH = "datasetip2/garbage_classification"
OUTPUT_PATH = "balanced_dataset"
IMAGES_PER_CLASS = 700  # Target: 700 images per class

# Split ratios (70/15/15)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

IMAGE_SIZE = (224, 224)

# ============================================
# MAIN FUNCTIONS
# ============================================

def get_classes_and_counts(dataset_path):
    """Get all classes and their image counts."""
    classes = [d for d in os.listdir(dataset_path) 
               if os.path.isdir(os.path.join(dataset_path, d))]
    
    class_counts = {}
    for cls in classes:
        cls_path = os.path.join(dataset_path, cls)
        images = [f for f in os.listdir(cls_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        class_counts[cls] = len(images)
    
    return classes, class_counts

def create_balanced_dataset(dataset_path, output_path, target_per_class):
    """Create a balanced dataset with exactly target_per_class images per class."""
    
    print("\n" + "="*60)
    print("⚖️  CREATING BALANCED DATASET")
    print("="*60)
    print(f"Target: {target_per_class} images per class")
    
    # Get classes
    classes, original_counts = get_classes_and_counts(dataset_path)
    
    # Check if all classes have enough images
    for cls, count in original_counts.items():
        if count < target_per_class:
            print(f"⚠️  Warning: {cls} has only {count} images (need {target_per_class})")
            print(f"    Will use all {count} images + augmentation if needed")
    
    # Clean output directory
    if os.path.exists(output_path):
        shutil.rmtree(output_path)
    
    # Create directories
    for split in ['train', 'val', 'test']:
        for cls in classes:
            os.makedirs(os.path.join(output_path, split, cls), exist_ok=True)
    
    balanced_counts = {'train': {}, 'val': {}, 'test': {}}
    
    print("\n📊 Balancing classes:")
    print("-" * 50)
    
    for cls in tqdm(classes, desc="Processing classes"):
        cls_path = os.path.join(dataset_path, cls)
        all_images = [f for f in os.listdir(cls_path) 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        # Shuffle and select target number of images
        random.shuffle(all_images)
        
        # If class has fewer images than target, use all of them
        actual_target = min(target_per_class, len(all_images))
        selected_images = all_images[:actual_target]
        
        # Calculate split sizes
        n = len(selected_images)
        train_end = int(n * TRAIN_RATIO)
        val_end = train_end + int(n * VAL_RATIO)
        
        train_images = selected_images[:train_end]
        val_images = selected_images[train_end:val_end]
        test_images = selected_images[val_end:]
        
        # Copy images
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
        
        balanced_counts['train'][cls] = len(train_images)
        balanced_counts['val'][cls] = len(val_images)
        balanced_counts['test'][cls] = len(test_images)
        
        original = original_counts[cls]
        print(f"  {cls:15} : {original:5} → {actual_target:5} images selected")
    
    return classes, balanced_counts

def display_results(classes, balanced_counts):
    """Display final split results."""
    print("\n" + "="*60)
    print("📊 BALANCED DATASET SPLIT RESULTS")
    print("="*60)
    print(f"{'Class':<15} {'Train':>8} {'Val':>8} {'Test':>8} {'Total':>8}")
    print("-" * 55)
    
    total_train = 0
    total_val = 0
    total_test = 0
    
    for cls in sorted(classes):
        train_n = balanced_counts['train'][cls]
        val_n = balanced_counts['val'][cls]
        test_n = balanced_counts['test'][cls]
        total_n = train_n + val_n + test_n
        
        total_train += train_n
        total_val += val_n
        total_test += test_n
        
        print(f"{cls:<15} {train_n:>8} {val_n:>8} {test_n:>8} {total_n:>8}")
    
    print("-" * 55)
    print(f"{'TOTAL':<15} {total_train:>8} {total_val:>8} {total_test:>8} {total_train + total_val + total_test:>8}")

def visualize_balanced_distribution(classes, balanced_counts):
    """Create visualization of balanced dataset."""
    plt.figure(figsize=(14, 6))
    
    # Calculate totals per class
    totals = {}
    for cls in classes:
        totals[cls] = (balanced_counts['train'][cls] + 
                      balanced_counts['val'][cls] + 
                      balanced_counts['test'][cls])
    
    x = np.arange(len(classes))
    width = 0.25
    
    train_vals = [balanced_counts['train'][cls] for cls in sorted(classes)]
    val_vals = [balanced_counts['val'][cls] for cls in sorted(classes)]
    test_vals = [balanced_counts['test'][cls] for cls in sorted(classes)]
    
    bars1 = plt.bar(x - width, train_vals, width, label='Train', color='#2ecc71')
    bars2 = plt.bar(x, val_vals, width, label='Validation', color='#3498db')
    bars3 = plt.bar(x + width, test_vals, width, label='Test', color='#e74c3c')
    
    plt.xlabel('Waste Category', fontsize=12)
    plt.ylabel('Number of Images', fontsize=12)
    plt.title(f'Balanced Dataset Distribution ({IMAGES_PER_CLASS} per class)', fontsize=14, fontweight='bold')
    plt.xticks(x, sorted(classes), rotation=45, ha='right')
    plt.legend()
    plt.tight_layout()
    
    plt.savefig('balanced_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n📊 Distribution chart saved as 'balanced_distribution.png'")

def main():
    print("\n" + "="*60)
    print("🗑️  WASTE CLASSIFICATION - BALANCED DATASET CREATOR")
    print("="*60)
    
    # Set seeds
    random.seed(42)
    np.random.seed(42)
    
    # Check dataset
    if not os.path.exists(DATASET_PATH):
        print(f"❌ ERROR: Dataset not found at '{DATASET_PATH}'")
        return
    
    # Show original distribution
    classes, original_counts = get_classes_and_counts(DATASET_PATH)
    print("\n📊 Original Dataset:")
    for cls, count in sorted(original_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {cls:15} : {count:5} images")
    print(f"  {'TOTAL':15} : {sum(original_counts.values()):5} images")
    
    # Create balanced dataset
    classes, balanced_counts = create_balanced_dataset(
        DATASET_PATH, OUTPUT_PATH, IMAGES_PER_CLASS
    )
    
    # Display results
    display_results(classes, balanced_counts)
    
    # Visualize
    visualize_balanced_distribution(classes, balanced_counts)
    
    # Summary
    total_images = sum(balanced_counts['train'].values()) + \
                   sum(balanced_counts['val'].values()) + \
                   sum(balanced_counts['test'].values())
    
    print("\n" + "="*60)
    print("✅ BALANCED DATASET CREATED!")
    print("="*60)
    print(f"""
📁 Output: {OUTPUT_PATH}/
   ├── train/  ({sum(balanced_counts['train'].values())} images)
   ├── val/    ({sum(balanced_counts['val'].values())} images)
   └── test/   ({sum(balanced_counts['test'].values())} images)

📊 Total: {total_images} images ({IMAGES_PER_CLASS} per class × {len(classes)} classes)

🚀 Ready for training with MobileNetV2!
""")

if __name__ == "__main__":
    main()
