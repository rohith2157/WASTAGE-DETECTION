"""
Waste Classification - Preprocess Balanced Dataset
===================================================
Resize all images in balanced_dataset to 224x224 for MobileNetV2
"""

import os
import cv2
import numpy as np
from tqdm import tqdm

# ============================================
# CONFIGURATION
# ============================================

INPUT_PATH = "balanced_dataset"
OUTPUT_PATH = "preprocessed_dataset"
IMAGE_SIZE = (224, 224)  # MobileNetV2 input size

# ============================================
# PREPROCESSING FUNCTIONS
# ============================================

def preprocess_and_save_image(src_path, dst_path):
    """Load, preprocess, and save image."""
    # Read image
    img = cv2.imread(src_path)
    
    if img is None:
        return False
    
    # Resize to target size
    img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    
    # Save preprocessed image
    cv2.imwrite(dst_path, img)
    return True

def preprocess_dataset(input_path, output_path):
    """Preprocess entire dataset."""
    
    print("\n" + "="*60)
    print("🔄 PREPROCESSING BALANCED DATASET")
    print("="*60)
    print(f"Input:  {input_path}/")
    print(f"Output: {output_path}/")
    print(f"Target size: {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}")
    
    # Get all splits and classes
    splits = ['train', 'val', 'test']
    
    # Count total images
    total_images = 0
    for split in splits:
        split_path = os.path.join(input_path, split)
        if os.path.exists(split_path):
            for cls in os.listdir(split_path):
                cls_path = os.path.join(split_path, cls)
                if os.path.isdir(cls_path):
                    total_images += len([f for f in os.listdir(cls_path) 
                                        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    
    print(f"\n📊 Total images to process: {total_images}")
    
    processed = 0
    failed = 0
    
    with tqdm(total=total_images, desc="Preprocessing") as pbar:
        for split in splits:
            split_input = os.path.join(input_path, split)
            split_output = os.path.join(output_path, split)
            
            if not os.path.exists(split_input):
                continue
            
            for cls in os.listdir(split_input):
                cls_input = os.path.join(split_input, cls)
                cls_output = os.path.join(split_output, cls)
                
                if not os.path.isdir(cls_input):
                    continue
                
                # Create output directory
                os.makedirs(cls_output, exist_ok=True)
                
                # Process each image
                for img_name in os.listdir(cls_input):
                    if not img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                        continue
                    
                    src = os.path.join(cls_input, img_name)
                    
                    # Save as JPG for consistency
                    base_name = os.path.splitext(img_name)[0]
                    dst = os.path.join(cls_output, f"{base_name}.jpg")
                    
                    if preprocess_and_save_image(src, dst):
                        processed += 1
                    else:
                        failed += 1
                    
                    pbar.update(1)
    
    return processed, failed

def verify_output(output_path):
    """Verify preprocessed images."""
    print("\n" + "="*60)
    print("✅ VERIFICATION")
    print("="*60)
    
    splits = ['train', 'val', 'test']
    results = {}
    
    for split in splits:
        split_path = os.path.join(output_path, split)
        if not os.path.exists(split_path):
            continue
        
        results[split] = {}
        for cls in sorted(os.listdir(split_path)):
            cls_path = os.path.join(split_path, cls)
            if os.path.isdir(cls_path):
                count = len([f for f in os.listdir(cls_path) 
                            if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                results[split][cls] = count
    
    # Display results
    print(f"\n{'Class':<15} {'Train':>8} {'Val':>8} {'Test':>8} {'Total':>8}")
    print("-" * 55)
    
    classes = list(results['train'].keys())
    total_train = total_val = total_test = 0
    
    for cls in sorted(classes):
        t = results['train'].get(cls, 0)
        v = results['val'].get(cls, 0)
        te = results['test'].get(cls, 0)
        total_train += t
        total_val += v
        total_test += te
        print(f"{cls:<15} {t:>8} {v:>8} {te:>8} {t+v+te:>8}")
    
    print("-" * 55)
    print(f"{'TOTAL':<15} {total_train:>8} {total_val:>8} {total_test:>8} {total_train+total_val+total_test:>8}")
    
    # Check sample image size
    print("\n📐 Verifying image dimensions...")
    sample_path = os.path.join(output_path, 'train', classes[0])
    sample_img = os.listdir(sample_path)[0]
    img = cv2.imread(os.path.join(sample_path, sample_img))
    print(f"   Sample image size: {img.shape[1]}x{img.shape[0]} ✅")
    
    return total_train + total_val + total_test

def main():
    print("\n" + "="*60)
    print("🗑️  WASTE CLASSIFICATION - IMAGE PREPROCESSING")
    print("="*60)
    
    # Check input exists
    if not os.path.exists(INPUT_PATH):
        print(f"❌ ERROR: Input not found at '{INPUT_PATH}'")
        return
    
    # Preprocess
    processed, failed = preprocess_dataset(INPUT_PATH, OUTPUT_PATH)
    
    # Verify
    total = verify_output(OUTPUT_PATH)
    
    # Summary
    print("\n" + "="*60)
    print("✅ PREPROCESSING COMPLETE!")
    print("="*60)
    print(f"""
📊 Results:
   - Images processed: {processed}
   - Failed: {failed}
   - Image size: 224x224 pixels

📁 Output: {OUTPUT_PATH}/
   ├── train/  (Training images)
   ├── val/    (Validation images)
   └── test/   (Test images)

🚀 Ready for MobileNetV2 training!
""")

if __name__ == "__main__":
    main()
