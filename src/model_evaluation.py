"""
Session 6: Model Testing & Evaluation
======================================
Comprehensive evaluation of the trained waste classification model.

This script performs:
1. Load test dataset (unseen data)
2. Run predictions with trained model
3. Compute performance metrics (accuracy, precision, recall, F1-score)
4. Generate confusion matrix
5. Analyze misclassifications
6. Experiment with confidence thresholds
7. Generate detailed evaluation report
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score,
    precision_score, 
    recall_score, 
    f1_score,
    precision_recall_fscore_support
)
import json
from datetime import datetime
import cv2
from collections import defaultdict

# ============================================
# CONFIGURATION
# ============================================

TEST_DATASET_PATH = "preprocessed_dataset/test"
MODEL_PATH = "trained_model_local/waste_classifier.keras"
OUTPUT_DIR = "evaluation_report"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# ============================================
# 1. LOAD TEST DATASET
# ============================================

def load_test_data():
    """Load the held-out test dataset."""
    print("\n" + "="*60)
    print(" LOADING TEST DATASET")
    print("="*60)
    
    # Only normalize, no augmentation for test data
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    test_generator = test_datagen.flow_from_directory(
        TEST_DATASET_PATH,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False  # Important: keep order for evaluation
    )
    
    class_names = list(test_generator.class_indices.keys())
    
    print(f"\n Test Data Loaded:")
    print(f"   - Total samples: {test_generator.samples}")
    print(f"   - Number of classes: {len(class_names)}")
    print(f"   - Classes: {class_names}")
    print(f"   - Batch size: {BATCH_SIZE}")
    
    # Show per-class counts
    print(f"\n Per-Class Sample Counts:")
    for cls in class_names:
        cls_path = os.path.join(TEST_DATASET_PATH, cls)
        count = len([f for f in os.listdir(cls_path) if f.endswith(('.jpg', '.jpeg', '.png'))])
        print(f"   {cls:15}: {count} images")
    
    return test_generator, class_names

# ============================================
# 2. LOAD MODEL & RUN PREDICTIONS
# ============================================

def load_model_and_predict(test_generator):
    """Load trained model and run predictions on test data."""
    print("\n" + "="*60)
    print(" LOADING MODEL & RUNNING PREDICTIONS")
    print("="*60)
    
    # Load model
    print(f"   Loading model from: {MODEL_PATH}")
    model = load_model(MODEL_PATH)
    print(f"    Model loaded successfully!")
    
    # Get predictions
    print(f"\n   Running inference on {test_generator.samples} images...")
    predictions = model.predict(test_generator, verbose=1)
    
    # Get predicted classes and confidence scores
    predicted_classes = np.argmax(predictions, axis=1)
    confidence_scores = np.max(predictions, axis=1)
    true_classes = test_generator.classes
    
    print(f"\n Predictions complete!")
    print(f"   - Average confidence: {np.mean(confidence_scores)*100:.2f}%")
    print(f"   - Min confidence: {np.min(confidence_scores)*100:.2f}%")
    print(f"   - Max confidence: {np.max(confidence_scores)*100:.2f}%")
    
    return model, predictions, predicted_classes, true_classes, confidence_scores

# ============================================
# 3. COMPUTE PERFORMANCE METRICS
# ============================================

def compute_metrics(true_classes, predicted_classes, class_names):
    """Compute comprehensive performance metrics."""
    print("\n" + "="*60)
    print(" COMPUTING PERFORMANCE METRICS")
    print("="*60)
    
    # Overall metrics
    accuracy = accuracy_score(true_classes, predicted_classes)
    precision_macro = precision_score(true_classes, predicted_classes, average='macro')
    recall_macro = recall_score(true_classes, predicted_classes, average='macro')
    f1_macro = f1_score(true_classes, predicted_classes, average='macro')
    
    precision_weighted = precision_score(true_classes, predicted_classes, average='weighted')
    recall_weighted = recall_score(true_classes, predicted_classes, average='weighted')
    f1_weighted = f1_score(true_classes, predicted_classes, average='weighted')
    
    print(f"\n OVERALL METRICS:")
    print("-" * 50)
    print(f"   Accuracy:           {accuracy*100:.2f}%")
    print(f"\n   Macro Average:")
    print(f"   - Precision:        {precision_macro*100:.2f}%")
    print(f"   - Recall:           {recall_macro*100:.2f}%")
    print(f"   - F1-Score:         {f1_macro*100:.2f}%")
    print(f"\n   Weighted Average:")
    print(f"   - Precision:        {precision_weighted*100:.2f}%")
    print(f"   - Recall:           {recall_weighted*100:.2f}%")
    print(f"   - F1-Score:         {f1_weighted*100:.2f}%")
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support = \
        precision_recall_fscore_support(true_classes, predicted_classes)
    
    print(f"\n PER-CLASS METRICS:")
    print("-" * 70)
    print(f"{'Class':<15} {'Precision':>12} {'Recall':>12} {'F1-Score':>12} {'Support':>10}")
    print("-" * 70)
    
    for i, cls in enumerate(class_names):
        print(f"{cls:<15} {precision_per_class[i]*100:>11.2f}% {recall_per_class[i]*100:>11.2f}% "
              f"{f1_per_class[i]*100:>11.2f}% {support[i]:>10}")
    
    print("-" * 70)
    
    # Full classification report
    full_report = classification_report(true_classes, predicted_classes, 
                                        target_names=class_names, output_dict=True)
    
    metrics = {
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'per_class': {
            cls: {
                'precision': precision_per_class[i],
                'recall': recall_per_class[i],
                'f1': f1_per_class[i],
                'support': int(support[i])
            } for i, cls in enumerate(class_names)
        },
        'full_report': full_report
    }
    
    return metrics

# ============================================
# 4. GENERATE CONFUSION MATRIX
# ============================================

def generate_confusion_matrix(true_classes, predicted_classes, class_names):
    """Generate and visualize confusion matrix."""
    print("\n" + "="*60)
    print(" GENERATING CONFUSION MATRIX")
    print("="*60)
    
    cm = confusion_matrix(true_classes, predicted_classes)
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    
    # Raw counts confusion matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_title('Confusion Matrix (Raw Counts)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Predicted Label', fontsize=12)
    axes[0].set_ylabel('True Label', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].tick_params(axis='y', rotation=0)
    
    # Normalized confusion matrix
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Predicted Label', fontsize=12)
    axes[1].set_ylabel('True Label', fontsize=12)
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].tick_params(axis='y', rotation=0)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f" Confusion matrix saved to '{OUTPUT_DIR}/confusion_matrix.png'")
    
    # Identify most confused pairs
    print(f"\n Most Confused Class Pairs:")
    print("-" * 50)
    
    confusion_pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                confusion_pairs.append((class_names[i], class_names[j], cm[i, j]))
    
    confusion_pairs.sort(key=lambda x: x[2], reverse=True)
    
    for true_cls, pred_cls, count in confusion_pairs[:5]:
        print(f"   {true_cls}  {pred_cls}: {count} misclassifications")
    
    return cm, cm_normalized

# ============================================
# 5. ANALYZE MISCLASSIFICATIONS
# ============================================

def analyze_misclassifications(test_generator, true_classes, predicted_classes, 
                                confidence_scores, class_names):
    """Analyze misclassified samples to identify patterns."""
    print("\n" + "="*60)
    print(" ANALYZING MISCLASSIFICATIONS")
    print("="*60)
    
    # Find misclassified indices
    misclassified_idx = np.where(predicted_classes != true_classes)[0]
    correctly_classified_idx = np.where(predicted_classes == true_classes)[0]
    
    print(f"\n Classification Summary:")
    print(f"   - Correctly classified: {len(correctly_classified_idx)} ({len(correctly_classified_idx)/len(true_classes)*100:.1f}%)")
    print(f"   - Misclassified: {len(misclassified_idx)} ({len(misclassified_idx)/len(true_classes)*100:.1f}%)")
    
    # Analyze misclassification patterns
    misclass_patterns = defaultdict(list)
    
    filenames = test_generator.filenames
    
    for idx in misclassified_idx:
        true_label = class_names[true_classes[idx]]
        pred_label = class_names[predicted_classes[idx]]
        confidence = confidence_scores[idx]
        filename = filenames[idx]
        
        pattern_key = f"{true_label}  {pred_label}"
        misclass_patterns[pattern_key].append({
            'filename': filename,
            'confidence': confidence
        })
    
    # Sort patterns by frequency
    sorted_patterns = sorted(misclass_patterns.items(), key=lambda x: len(x[1]), reverse=True)
    
    print(f"\n Misclassification Patterns (Top 10):")
    print("-" * 60)
    print(f"{'Pattern':<30} {'Count':>8} {'Avg Confidence':>15}")
    print("-" * 60)
    
    for pattern, items in sorted_patterns[:10]:
        avg_conf = np.mean([item['confidence'] for item in items])
        print(f"{pattern:<30} {len(items):>8} {avg_conf*100:>14.1f}%")
    
    # Confidence analysis
    print(f"\n Confidence Analysis:")
    print("-" * 50)
    
    correct_conf = confidence_scores[correctly_classified_idx]
    incorrect_conf = confidence_scores[misclassified_idx]
    
    print(f"   Correct predictions:")
    print(f"      - Mean confidence: {np.mean(correct_conf)*100:.2f}%")
    print(f"      - Std confidence:  {np.std(correct_conf)*100:.2f}%")
    print(f"   Incorrect predictions:")
    print(f"      - Mean confidence: {np.mean(incorrect_conf)*100:.2f}%")
    print(f"      - Std confidence:  {np.std(incorrect_conf)*100:.2f}%")
    
    # Visualize misclassified examples
    visualize_misclassifications(test_generator, misclassified_idx, 
                                  true_classes, predicted_classes, 
                                  confidence_scores, class_names)
    
    return misclass_patterns, len(misclassified_idx)

def visualize_misclassifications(test_generator, misclassified_idx, 
                                  true_classes, predicted_classes,
                                  confidence_scores, class_names):
    """Visualize sample misclassified images."""
    
    if len(misclassified_idx) == 0:
        print("   No misclassifications to visualize!")
        return
    
    # Select up to 12 random misclassified samples
    n_samples = min(12, len(misclassified_idx))
    sample_idx = np.random.choice(misclassified_idx, n_samples, replace=False)
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()
    
    for i, idx in enumerate(sample_idx):
        # Load image
        img_path = os.path.join(TEST_DATASET_PATH, test_generator.filenames[idx])
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        true_label = class_names[true_classes[idx]]
        pred_label = class_names[predicted_classes[idx]]
        conf = confidence_scores[idx]
        
        axes[i].imshow(img)
        axes[i].set_title(f"True: {true_label}\nPred: {pred_label} ({conf*100:.1f}%)", 
                         fontsize=10, color='red')
        axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(n_samples, 12):
        axes[i].axis('off')
    
    plt.suptitle('Sample Misclassified Images', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'misclassified_samples.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n Misclassification samples saved to '{OUTPUT_DIR}/misclassified_samples.png'")

# ============================================
# 6. EXPERIMENT WITH THRESHOLDS
# ============================================

def experiment_with_thresholds(predictions, true_classes, confidence_scores, class_names):
    """Experiment with confidence thresholds to improve predictions."""
    print("\n" + "="*60)
    print(" EXPERIMENTING WITH CONFIDENCE THRESHOLDS")
    print("="*60)
    
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
    results = []
    
    print(f"\n{'Threshold':>12} {'Accuracy':>12} {'Coverage':>12} {'Rejected':>12}")
    print("-" * 55)
    
    for threshold in thresholds:
        # Filter predictions by confidence threshold
        mask = confidence_scores >= threshold
        filtered_pred = np.argmax(predictions[mask], axis=1)
        filtered_true = true_classes[mask]
        
        if len(filtered_true) > 0:
            accuracy = accuracy_score(filtered_true, filtered_pred)
            coverage = len(filtered_true) / len(true_classes)
            rejected = 1 - coverage
        else:
            accuracy = 0
            coverage = 0
            rejected = 1
        
        results.append({
            'threshold': threshold,
            'accuracy': accuracy,
            'coverage': coverage,
            'rejected': rejected
        })
        
        print(f"{threshold:>12.0%} {accuracy*100:>11.2f}% {coverage*100:>11.2f}% {rejected*100:>11.2f}%")
    
    # Plot threshold analysis
    fig, ax = plt.subplots(figsize=(10, 6))
    
    thresholds = [r['threshold'] for r in results]
    accuracies = [r['accuracy'] * 100 for r in results]
    coverages = [r['coverage'] * 100 for r in results]
    
    ax.plot(thresholds, accuracies, 'bo-', linewidth=2, markersize=8, label='Accuracy')
    ax.plot(thresholds, coverages, 'go-', linewidth=2, markersize=8, label='Coverage')
    
    ax.set_xlabel('Confidence Threshold', fontsize=12)
    ax.set_ylabel('Percentage (%)', fontsize=12)
    ax.set_title('Accuracy vs Coverage at Different Confidence Thresholds', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.45, 0.95)
    ax.set_ylim(0, 105)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'threshold_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n Threshold analysis saved to '{OUTPUT_DIR}/threshold_analysis.png'")
    
    return results

# ============================================
# 7. GENERATE EVALUATION REPORT
# ============================================

def generate_report(metrics, cm, misclass_count, threshold_results, class_names):
    """Generate comprehensive evaluation report."""
    print("\n" + "="*60)
    print(" GENERATING EVALUATION REPORT")
    print("="*60)
    
    report = {
        'title': 'Waste Classification Model - Evaluation Report',
        'generated': datetime.now().isoformat(),
        'model': 'MobileNetV2',
        'test_samples': int(np.sum(cm)),
        'overall_metrics': {
            'accuracy': metrics['accuracy'],
            'precision_macro': metrics['precision_macro'],
            'recall_macro': metrics['recall_macro'],
            'f1_macro': metrics['f1_macro']
        },
        'per_class_metrics': metrics['per_class'],
        'confusion_matrix': cm.tolist(),
        'misclassifications': misclass_count,
        'threshold_experiments': threshold_results,
        'class_names': class_names
    }
    
    # Save JSON report
    with open(os.path.join(OUTPUT_DIR, 'evaluation_report.json'), 'w') as f:
        json.dump(report, f, indent=2)
    
    # Generate markdown report
    md_report = f"""# Waste Classification Model - Evaluation Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**Model:** MobileNetV2 (Transfer Learning)  
**Test Samples:** {int(np.sum(cm))}

---

##  Overall Performance Metrics

| Metric | Value |
|--------|-------|
| **Accuracy** | {metrics['accuracy']*100:.2f}% |
| **Precision (Macro)** | {metrics['precision_macro']*100:.2f}% |
| **Recall (Macro)** | {metrics['recall_macro']*100:.2f}% |
| **F1-Score (Macro)** | {metrics['f1_macro']*100:.2f}% |

---

##  Per-Class Performance

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
"""
    
    for cls, data in metrics['per_class'].items():
        md_report += f"| {cls} | {data['precision']*100:.2f}% | {data['recall']*100:.2f}% | {data['f1']*100:.2f}% | {data['support']} |\n"
    
    md_report += f"""
---

##  Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

---

##  Misclassification Analysis

- **Total Misclassified:** {misclass_count} samples
- **Error Rate:** {misclass_count/np.sum(cm)*100:.2f}%

![Misclassified Samples](misclassified_samples.png)

---

##  Threshold Experiments

| Threshold | Accuracy | Coverage | Rejected |
|-----------|----------|----------|----------|
"""
    
    for r in threshold_results:
        md_report += f"| {r['threshold']:.0%} | {r['accuracy']*100:.2f}% | {r['coverage']*100:.2f}% | {r['rejected']*100:.2f}% |\n"
    
    md_report += """
![Threshold Analysis](threshold_analysis.png)

---

##  Insights & Recommendations

1. **Model Performance:** The model achieves good overall accuracy, suitable for waste classification.

2. **Class Balance:** All classes have similar support in the test set, ensuring fair evaluation.

3. **Confidence Threshold:** Consider using a threshold of 0.7-0.8 for production to reject uncertain predictions.

4. **Improvement Areas:**
   - Review misclassified samples for patterns
   - Consider data augmentation for confused class pairs
   - Add more training data for underperforming classes

---

*Report generated by Session 6 Evaluation Script*
"""
    
    with open(os.path.join(OUTPUT_DIR, 'evaluation_report.md'), 'w') as f:
        f.write(md_report)
    
    print(f" JSON report saved to '{OUTPUT_DIR}/evaluation_report.json'")
    print(f" Markdown report saved to '{OUTPUT_DIR}/evaluation_report.md'")

# ============================================
# MAIN EXECUTION
# ============================================

def main():
    print("\n" + "="*60)
    print(" SESSION 6: MODEL TESTING & EVALUATION")
    print("="*60)
    print("Comprehensive evaluation of the waste classification model")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Check dependencies
    if not os.path.exists(TEST_DATASET_PATH):
        print(f" ERROR: Test dataset not found at '{TEST_DATASET_PATH}'")
        return
    
    if not os.path.exists(MODEL_PATH):
        print(f" ERROR: Model not found at '{MODEL_PATH}'")
        return
    
    # 1. Load test data
    test_generator, class_names = load_test_data()
    
    # 2. Load model and run predictions
    model, predictions, predicted_classes, true_classes, confidence_scores = \
        load_model_and_predict(test_generator)
    
    # 3. Compute performance metrics
    metrics = compute_metrics(true_classes, predicted_classes, class_names)
    
    # 4. Generate confusion matrix
    cm, cm_normalized = generate_confusion_matrix(true_classes, predicted_classes, class_names)
    
    # 5. Analyze misclassifications
    misclass_patterns, misclass_count = analyze_misclassifications(
        test_generator, true_classes, predicted_classes, 
        confidence_scores, class_names
    )
    
    # 6. Experiment with thresholds
    threshold_results = experiment_with_thresholds(
        predictions, true_classes, confidence_scores, class_names
    )
    
    # 7. Generate evaluation report
    generate_report(metrics, cm, misclass_count, threshold_results, class_names)
    
    # Final summary
    print("\n" + "="*60)
    print(" SESSION 6 EVALUATION COMPLETE!")
    print("="*60)
    print(f"""
 Summary:
   - Test Accuracy: {metrics['accuracy']*100:.2f}%
   - F1-Score (Macro): {metrics['f1_macro']*100:.2f}%
   - Misclassifications: {misclass_count}

 Output files in '{OUTPUT_DIR}/':
   - evaluation_report.md   (Markdown report)
   - evaluation_report.json (JSON data)
   - confusion_matrix.png   (Confusion matrix visualization)
   - misclassified_samples.png (Sample errors)
   - threshold_analysis.png (Threshold experiments)

 Session 6 complete! Review the evaluation report for insights.
""")

if __name__ == "__main__":
    np.random.seed(42)
    main()

