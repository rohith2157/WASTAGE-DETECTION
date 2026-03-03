# 🗑️ Waste Classification Project - Complete Presentation Guide

> **AI-Powered Waste Detection & Classification System**

---

## 📋 Project Overview

This project is a **complete end-to-end deep learning pipeline** for automatic waste classification. It uses a camera feed to detect and classify waste items in **real-time** into 7 categories, helping with automated waste sorting and recycling.

### 🎯 Problem Statement
Manual waste sorting is time-consuming, error-prone, and often leads to recyclable materials ending up in landfills. This project automates waste classification using computer vision and deep learning.

### 💡 Solution
An AI-powered system that:
1. Captures images from a webcam
2. Classifies waste into 7 categories in real-time
3. Provides audio feedback for accessibility
4. Runs at **30+ FPS** for smooth operation

---

## 🏷️ Waste Categories (7 Classes)

| Category | Description | Example Items |
|----------|-------------|---------------|
| 🔋 **Battery** | Hazardous electronic waste | Phone batteries, AA batteries |
| 🍂 **Biological** | Organic/compostable waste | Food scraps, fruit peels, leaves |
| 👕 **Clothes** | Textile waste | T-shirts, pants, fabric |
| 🔩 **Metal** | Recyclable metals | Aluminum cans, foil, lids |
| 📄 **Paper** | Paper products | Newspapers, cardboard, magazines |
| 🥤 **Plastic** | Plastic waste | Bottles, containers, bags |
| 🍾 **White-Glass** | Glass items | Bottles, jars, containers |

---

## 🛠️ Technology Stack

### Core Technologies
| Technology | Purpose | Version |
|------------|---------|---------|
| **Python** | Programming Language | 3.x |
| **TensorFlow/Keras** | Deep Learning Framework | 2.x |
| **OpenCV** | Computer Vision & Camera | 4.x |
| **NumPy** | Numerical Computing | - |
| **Matplotlib** | Visualization | - |

### Key Libraries
- **TFLite** - Optimized model for fast inference
- **pyttsx3** - Text-to-speech for audio feedback
- **scikit-learn** - Metrics and evaluation

---

## 🧠 Model Architecture

### Base Model: **MobileNetV2**

MobileNetV2 is a lightweight CNN designed for mobile and edge devices:

```
┌─────────────────────────────────────────────┐
│           Pre-trained MobileNetV2           │
│         (ImageNet - 1.4M images)            │
│              ~3.4M parameters               │
└─────────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────┐
│         GlobalAveragePooling2D              │
└─────────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────┐
│              Dropout (0.3)                  │
└─────────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────┐
│         Dense Layer (256 units)             │
│              ReLU Activation                │
└─────────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────┐
│              Dropout (0.3)                  │
└─────────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────┐
│    Output Dense Layer (7 units - Softmax)   │
│                                             │
│   [Battery, Biological, Clothes, Metal,    │
│         Paper, Plastic, White-Glass]        │
└─────────────────────────────────────────────┘
```

### Why MobileNetV2?
- ✅ **Lightweight**: Only ~3.4M parameters (small model size)
- ✅ **Fast**: Designed for real-time mobile applications
- ✅ **Transfer Learning**: Pre-trained on 1.4 million images
- ✅ **Accurate**: Based on proven ImageNet performance
- ✅ **TFLite Support**: Easy conversion for edge deployment

---

## 📁 Project Pipeline

The project follows a systematic 6-session workflow:

```mermaid
flowchart LR
    A[📥 Raw Dataset] --> B[🔄 Preprocessing]
    B --> C[⚖️ Balancing]
    C --> D[✂️ Train/Val/Test Split]
    D --> E[🎯 Model Training]
    E --> F[📊 Evaluation]
    F --> G[📹 Real-time Inference]
```

### Session 1: Data Preprocessing
**Script:** [01_data_preprocessing.py](file:///c:/wastage-dection-project/01_data_preprocessing.py)

Tasks performed:
1. **Dataset Analysis** - Check distribution of images per class
2. **Image Preprocessing** - Resize all images to 224×224 pixels
3. **Normalization** - Scale pixel values to [0, 1] range
4. **Visualization** - Display sample images from each class

### Session 2: Dataset Balancing
**Script:** [01b_balance_dataset.py](file:///c:/wastage-dection-project/01b_balance_dataset.py)

Tasks performed:
1. **Class Weight Calculation** - Handle imbalanced data
2. **Oversampling** - Duplicate minority class images
3. **Balanced Distribution** - 700 images per class

### Session 3: Data Augmentation
**Script:** [01c_preprocess_images.py](file:///c:/wastage-dection-project/01c_preprocess_images.py)

Augmentation techniques applied:
- 🔄 Rotation (±15°)
- ↔️ Horizontal flip
- ↕️ Vertical flip
- 🔆 Brightness adjustment
- 🔍 Zoom in/out

### Session 4: Model Training
**Script:** [02_train_mobilenetv2.py](file:///c:/wastage-dection-project/02_train_mobilenetv2.py)

Training strategy:
1. **Phase 1: Transfer Learning** (10 epochs)
   - Freeze MobileNetV2 base layers
   - Train only custom classification head
   - Learning rate: 0.001

2. **Phase 2: Fine-Tuning** (15 epochs)
   - Unfreeze top 30 layers
   - Fine-tune with lower learning rate: 0.0001
   - Callbacks: EarlyStopping, ReduceLROnPlateau

### Session 5: Real-time Inference
**Script:** [webcam.py](file:///c:/wastage-dection-project/webcam.py)

Features:
- 📹 Live webcam capture at 30+ FPS
- 🎨 Premium UI with color-coded categories
- 🔊 Text-to-speech announcements
- 📸 Screenshot capability
- ⚙️ Adjustable confidence threshold

### Session 6: Model Evaluation
**Script:** [06_model_evaluation.py](file:///c:/wastage-dection-project/06_model_evaluation.py)

Comprehensive evaluation:
- Confusion matrix generation
- Per-class precision, recall, F1-score
- Misclassification analysis
- Threshold experimentation

---

## 📊 Dataset Details

### Original Dataset
The dataset was organized into 7 waste categories with varying numbers of images.

### Balanced Dataset
After preprocessing and balancing:

| Split | Images per Class | Total Images |
|-------|------------------|--------------|
| **Train** | 489 | 3,423 |
| **Validation** | 105 | 735 |
| **Test** | 106 | 742 |
| **Total** | **700** | **4,900** |

**Split Ratio:** 70% Train / 15% Validation / 15% Test

---

## 🏆 Model Performance Results

### Overall Metrics

| Metric | Score |
|--------|-------|
| **Overall Accuracy** | **93.40%** ✅ |
| **Macro Precision** | 93.57% |
| **Macro Recall** | 93.40% |
| **Macro F1-Score** | 93.39% |
| **Total Misclassifications** | 49 out of 742 |

### Per-Class Performance

| Class | Precision | Recall | F1-Score | Status |
|-------|-----------|--------|----------|--------|
| 👕 **Clothes** | 100.0% | 99.1% | 99.5% | 🟢 Excellent |
| 🍂 **Biological** | 98.1% | 99.1% | 98.6% | 🟢 Excellent |
| 🔋 **Battery** | 95.5% | 99.1% | 97.2% | 🟢 Excellent |
| 📄 **Paper** | 96.2% | 95.3% | 95.7% | 🟢 Very Good |
| 🔩 **Metal** | 95.7% | 83.0% | 88.9% | 🟡 Needs Improvement |
| 🍾 **White-Glass** | 84.3% | 91.5% | 87.8% | 🟡 Good |
| 🥤 **Plastic** | 85.2% | 86.8% | 86.0% | 🟡 Good |

### Key Findings
- **Best performers:** Clothes (99.5%), Biological (98.6%), Battery (97.2%)
- **Challenging classes:** Metal and Plastic due to visual similarity with glass

---

## 📈 Training History

The model was trained in two phases:

1. **Phase 1 (Epochs 1-10):** Transfer learning with frozen base
   - Accuracy quickly rose from ~78% to ~92%
   - Loss decreased steadily

2. **Phase 2 (Epochs 11-25):** Fine-tuning with unfrozen layers
   - Accuracy improved to ~94%
   - Validation accuracy stabilized

---

## 🎯 Model Deployment

### TFLite Conversion
The model was converted to TensorFlow Lite for faster inference:

| Model Format | Size | Use Case |
|--------------|------|----------|
| [.keras](file:///c:/wastage-dection-project/trained_model_local/waste_classifier.keras) | 25 MB | Training & evaluation |
| [.tflite](file:///c:/wastage-dection-project/trained_model_local/waste_classifier.tflite) | **10 MB** | Real-time inference |

### Performance on Webcam
- **Frame Rate:** 30+ FPS
- **Latency:** < 50ms per frame
- **Smoothing:** 3-frame averaging for stability

---

## 🖥️ Real-time Inference Features

The webcam inference system includes:

### Visual Features
- 🎨 Color-coded class labels
- 📊 Probability bars for all 7 classes
- ⚡ FPS counter
- 📉 Confidence threshold indicator

### Interactive Controls
| Key | Action |
|-----|--------|
| `Q` | Quit application |
| `D` | Take screenshot |
| `A` | Toggle auto-speak |
| `S` | Manual speak result |
| `1` | Increase threshold |
| `0` | Decrease threshold |

### Audio Feedback
- Automatic text-to-speech announcements
- Speaks the detected waste category
- Helpful for accessibility

---

## 📂 Project Structure

```
wastage-detection-project/
├── 📁 .venv/                      # Python virtual environment
├── 📁 balanced_dataset/           # Balanced images (700 per class)
├── 📁 preprocessed_dataset/       # Ready for training
│   ├── train/                     # 3,423 training images
│   ├── val/                       # 735 validation images
│   └── test/                      # 742 test images
├── 📁 trained_model_local/        # Saved models
│   ├── waste_classifier.keras    # Full Keras model (25 MB)
│   ├── waste_classifier.tflite   # Optimized TFLite (10 MB)
│   ├── model_metadata.json       # Model info
│   ├── labels.txt                # Class names
│   └── training_history.png      # Training curves
├── 📁 evaluation_report/          # Evaluation results
│   ├── confusion_matrix.png      # Confusion matrix visualization
│   ├── accuracy_report.md        # Detailed accuracy analysis
│   └── misclassified_samples.png # Error analysis
├── 📜 01_data_preprocessing.py    # Session 1: Data prep
├── 📜 01b_balance_dataset.py      # Session 2: Balancing
├── 📜 01c_preprocess_images.py    # Session 3: Augmentation
├── 📜 02_train_mobilenetv2.py     # Session 4: Training
├── 📜 06_model_evaluation.py      # Session 6: Evaluation
├── 📜 webcam.py                   # Session 5: Real-time inference
└── 📊 *.png                       # Visualization outputs
```

---

## 🚀 How to Run the Project

### Prerequisites
```bash
pip install tensorflow opencv-python numpy matplotlib pyttsx3 scikit-learn
```

### Step 1: Data Preprocessing
```bash
python 01_data_preprocessing.py
```

### Step 2: Balance Dataset
```bash
python 01b_balance_dataset.py
```

### Step 3: Train Model
```bash
python 02_train_mobilenetv2.py
```

### Step 4: Evaluate Model
```bash
python 06_model_evaluation.py
```

### Step 5: Run Real-time Detection
```bash
python webcam.py
```

---

## 💡 Key Concepts Explained

### Transfer Learning
Instead of training from scratch, we use a model (MobileNetV2) that was already trained on 1.4 million images. We then fine-tune it for our specific waste classification task.

**Benefits:**
- Requires less training data
- Faster training time
- Better generalization

### Data Augmentation
We artificially increase our dataset by creating modified versions of images:
- Rotated images teach the model to recognize objects at any angle
- Flipped images double the effective dataset size
- Brightness changes make the model robust to lighting conditions

### Confusion Matrix
A table showing what the model predicted vs. the actual class:
- Diagonal = correct predictions
- Off-diagonal = misclassifications

### F1-Score
A balanced metric combining precision and recall:
- Precision = How many predicted positives are correct?
- Recall = How many actual positives were found?
- F1 = Harmonic mean of both

---

## 🎓 What We Learned

1. **Deep Learning Pipeline:** End-to-end ML project from data to deployment
2. **Transfer Learning:** Leveraging pre-trained models for faster results
3. **Computer Vision:** Image preprocessing, augmentation, and classification
4. **Model Optimization:** Converting to TFLite for real-time performance
5. **Evaluation Metrics:** Understanding precision, recall, and F1-score

---

## 🔮 Future Improvements

1. **Better Metal Detection:** Add more diverse metal training images
2. **Object Detection:** Detect multiple waste items using YOLO
3. **Mobile App:** Deploy on Android/iOS for on-the-go classification
4. **Edge Deployment:** Run on Raspberry Pi for smart bins

---

## 📞 Demo Ready!

The project is fully functional and ready to demonstrate:

1. Launch [webcam.py](file:///c:/wastage-dection-project/webcam.py)
2. Show different waste items to the camera
3. Watch the AI classify in real-time!

**Test with:** Plastic bottles, paper, cardboard, batteries, clothes, food waste, glass bottles

---

*Project completed successfully with **93.40% accuracy** on 7 waste categories! 🎉*
