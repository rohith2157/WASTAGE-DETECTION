# Session 7: GUI Development & System Integration
## Experience / Experiment Phase

**Date:** February 2026  
**Framework:** Tkinter (Python built-in GUI toolkit)  
**Model Used:** MobileNetV2 TFLite (`waste_classifier.tflite` — 10MB)  
**Script:** `07_gui_application.py`

---

## Objective

Develop a functional graphical user interface (GUI) that allows users to interact with the trained waste classification AI model. The GUI supports **image upload** and **live camera feed** with real-time classification results, confidence scores, and a feedback mechanism.

---

## Why a GUI?

| Without GUI (Session 5) | With GUI (Session 7) |
|--------------------------|----------------------|
| Command-line only | Visual, clickable interface |
| OpenCV window (no buttons) | Buttons, sliders, panels |
| Keyboard shortcuts only | Mouse-driven interaction |
| Hard to demonstrate | Presentation-ready |
| No feedback mechanism | Users can flag errors |
| Technical users only | Anyone can use it |

The GUI transforms our model from a **developer tool** into a **user-facing application** that can be demonstrated to non-technical audiences.

---

## Technology Choice: Why Tkinter?

| Framework | Pros | Cons | Our Choice |
|-----------|------|------|------------|
| **Tkinter** | Built into Python, no install needed, lightweight, simple | Less modern-looking by default | ✅ **Selected** |
| PyQt5 | Professional look, powerful widgets | Heavy (50MB+), GPL license, complex | ❌ |
| Kivy | Mobile support, modern | Steep learning curve, heavy | ❌ |

**Decision Rationale:**
- Tkinter requires **zero additional installation** — it comes with Python
- Lightweight and fast startup
- Sufficient for our requirements (buttons, canvas, sliders, labels)
- Easy to learn and document for reproducibility
- Works on Windows, macOS, and Linux

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────┐
│                     TKINTER GUI WINDOW                       │
├──────────────┬───────────────────────────┬───────────────────┤
│              │                           │                   │
│  CONTROL     │    IMAGE / VIDEO          │   RESULTS         │
│  PANEL       │    DISPLAY AREA           │   PANEL           │
│              │                           │                   │
│ ┌──────────┐ │  ┌─────────────────────┐  │ ┌───────────────┐ │
│ │ Upload   │ │  │                     │  │ │ Predicted:    │ │
│ │ Image    │ │  │                     │  │ │ PLASTIC 🥤    │ │
│ ├──────────┤ │  │   Camera Feed /     │  │ │               │ │
│ │ Start    │ │  │   Uploaded Image    │  │ │ Confidence:   │ │
│ │ Camera   │ │  │   (640 x 480)       │  │ │ ████████ 92%  │ │
│ ├──────────┤ │  │                     │  │ │               │ │
│ │ Stop     │ │  │                     │  │ │ All Classes:  │ │
│ │ Camera   │ │  └─────────────────────┘  │ │ battery  5%   │ │
│ ├──────────┤ │                           │ │ biological 2% │ │
│ │Screenshot│ │                           │ │ clothes  1%   │ │
│ ├──────────┤ │                           │ │ metal    0%   │ │
│ │ Flag     │ │                           │ │ paper    0%   │ │
│ │ Error    │ │                           │ │ plastic 92%   │ │
│ ├──────────┤ │                           │ │ glass    0%   │ │
│ │Threshold │ │                           │ ├───────────────┤ │
│ │ ═══●═══  │ │                           │ │ History Log   │ │
│ │   60%    │ │                           │ │ > plastic 92% │ │
│ └──────────┘ │                           │ │ > paper  87%  │ │
│              │                           │ │ > metal  73%  │ │
└──────────────┴───────────────────────────┴───────────────────┘
                        STATUS BAR: Ready | FPS: 30
```

---

## Task-by-Task Breakdown

---

### Task 1: Design GUI Layout

#### What?
Create the visual structure of the application window using Tkinter widgets organized in a 3-column layout:
- **Left Panel** — Control buttons and settings
- **Center Panel** — Image/video display canvas
- **Right Panel** — Classification results and history

#### Why?
A well-designed layout ensures:
- Users can find controls intuitively
- Results are visible alongside the image being classified
- The interface doesn't feel cluttered or confusing

#### How?

**Widgets Used:**

| Widget | Purpose | Why This Widget? |
|--------|---------|-----------------|
| `tk.Tk()` | Main application window | Root container for everything |
| `tk.Frame()` | Layout containers | Groups related widgets together |
| `tk.Label()` | Display text and images | Shows predictions, status, headings |
| `tk.Button()` | Clickable actions | Upload, Start/Stop camera, Screenshot |
| `tk.Scale()` | Threshold slider | Allows smooth threshold adjustment |
| `tk.Canvas()` | Image display area | Renders camera frames and uploaded images |
| `tk.Text()` | History log | Scrollable text area for classification history |

**Layout Strategy:**
```python
# Root window
root = tk.Tk()
root.title("Waste Classification System")
root.geometry("1100x700")

# 3-column grid layout
left_panel = tk.Frame(root)      # Controls
center_panel = tk.Frame(root)    # Image display
right_panel = tk.Frame(root)     # Results

left_panel.grid(row=0, column=0, sticky="ns")
center_panel.grid(row=0, column=1, sticky="nsew")
right_panel.grid(row=0, column=2, sticky="ns")
```

**Color Scheme:**
- Background: Dark gray (`#1a1a2e`) — modern, reduces eye strain
- Accent: Teal/cyan (`#00d4ff`) — draws attention to key elements
- Text: White/Light gray — high contrast on dark background
- Class colors: Same as our existing palette from `webcam.py`

#### Uses:
- `tkinter` — Python's built-in GUI framework
- `tkinter.filedialog` — For the image upload file browser
- `tkinter.messagebox` — For confirmation dialogs
- `PIL.ImageTk` — Converts OpenCV images to Tkinter-compatible format

---

### Task 2: Integrate Trained AI Model

#### What?
Embed the trained MobileNetV2 TFLite model into the GUI so that:
1. When a user uploads an image → it gets classified instantly
2. When the camera is running → each frame gets classified in real-time

#### Why?
The model is the core intelligence of the system. Without model integration, the GUI is just an empty shell. We use TFLite specifically because:
- **10MB** model vs 25MB Keras model (60% smaller)
- **Faster inference** — optimized for real-time
- **Lower memory usage** — efficient for continuous webcam processing

#### How?

**Model Loading:**
```python
import tensorflow as tf

class WasteClassifier:
    def __init__(self, model_path):
        # Load TFLite model
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        
        # Get input/output tensor details
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
    
    def predict(self, image):
        # 1. Resize to 224x224 (model's expected input)
        img = cv2.resize(image, (224, 224))
        # 2. Convert BGR to RGB (OpenCV uses BGR, model expects RGB)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # 3. Normalize pixels to [0, 1]
        img = img.astype(np.float32) / 255.0
        # 4. Add batch dimension [1, 224, 224, 3]
        img = np.expand_dims(img, axis=0)
        
        # 5. Run inference
        self.interpreter.set_tensor(self.input_details[0]['index'], img)
        self.interpreter.invoke()
        
        # 6. Get output probabilities
        output = self.interpreter.get_tensor(self.output_details[0]['index'])[0]
        return output  # Array of 7 probabilities
```

**Prediction Flow:**
```
User Action (Upload/Camera)
    ↓
Raw Image (BGR, any size)
    ↓
Resize to 224 × 224
    ↓
Convert BGR → RGB
    ↓
Normalize [0, 1]
    ↓
Add batch dimension
    ↓
TFLite Interpreter
    ↓
7 Probabilities [0.02, 0.01, 0.05, 0.01, 0.03, 0.87, 0.01]
    ↓
argmax → "plastic" (87%)
    ↓
Display in GUI
```

**Prediction Smoothing (for camera mode):**

To avoid flickering predictions in video mode, we average the last 3 frames:
```python
class PredictionSmoother:
    def __init__(self, window_size=3):
        self.history = deque(maxlen=window_size)
    
    def smooth(self, prediction):
        self.history.append(prediction)
        return np.mean(self.history, axis=0)
```

This is **not** used for single image uploads — only for live camera.

#### Uses:
- `tensorflow.lite` — Lightweight inference engine
- `numpy` — Array operations for preprocessing
- `opencv (cv2)` — Image resizing and color conversion

---

### Task 3: Display Predictions and Confidence Scores

#### What?
Show the classification results visually:
1. **Predicted class name** — Large, color-coded label
2. **Confidence percentage** — How sure the model is
3. **Probability bars** — All 7 classes with their probabilities
4. **Status indicator** — "Detected" (green) vs "Scanning" (orange)

#### Why?
Raw numbers (e.g., `[0.02, 0.01, 0.05, ...]`) are meaningless to users. Visual indicators:
- Make results **instantly understandable**
- Show model **uncertainty** (if no class is dominant, the model is unsure)
- Help identify **confusion patterns** (e.g., plastic vs glass both scoring high)
- Build **trust** — users see the model's reasoning, not just answers

#### How?

**Color-Coded Class Labels:**
```python
CLASS_COLORS = {
    'battery':     '#FF8C00',   # Orange
    'biological':  '#32CD32',   # Lime Green
    'clothes':     '#FF69B4',   # Pink
    'metal':       '#A9A9A9',   # Gray
    'paper':       '#00D7FF',   # Cyan
    'plastic':     '#FF6432',   # Red-Orange
    'white-glass': '#FFFFF0',   # Ivory
}
```

**Confidence Bar Rendering:**
```python
def draw_confidence_bar(canvas, label, probability, y_position):
    bar_width = int(probability * 200)  # Max 200px
    
    # Background bar (gray)
    canvas.create_rectangle(100, y, 300, y+20, fill='#333')
    
    # Filled bar (colored by probability)
    color = '#00ff64' if probability > 0.6 else '#ffa500'
    canvas.create_rectangle(100, y, 100+bar_width, y+20, fill=color)
    
    # Label and percentage
    canvas.create_text(10, y+10, text=label, fill='white')
    canvas.create_text(310, y+10, text=f'{probability*100:.1f}%', fill='white')
```

**Status Logic:**
```python
if confidence >= threshold:
    status = "✅ DETECTED"
    status_color = "green"
else:
    status = "🔍 SCANNING..."
    status_color = "orange"
```

#### Uses:
- `tkinter.Canvas` — For custom drawing of bars and shapes
- `PIL.Image` / `PIL.ImageTk` — Image display in Tkinter widgets
- Color psychology — Green = confident, Orange = uncertain, Red = low confidence

---

### Task 4: Test GUI Functionality

#### What?
Run systematic tests to verify every feature works correctly:

| Test # | Test Case | Input | Expected Output | Status |
|--------|-----------|-------|-----------------|--------|
| 1 | App Launch | Run script | Window opens, no errors | ☐ |
| 2 | Upload Image | Select battery.jpg | "Battery" predicted with high confidence | ☐ |
| 3 | Upload Non-Image | Select .txt file | Error message shown | ☐ |
| 4 | Start Camera | Click button | Live feed appears | ☐ |
| 5 | Camera Classification | Show plastic bottle | "Plastic" detected in real-time | ☐ |
| 6 | Stop Camera | Click button | Feed stops, camera released | ☐ |
| 7 | Threshold Slider | Move to 80% | Only high-confidence results shown | ☐ |
| 8 | Screenshot | Click during live | Image saved to detection/ folder | ☐ |
| 9 | Flag Error | Click "Flag" button | Feedback logged to JSON file | ☐ |
| 10 | Performance | Run 60 seconds | Stable FPS, no memory leak | ☐ |

#### Why?
- Ensures the app **doesn't crash** under normal use
- Verifies **predictions are accurate** and match model evaluation results
- Confirms **camera release** works (prevents camera lock)
- Validates **responsive UI** (no freezing during inference)

#### How?

**Test 1: Static Image Classification**
```bash
# 1. Launch the GUI
python 07_gui_application.py

# 2. Click "Upload Image"
# 3. Navigate to preprocessed_dataset/test/battery/ and select any image
# 4. Expected: "Battery" appears with ~95% confidence
```

**Test 2: Live Camera Test**
```bash
# 1. Click "Start Camera"
# 2. Hold a plastic bottle in front of webcam
# 3. Expected: "Plastic" with probability bars updating in real-time
# 4. Click "Stop Camera"
# 5. Try starting again — should work without errors
```

**Test 3: Edge Cases**
- Upload very large image (4000x3000) → should resize and classify
- Upload very small image (32x32) → should still classify
- Start camera without webcam → should show error message
- Click "Stop" when camera isn't running → should do nothing (no crash)

#### Uses:
- Manual testing with various waste images from the test dataset
- `preprocessed_dataset/test/` — 742 images for testing
- Physical waste items for live camera testing

---

### Task 5: Document GUI Design and Integration Process

#### What?
This document itself! Plus inline code comments throughout `07_gui_application.py`.

#### Why?
Documentation ensures:
- **Reproducibility** — Others can understand and recreate the GUI
- **Maintainability** — Future developers can modify the code
- **Academic requirements** — Session deliverable for assessment
- **Knowledge transfer** — Team members can learn from the implementation

#### What's Documented?

| Document | Content |
|----------|---------|
| `07_session_documentation.md` (this file) | Full session guide with how/why/what |
| `07_gui_application.py` (inline comments) | Code-level documentation |
| Architecture diagram above | Visual system overview |
| Test cases table | Testing procedures |

#### Code Documentation Style:
```python
def classify_image(self, image):
    """
    Classify a single image using the TFLite model.
    
    Args:
        image: OpenCV BGR image (any size)
    
    Returns:
        tuple: (class_name, confidence, all_probabilities)
    
    Process:
        1. Resize → 224x224
        2. BGR → RGB
        3. Normalize [0, 1]
        4. Run TFLite inference
        5. Return predictions
    """
```

---

### Task 6: User Feedback Mechanism

#### What?
A "Flag Misclassification" button that lets users report when the model makes a wrong prediction.

#### Why?
- **Model improvement** — Flagged images reveal patterns in errors
- **User engagement** — Users feel their input matters
- **Data collection** — Creates a dataset of hard cases for retraining
- **Active learning** — Future models can prioritize misclassified examples

#### How?

When the user clicks "Flag Error":
1. A dialog asks "What is the correct class?"
2. The feedback is saved to `feedback_log.json`:

```json
{
    "timestamp": "2026-02-19T10:30:00",
    "predicted_class": "plastic",
    "predicted_confidence": 0.72,
    "correct_class": "white-glass",
    "image_source": "camera",
    "all_probabilities": {
        "battery": 0.01,
        "biological": 0.02,
        "clothes": 0.00,
        "metal": 0.05,
        "paper": 0.03,
        "plastic": 0.72,
        "white-glass": 0.17
    }
}
```

**Future Use:**
- Analyze feedback to find systematic confusion patterns
- Add flagged images to training data with correct labels
- Retrain model → better accuracy on problem cases

#### Uses:
- `json` — Saving structured feedback data
- `tkinter.simpledialog` — Asking user for correct class
- `datetime` — Timestamping each feedback entry

---

## File Structure After Session 7

```
wastage-detection-project/
├── 07_gui_application.py          ← NEW: GUI application
├── 07_session_documentation.md    ← NEW: This document
├── feedback_log.json              ← NEW: Created when user flags errors
├── detection/                     ← Screenshots saved here
│   └── 20260219_103000_plastic_1.jpg
├── trained_model_local/
│   ├── waste_classifier.tflite   ← Used by GUI (fast)
│   ├── waste_classifier.keras    ← Fallback model
│   └── labels.txt                ← Class names
└── ... (previous session files)
```

---

## Key Concepts Explained

### Event-Driven Programming
Unlike scripts that run top-to-bottom, a GUI uses **event-driven** programming:
- The GUI **waits** for user actions (clicks, key presses)
- Each action **triggers** a function (event handler)
- The function **updates** the display

```
User clicks "Upload" → triggers open_file_dialog()
                     → user selects image
                     → triggers classify_image()
                     → updates result labels
```

### Threading for Camera
The camera runs in a **separate thread** so the GUI doesn't freeze:

```python
# WITHOUT threading: GUI freezes during camera capture
while True:
    frame = camera.read()  # GUI is stuck here!
    classify(frame)

# WITH threading: GUI stays responsive
def camera_thread():
    while running:
        frame = camera.read()   # Runs in background
        classify(frame)         # Updates GUI safely

threading.Thread(target=camera_thread).start()
```

We use `root.after(30, update_frame)` — Tkinter's built-in method to schedule repeated tasks without freezing.

### PIL ↔ OpenCV Conversion
OpenCV and Tkinter use different image formats:

```
OpenCV:  BGR numpy array (height, width, 3)
Tkinter: PIL.ImageTk.PhotoImage object

Conversion:
  cv2_image → cv2.cvtColor(BGR→RGB) → PIL.Image.fromarray() → ImageTk.PhotoImage()
```

---

## Dependencies

| Package | Purpose | Install Command |
|---------|---------|-----------------|
| `tkinter` | GUI framework | Built into Python ✅ |
| `tensorflow` | TFLite model inference | `pip install tensorflow` |
| `opencv-python` | Image processing, camera | `pip install opencv-python` |
| `numpy` | Array operations | `pip install numpy` |
| `Pillow` | Image format conversion | `pip install Pillow` |
| `pyttsx3` | Text-to-speech (optional) | `pip install pyttsx3` |

---

## How to Run

```bash
# Make sure you're in the project directory
cd wastage-dection-project

# Activate virtual environment (if using one)
.venv\Scripts\activate

# Run the GUI
python 07_gui_application.py
```

---

## Session Output Checklist

- [ ] Functional GUI for real-time waste classification
- [ ] Image upload with instant classification
- [ ] Live camera feed with real-time predictions
- [ ] Confidence scores and probability bars displayed
- [ ] Screenshot capability
- [ ] Feedback mechanism for misclassifications
- [ ] Demonstration-ready system
- [ ] Complete documentation (this file)
