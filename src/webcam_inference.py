"""
Waste Classification - Real-time Webcam Inference (TFLite)
============================================================
Real-time waste detection using lightweight TensorFlow Lite model

Press:
  'q' - Quit
  's' - Save screenshot
  'c' - Toggle confidence display
"""

import cv2
import numpy as np
import json
import os
import sys

# Suppress TF warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

try:
    import tensorflow as tf
    print("✅ TensorFlow imported successfully")
except Exception as e:
    print(f"⚠️  TensorFlow import warning (using lighter model): {str(e)[:50]}")

# ============================================
# CONFIGURATION
# ============================================

TFLITE_MODEL_PATH = "trained_model_local/waste_classifier.tflite"
KERAS_MODEL_PATH = "trained_model_local/waste_classifier.keras"
METADATA_PATH = "trained_model_local/model_metadata.json"
IMAGE_SIZE = (224, 224)

# ============================================
# LOAD MODEL & METADATA
# ============================================

def load_model_and_metadata():
    """Load trained model and metadata."""
    print("\n" + "="*60)
    print("🗑️  WASTE CLASSIFICATION - WEBCAM INFERENCE")
    print("="*60)
    
    class_names = None
    model = None
    use_tflite = False
    
    # Try TFLite first (lighter, faster)
    if os.path.exists(TFLITE_MODEL_PATH):
        try:
            print(f"\n📦 Loading TFLite model: {TFLITE_MODEL_PATH}")
            interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
            interpreter.allocate_tensors()
            print(f"✅ TFLite model loaded! (Lightweight & Fast)")
            use_tflite = True
            model = interpreter
        except Exception as e:
            print(f"⚠️  TFLite error: {e}")
            print(f"   Falling back to Keras model...")
    
    # Fallback to Keras model
    if model is None and os.path.exists(KERAS_MODEL_PATH):
        try:
            print(f"\n📦 Loading Keras model: {KERAS_MODEL_PATH}")
            model = tf.keras.models.load_model(KERAS_MODEL_PATH)
            print(f"✅ Keras model loaded!")
            use_tflite = False
        except Exception as e:
            print(f"❌ Error: Could not load model: {e}")
            return None, None, False
    
    if model is None:
        print(f"❌ Error: Model not found!")
        print(f"   Please train the model first using 03_train_local.py")
        return None, None, False
    
    # Load metadata
    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, 'r') as f:
                metadata = json.load(f)
            class_names = metadata['class_names']
            test_accuracy = metadata.get('test_accuracy', 0)
            print(f"✅ Metadata loaded!")
            print(f"   Classes: {class_names}")
            print(f"   Test Accuracy: {test_accuracy*100:.2f}%")
        except Exception as e:
            print(f"⚠️  Metadata error: {e}")
            class_names = ['battery', 'biological', 'clothes', 'metal', 'paper', 'plastic', 'white-glass']
    else:
        print(f"⚠️  Metadata not found. Using default class names.")
        class_names = ['battery', 'biological', 'clothes', 'metal', 'paper', 'plastic', 'white-glass']
    
    return model, class_names, use_tflite

# ============================================
# PREPROCESSING
# ============================================

def preprocess_frame(frame):
    """Prepare frame for model prediction."""
    # Resize to model input size
    resized = cv2.resize(frame, IMAGE_SIZE)
    
    # Normalize to 0-1
    normalized = resized.astype('float32') / 255.0
    
    # Add batch dimension
    batched = np.expand_dims(normalized, axis=0)
    
    return batched, resized

# ============================================
# PREDICTION (TFLITE)
# ============================================

def predict_tflite(interpreter, input_data):
    """Run inference using TFLite interpreter."""
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Set input
    interpreter.set_tensor(input_details[0]['index'], input_data)
    
    # Run inference
    interpreter.invoke()
    
    # Get output
    output = interpreter.get_tensor(output_details[0]['index'])
    return output[0]

# ============================================
# PREDICTION & VISUALIZATION
# ============================================

def predict_and_visualize(frame, model, class_names, use_tflite, show_confidence=True):
    """
    Predict waste class and visualize on frame.
    """
    # Preprocess
    input_data, resized = preprocess_frame(frame)
    
    # Predict
    try:
        if use_tflite:
            predictions = predict_tflite(model, input_data)
        else:
            predictions = model.predict(input_data, verbose=0)[0]
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return frame, "Error", 0.0
    
    top_idx = np.argmax(predictions)
    top_class = class_names[top_idx]
    top_confidence = predictions[top_idx]
    
    # Create output frame
    h, w = frame.shape[:2]
    output_frame = frame.copy()
    
    # Define colors
    color_bg = (20, 20, 20)  # Dark background
    color_text = (0, 255, 0)  # Green
    color_confidence = (0, 165, 255)  # Orange
    
    # Draw background box
    cv2.rectangle(output_frame, (10, 10), (w-10, 150), color_bg, -1)
    cv2.rectangle(output_frame, (10, 10), (w-10, 150), (0, 255, 0), 2)
    
    # Top prediction
    text_1 = f"Detected: {top_class.upper()}"
    text_2 = f"Confidence: {top_confidence*100:.1f}%"
    
    cv2.putText(
        output_frame,
        text_1,
        (30, 50),
        cv2.FONT_HERSHEY_DUPLEX,
        1.5,
        color_text,
        2
    )
    
    cv2.putText(
        output_frame,
        text_2,
        (30, 90),
        cv2.FONT_HERSHEY_DUPLEX,
        1.2,
        color_confidence,
        2
    )
    
    # Show all class confidences
    if show_confidence:
        y_offset = 160
        cv2.putText(
            output_frame,
            "All Classes:",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            1
        )
        
        # Sort by confidence
        sorted_idx = np.argsort(predictions)[::-1]
        for i, idx in enumerate(sorted_idx[:5]):
            cls = class_names[idx]
            conf = predictions[idx]
            text = f"{i+1}. {cls}: {conf*100:.1f}%"
            
            color = (0, int(255 * conf), int(255 * (1-conf)))
            
            cv2.putText(
                output_frame,
                text,
                (30, y_offset + 30 + i*28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                1
            )
    
    return output_frame, top_class, top_confidence

# ============================================
# MAIN WEBCAM LOOP
# ============================================

def run_webcam_inference(model, class_names, use_tflite):
    """Run real-time inference on webcam."""
    
    # Open webcam
    print("\n📷 Opening webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Error: Could not open webcam!")
        print("   Make sure your webcam is connected and not in use.")
        return
    
    # Get webcam properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"✅ Webcam opened!")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps}")
    
    # Variables
    show_confidence = True
    frame_count = 0
    fps_counter = 0
    
    print("\n" + "="*60)
    print("🎬 LIVE INFERENCE STARTED")
    print("="*60)
    print(f"""
Model: {'TFLite (Fast)' if use_tflite else 'Keras (Full)'}
Controls:
  'q' - Quit
  's' - Save screenshot
  'c' - Toggle all confidences
  
Close window to exit
""")
    
    # FPS tracking
    import time
    prev_time = time.time()
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("❌ Error reading frame!")
            break
        
        # Mirror frame (optional)
        frame = cv2.flip(frame, 1)
        
        # Make prediction
        try:
            frame_with_pred, detected_class, confidence = predict_and_visualize(
                frame, model, class_names, use_tflite, show_confidence
            )
        except Exception as e:
            print(f"⚠️  Prediction error: {e}")
            frame_with_pred = frame
            detected_class = "Error"
            confidence = 0.0
        
        # Calculate FPS
        curr_time = time.time()
        fps_live = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time
        
        # Draw FPS
        cv2.putText(
            frame_with_pred,
            f"FPS: {fps_live:.1f}",
            (frame_with_pred.shape[1] - 150, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )
        
        # Display
        cv2.imshow('🗑️  Waste Classifier - Webcam Inference', frame_with_pred)
        
        # Keyboard controls
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\n👋 Quitting...")
            break
        
        elif key == ord('s'):
            # Save screenshot
            screenshot_path = f"screenshot_{frame_count}.jpg"
            cv2.imwrite(screenshot_path, frame_with_pred)
            print(f"📸 Screenshot saved: {screenshot_path} ({detected_class}: {confidence*100:.1f}%)")
            frame_count += 1
        
        elif key == ord('c'):
            # Toggle confidence display
            show_confidence = not show_confidence
            status = "ON" if show_confidence else "OFF"
            print(f"🔄 All confidences: {status}")
        
        fps_counter += 1
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n" + "="*60)
    print("✅ INFERENCE SESSION ENDED")
    print("="*60)

# ============================================
# MAIN
# ============================================

def main():
    try:
        # Load model
        model, class_names, use_tflite = load_model_and_metadata()
        
        if model is None or class_names is None:
            return
        
        # Run inference
        run_webcam_inference(model, class_names, use_tflite)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user!")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
