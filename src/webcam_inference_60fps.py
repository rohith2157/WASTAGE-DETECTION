"""
🗑️  Real-time Waste Classification - 60 FPS Webcam Inference
Optimized for speed using TFLite + Threading
"""

import cv2
import numpy as np
import json
import os
from pathlib import Path
import threading
import time
from collections import deque

# ============================================
# CONFIGURATION
# ============================================
MODEL_DIR = "trained_model_local"
MODEL_PATH = os.path.join(MODEL_DIR, "waste_classifier.tflite")
METADATA_PATH = os.path.join(MODEL_DIR, "model_metadata.json")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.txt")

IMAGE_SIZE = 224
INFERENCE_SKIP = 1  # Process every N frames (1 = all frames)

# ============================================
# LOAD MODEL
# ============================================
def load_tflite_model():
    """Load TFLite model and metadata."""
    
    print("\n" + "="*60)
    print("🚀 LOADING MODEL")
    print("="*60)
    
    # Check files
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found: {MODEL_PATH}")
        return None, None
    
    if not os.path.exists(LABELS_PATH):
        print(f"❌ Labels not found: {LABELS_PATH}")
        return None, None
    
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow loaded")
    except ImportError:
        print("❌ TensorFlow not installed!")
        return None, None
    
    # Load TFLite interpreter
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    print(f"✅ TFLite model loaded!")
    
    # Load labels
    with open(LABELS_PATH, 'r') as f:
        class_names = [line.strip() for line in f.readlines()]
    
    print(f"✅ Labels loaded! Classes: {len(class_names)}")
    print(f"   {', '.join(class_names)}")
    
    return interpreter, class_names


# ============================================
# INFERENCE (OPTIMIZED)
# ============================================
def predict_fast(interpreter, frame):
    """Fast inference on frame."""
    
    import tensorflow as tf
    
    # Get input/output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Resize and normalize
    img = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, 0)
    
    # Predict
    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()
    
    # Get output
    predictions = interpreter.get_tensor(output_details[0]['index'])[0]
    
    return predictions


def visualize_prediction(frame, predictions, class_names, show_all=True):
    """Draw predictions on frame."""
    
    h, w = frame.shape[:2]
    
    # Top prediction
    pred_idx = np.argmax(predictions)
    confidence = predictions[pred_idx]
    pred_class = class_names[pred_idx]
    
    # Background for text
    cv2.rectangle(frame, (0, 0), (w, 100), (0, 0, 0), -1)
    cv2.rectangle(frame, (0, 0), (w, 100), (0, 255, 0), 3)
    
    # Main prediction
    text_main = f"{pred_class.upper()} - {confidence*100:.1f}%"
    cv2.putText(
        frame,
        text_main,
        (15, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),
        2
    )
    
    # All confidences (optional)
    if show_all:
        sorted_idx = np.argsort(predictions)[::-1]
        y_offset = 110
        
        cv2.rectangle(frame, (0, y_offset-5), (300, y_offset + len(sorted_idx)*25), (20, 20, 20), -1)
        cv2.rectangle(frame, (0, y_offset-5), (300, y_offset + len(sorted_idx)*25), (100, 100, 100), 1)
        
        for rank, idx in enumerate(sorted_idx[:5], 1):
            text = f"{rank}. {class_names[idx]}: {predictions[idx]*100:.1f}%"
            cv2.putText(
                frame,
                text,
                (10, y_offset + rank*25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                1
            )
    
    return frame, pred_class, confidence


# ============================================
# WEBCAM THREAD (FOR 60 FPS)
# ============================================
class WebcamThread(threading.Thread):
    """Capture frames in separate thread for smooth FPS."""
    
    def __init__(self, camera_id=0):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(camera_id)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffer
        self.frame = None
        self.running = True
        self.fps = deque(maxlen=30)
        self.last_time = time.time()
    
    def run(self):
        """Continuously capture frames."""
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                self.frame = frame
                # Calculate FPS
                curr_time = time.time()
                elapsed = curr_time - self.last_time
                if elapsed > 0:
                    self.fps.append(1.0 / elapsed)
                self.last_time = curr_time
    
    def get_frame(self):
        """Get latest frame."""
        return self.frame
    
    def get_fps(self):
        """Get average FPS."""
        return np.mean(self.fps) if self.fps else 0
    
    def stop(self):
        """Stop thread."""
        self.running = False
        self.cap.release()


# ============================================
# MAIN INFERENCE LOOP
# ============================================
def run_60fps_inference(interpreter, class_names):
    """Run 60 FPS webcam inference."""
    
    print("\n" + "="*60)
    print("🎬 STARTING 60 FPS WEBCAM INFERENCE")
    print("="*60)
    
    # Start webcam thread
    webcam = WebcamThread()
    webcam.start()
    
    # Wait for first frame
    print("📷 Initializing webcam...")
    time.sleep(1)
    
    if webcam.get_frame() is None:
        print("❌ Could not access webcam!")
        webcam.stop()
        return
    
    print("✅ Webcam ready!")
    print(f"""
Controls:
  'q' - Quit
  's' - Save screenshot
  'c' - Toggle all confidences
  'f' - Show FPS only
  Space - Pause
""")
    
    # Variables
    show_all = True
    frame_count = 0
    inference_count = 0
    show_fps_only = False
    paused = False
    
    # FPS tracking
    fps_display = deque(maxlen=60)
    last_inference_time = time.time()
    
    print("\n" + "="*60)
    
    while True:
        start_time = time.time()
        
        # Get frame from thread
        frame = webcam.get_frame()
        if frame is None:
            continue
        
        # Copy for display
        display_frame = frame.copy()
        
        # Inference (every N frames)
        if frame_count % INFERENCE_SKIP == 0 and not paused:
            try:
                predictions = predict_fast(interpreter, frame)
                inference_count += 1
                last_inference_time = time.time()
            except Exception as e:
                print(f"⚠️  Inference error: {e}")
                predictions = np.zeros(len(class_names))
        
        # Visualize
        if not show_fps_only:
            display_frame, pred_class, confidence = visualize_prediction(
                display_frame, predictions, class_names, show_all
            )
        
        # Display FPS (capture FPS)
        capture_fps = webcam.get_fps()
        
        # Calculate inference FPS
        elapsed = time.time() - last_inference_time
        if inference_count > 0:
            inf_fps = inference_count / (elapsed if elapsed > 0 else 1)
        else:
            inf_fps = 0
        
        fps_display.append(capture_fps)
        avg_fps = np.mean(fps_display) if fps_display else 0
        
        # Draw FPS
        fps_text = f"Capture: {capture_fps:.1f} FPS | Inference: {inf_fps:.1f} FPS"
        cv2.putText(
            display_frame,
            fps_text,
            (10, display_frame.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        
        # Status bar
        status = "PAUSED" if paused else "LIVE"
        cv2.putText(
            display_frame,
            status,
            (display_frame.shape[1] - 150, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0) if not paused else (0, 165, 255),
            2
        )
        
        # Show frame
        cv2.imshow('🗑️  Waste Classifier - 60 FPS', display_frame)
        
        # Keyboard controls
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\n👋 Quitting...")
            break
        
        elif key == ord('s'):
            screenshot_path = f"screenshot_{frame_count}.jpg"
            try:
                pred_idx = np.argmax(predictions)
                cv2.imwrite(screenshot_path, display_frame)
                print(f"📸 Screenshot: {screenshot_path}")
            except:
                print(f"❌ Could not save screenshot")
        
        elif key == ord('c'):
            show_all = not show_all
            print(f"🔄 All confidences: {'ON' if show_all else 'OFF'}")
        
        elif key == ord('f'):
            show_fps_only = not show_fps_only
            print(f"📊 FPS only: {'ON' if show_fps_only else 'OFF'}")
        
        elif key == ord(' '):
            paused = not paused
            print(f"⏸️  Paused: {'YES' if paused else 'NO'}")
        
        frame_count += 1
        
        # Limit to 60 FPS
        frame_time = time.time() - start_time
        if frame_time < (1.0 / 60.0):
            time.sleep((1.0 / 60.0) - frame_time)
    
    # Cleanup
    webcam.stop()
    cv2.destroyAllWindows()
    
    print("\n" + "="*60)
    print("✅ INFERENCE SESSION ENDED")
    print(f"   Total frames: {frame_count}")
    print(f"   Total inferences: {inference_count}")
    print(f"   Avg FPS: {avg_fps:.1f}")
    print("="*60)


# ============================================
# MAIN
# ============================================
def main():
    try:
        # Load model
        interpreter, class_names = load_tflite_model()
        
        if interpreter is None or class_names is None:
            return
        
        # Run 60 FPS inference
        run_60fps_inference(interpreter, class_names)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user!")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
