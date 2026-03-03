"""
Waste Classification - FAST Webcam (30+ FPS)
=============================================
Uses TFLite for faster inference.

Controls:
    Q - Quit
    D - Screenshot
    A - Toggle auto-speak
    S - Manual speak
    1/0 - Threshold up/down
    P - Print probabilities
"""

import cv2
import numpy as np
import time
import os
from collections import deque
import pyttsx3
import threading
import argparse

# ============================================
# CONFIG
# ============================================

TFLITE_MODEL = "trained_model_local/waste_classifier.tflite"
LABELS_FILE = "trained_model_local/labels.txt"
DETECTION_FOLDER = "detection"
IMAGE_SIZE = 224
DEFAULT_THRESHOLD = 0.60  # Lowered for better detection

# Colors (BGR)
COLORS = {
    'battery': (0, 140, 255),
    'biological': (50, 205, 50),
    'clothes': (255, 105, 180),
    'metal': (169, 169, 169),
    'paper': (0, 215, 255),
    'plastic': (255, 100, 50),
    'white-glass': (255, 255, 240)
}

# ============================================
# TFLITE MODEL (FAST!)
# ============================================

class FastClassifier:
    def __init__(self, model_path):
        import tensorflow as tf
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        print(f"[INFO] TFLite model loaded: {model_path}")
        print(f"[INFO] Input shape: {self.input_details[0]['shape']}")
    
    def predict(self, image):
        # Preprocess
        img = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        
        # Run inference
        self.interpreter.set_tensor(self.input_details[0]['index'], img)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details[0]['index'])[0]
        
        return output

# ============================================
# PREDICTION SMOOTHER
# ============================================

class Smoother:
    def __init__(self, size=3):
        self.history = deque(maxlen=size)
    
    def add(self, pred):
        self.history.append(pred)
    
    def get(self):
        if not self.history:
            return None
        return np.mean(self.history, axis=0)

# ============================================
# TEXT TO SPEECH
# ============================================

tts_engine = None
tts_lock = threading.Lock()

def init_tts():
    global tts_engine
    try:
        tts_engine = pyttsx3.init()
        tts_engine.setProperty('rate', 150)
    except:
        tts_engine = None

def cleanup_tts():
    global tts_engine
    try:
        if tts_engine:
            tts_engine.stop()
            tts_engine = None
    except:
        pass

def speak(text):
    def _speak():
        with tts_lock:
            try:
                if tts_engine:
                    tts_engine.say(text)
                    tts_engine.runAndWait()
            except:
                pass
    threading.Thread(target=_speak, daemon=True).start()

# ============================================
# UI DRAWING
# ============================================

def draw_ui(frame, class_name, confidence, all_probs, labels, threshold, fps, show_legend):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    
    color = COLORS.get(class_name, (255,255,255))
    is_confident = confidence >= threshold
    
    # TOP BAR
    cv2.rectangle(overlay, (0, 0), (w, 50), (30, 30, 30), -1)
    cv2.putText(overlay, "WASTE CLASSIFIER", (15, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    
    # FPS
    cv2.putText(overlay, f"FPS:{fps:.0f}", (w-80, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Threshold
    cv2.putText(overlay, f"TH:{threshold:.0%}", (w-170, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
    
    # BOTTOM PANEL
    panel_h = 120
    cv2.rectangle(overlay, (0, h-panel_h), (w, h), (30, 30, 30), -1)
    cv2.line(overlay, (0, h-panel_h), (w, h-panel_h), (0, 200, 255), 2)
    
    # Detection result
    if is_confident:
        label_text = class_name.upper()
        status = "DETECTED"
        status_color = (0, 255, 100)
    else:
        label_text = "SCANNING..."
        status = f"Best: {class_name} ({confidence*100:.0f}%)"
        status_color = (0, 165, 255)
        color = (150, 150, 150)
    
    cv2.putText(overlay, label_text, (20, h-70), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)
    cv2.putText(overlay, status, (20, h-40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
    
    # Confidence bar
    bar_x, bar_y = 20, h-25
    bar_w = w - 40
    cv2.rectangle(overlay, (bar_x, bar_y), (bar_x+bar_w, bar_y+15), (60,60,60), -1)
    fill = int(bar_w * confidence)
    bar_color = (0, 255, 100) if is_confident else (0, 165, 255)
    cv2.rectangle(overlay, (bar_x, bar_y), (bar_x+fill, bar_y+15), bar_color, -1)
    
    # Threshold marker
    tx = bar_x + int(bar_w * threshold)
    cv2.line(overlay, (tx, bar_y-3), (tx, bar_y+18), (0, 0, 255), 2)
    
    # Percentage
    cv2.putText(overlay, f"{confidence*100:.0f}%", (bar_x+bar_w-50, bar_y+12), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    
    # SIDE PANEL - Show all class probabilities
    panel_x = w - 160
    cv2.rectangle(overlay, (panel_x-10, 55), (w-5, 55 + len(labels)*25 + 10), (40,40,40), -1)
    
    for i, lbl in enumerate(labels):
        y = 75 + i * 25
        prob = all_probs[i] * 100
        c = COLORS.get(lbl, (255,255,255))
        
        # Highlight top prediction
        if lbl == class_name:
            cv2.rectangle(overlay, (panel_x-8, y-15), (w-7, y+8), (60,60,60), -1)
        
        cv2.circle(overlay, (panel_x, y-3), 6, c, -1)
        cv2.putText(overlay, f"{lbl[:8]}", (panel_x+15, y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1)
        cv2.putText(overlay, f"{prob:.0f}%", (w-40, y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)
    
    # Blend
    result = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)
    
    # Controls hint
    cv2.putText(result, "Q:Quit D:Screenshot 1/0:Threshold A:AutoSpeak", 
                (10, h-panel_h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150,150,150), 1)
    
    return result

# ============================================
# MAIN
# ============================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', '-c', type=int, default=0)
    parser.add_argument('--threshold', '-t', type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()
    
    # Create folders
    os.makedirs(DETECTION_FOLDER, exist_ok=True)
    
    # Load model
    print("\n" + "="*50)
    print("   WASTE CLASSIFIER - FAST MODE (TFLite)")
    print("="*50)
    
    classifier = FastClassifier(TFLITE_MODEL)
    
    # Load labels
    if os.path.exists(LABELS_FILE):
        with open(LABELS_FILE) as f:
            labels = [l.strip() for l in f.readlines()]
    else:
        labels = ['battery', 'biological', 'clothes', 'metal', 'paper', 'plastic', 'white-glass']
    print(f"[INFO] Classes: {labels}")
    
    # Init
    smoother = Smoother(size=3)
    init_tts()
    
    # Camera
    print(f"[INFO] Opening camera {args.camera}...")
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    if not cap.isOpened():
        print("[ERROR] Cannot open camera!")
        return
    
    # State
    threshold = args.threshold
    show_legend = True
    auto_speak = True
    last_spoken = None
    last_speak_time = 0
    screenshot_count = 0
    
    # FPS tracking
    fps_times = deque(maxlen=30)
    
    print(f"\n[INFO] Threshold: {threshold:.0%}")
    print("[INFO] Controls:")
    print("   Q - Quit")
    print("   D - Screenshot")
    print("   A - Toggle auto-speak")
    print("   S - Manual speak")
    print("   1 - Increase threshold")
    print("   0 - Decrease threshold")
    print("   P - Print probabilities")
    print("="*50 + "\n")
    
    while True:
        start_time = time.time()
        
        ret, frame = cap.read()
        if not ret:
            break
        
        # Predict (FAST with TFLite!)
        probs = classifier.predict(frame)
        smoother.add(probs)
        smoothed = smoother.get()
        
        idx = np.argmax(smoothed)
        confidence = smoothed[idx]
        class_name = labels[idx]
        
        # Auto-speak
        if auto_speak and confidence >= threshold:
            now = time.time()
            if class_name != last_spoken or (now - last_speak_time) > 2.5:
                speak(class_name)
                print(f"[SPEAK] {class_name} ({confidence*100:.0f}%)")
                last_spoken = class_name
                last_speak_time = now
        
        # Calculate FPS
        fps_times.append(time.time() - start_time)
        fps = 1.0 / (sum(fps_times) / len(fps_times))
        
        # Draw UI
        display = draw_ui(frame, class_name, confidence, smoothed, labels, 
                          threshold, fps, show_legend)
        
        cv2.imshow('Waste Classifier', display)
        
        # Keys
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q') or key == 27:
            break
        elif key == ord('1'):
            threshold = min(0.95, threshold + 0.05)
            print(f"[INFO] Threshold: {threshold:.0%}")
            speak(f"Threshold {int(threshold*100)} percent")
        elif key == ord('0'):
            threshold = max(0.30, threshold - 0.05)
            print(f"[INFO] Threshold: {threshold:.0%}")
            speak(f"Threshold {int(threshold*100)} percent")
        elif key == ord('a'):
            auto_speak = not auto_speak
            print(f"[INFO] Auto-speak: {'ON' if auto_speak else 'OFF'}")
            speak(f"Auto speak {'on' if auto_speak else 'off'}")
        elif key == ord('s'):
            speak(f"This is {class_name}")
            print(f"[SPEAK] {class_name}")
        elif key == ord('p'):
            print("\n[DEBUG] Probabilities:")
            for i, lbl in enumerate(labels):
                m = " <--" if i == idx else ""
                print(f"   {lbl:15}: {smoothed[i]*100:5.1f}%{m}")
            print()
        elif key == ord('d'):
            screenshot_count += 1
            fn = f"{time.strftime('%Y%m%d_%H%M%S')}_{class_name}_{screenshot_count}.jpg"
            path = os.path.join(DETECTION_FOLDER, fn)
            cv2.imwrite(path, display)
            print(f"[INFO] Screenshot: {fn}")
            speak("Screenshot saved")
    
    # Cleanup
    print("\n" + "="*50)
    print("   Thank you for using Waste Classifier!")
    print("="*50)
    cap.release()
    cleanup_tts()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n" + "="*50)
        print("   Thank you!")
        print("="*50)
        cleanup_tts()
        cv2.destroyAllWindows()
