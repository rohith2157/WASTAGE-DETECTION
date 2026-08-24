"""
Session 7: Premium Waste Classification GUI
CustomTkinter + TFLite | 4 Dashboards | Rich Design
"""

import customtkinter as ctk
import cv2
import numpy as np
import os, json, time, threading
from datetime import datetime
from collections import deque
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog

# ── Config ──
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TFLITE_MODEL = os.path.join(PROJECT_ROOT, "trained_model_local", "waste_classifier.tflite")
LABELS_FILE = os.path.join(PROJECT_ROOT, "trained_model_local", "labels.txt")
DETECTION_FOLDER = os.path.join(PROJECT_ROOT, "detection")
FEEDBACK_FILE = os.path.join(PROJECT_ROOT, "feedback_log.json")
IMG_SIZE = 224

CLASSES_META = {
    'battery':     {'color': '#FF8C00', 'emoji': '🔋', 'tip': 'Recycle at e-waste center'},
    'biological':  {'color': '#32CD32', 'emoji': '🍂', 'tip': 'Compost or green bin'},
    'clothes':     {'color': '#FF69B4', 'emoji': '👕', 'tip': 'Donate or textile recycle'},
    'metal':       {'color': '#A0A0B0', 'emoji': '🔩', 'tip': 'Metal recycling bin'},
    'paper':       {'color': '#00D7FF', 'emoji': '📄', 'tip': 'Paper recycling bin'},
    'plastic':     {'color': '#FF6432', 'emoji': '🥤', 'tip': 'Plastic recycling bin'},
    'white-glass': {'color': '#E8E8D0', 'emoji': '🍾', 'tip': 'Glass recycling bin'},
}

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ── Classifier ──
class WasteClassifier:
    def __init__(self):
        self.model_loaded = False
        self.labels = []
        if os.path.exists(LABELS_FILE):
            with open(LABELS_FILE) as f:
                self.labels = [l.strip() for l in f if l.strip()]
        else:
            self.labels = list(CLASSES_META.keys())
        try:
            import tensorflow as tf
            if os.path.exists(TFLITE_MODEL):
                self.interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL)
                self.interpreter.allocate_tensors()
                self.inp = self.interpreter.get_input_details()
                self.out = self.interpreter.get_output_details()
                self.model_loaded = True
                print("[OK] Model loaded")
        except Exception as e:
            print(f"[ERR] {e}")

    def predict(self, image):
        if not self.model_loaded:
            return np.zeros(len(self.labels))
        img = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = np.expand_dims(img, 0)
        self.interpreter.set_tensor(self.inp[0]['index'], img)
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self.out[0]['index'])[0]

class Smoother:
    def __init__(self, n=3):
        self.q = deque(maxlen=n)
    def add(self, p): self.q.append(p)
    def get(self): return np.mean(self.q, axis=0) if self.q else None
    def reset(self): self.q.clear()

# ── TTS ──
class TTS:
    def __init__(self):
        self.enabled = True
        self._q = []
        self._lock = threading.Lock()
        self._run = True
        self._evt = threading.Event()
        self._t = threading.Thread(target=self._worker, daemon=True)
        self._t.start()

    def _worker(self):
        e = None
        while self._run:
            if e is None:
                try:
                    import pyttsx3
                    e = pyttsx3.init()
                    e.setProperty('rate', 150)
                    e.setProperty('volume', 1.0)
                    print('[TTS] Engine initialized OK')
                except Exception as ex:
                    print(f'[TTS] Init failed: {ex}, retrying in 3s...')
                    self._evt.wait(timeout=3.0)
                    self._evt.clear()
                    continue
            self._evt.wait(timeout=1.0)
            self._evt.clear()
            while True:
                with self._lock:
                    if not self._q: break
                    txt = self._q.pop(0)
                try:
                    e.say(txt)
                    e.runAndWait()
                except Exception as ex:
                    print(f'[TTS] Speak error: {ex}')
                    e = None
                    break

    def speak(self, t):
        if not self.enabled: return
        with self._lock:
            self._q.clear(); self._q.append(t)
        self._evt.set()

    def stop(self):
        self._run = False; self._evt.set()


# ════════════════════════════════════════
#  MAIN APP
# ════════════════════════════════════════
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("🗑️ WasteVision AI — Smart Classification System")
        self.geometry("1280x800")
        self.minsize(1100, 700)

        # State
        self.cam = None
        self.cam_on = False
        self.detecting = False
        self.cur_img = None
        self.cur_preds = None
        self.cur_cls = None
        self.cur_conf = 0.0
        self.threshold = 0.60
        self.ss_count = 0
        self.fps = 0.0
        self.fps_t = deque(maxlen=30)
        self.stats = {c: 0 for c in CLASSES_META}
        self.total_scans = 0
        self.last_spk = None
        self.last_spk_t = 0

        self.clf = WasteClassifier()
        self.smoother = Smoother()
        self.tts = TTS()
        os.makedirs(DETECTION_FOLDER, exist_ok=True)

        self._build_sidebar()
        self._build_pages()
        self._show_page("upload")

        self.protocol("WM_DELETE_WINDOW", self._quit)

    # ── SIDEBAR ──
    def _build_sidebar(self):
        self.sidebar = ctk.CTkFrame(self, width=220, corner_radius=0,
                                     fg_color="#0a0f1a")
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        # Logo
        ctk.CTkLabel(self.sidebar, text="🗑️ WasteVision",
                     font=ctk.CTkFont("Segoe UI", 20, "bold"),
                     text_color="#00d4ff").pack(pady=(25, 2))
        ctk.CTkLabel(self.sidebar, text="AI Classification System",
                     font=ctk.CTkFont("Segoe UI", 11),
                     text_color="#667788").pack(pady=(0, 20))

        # Nav buttons
        self.nav_btns = {}
        nav_items = [
            ("upload", "📁  Image Upload"),
            ("live",   "📹  Live Detection"),
            ("stats",  "📊  Analytics"),
            ("settings","⚙️  Settings"),
        ]
        for key, label in nav_items:
            b = ctk.CTkButton(self.sidebar, text=label, anchor="w",
                              font=ctk.CTkFont("Segoe UI", 13, "bold"),
                              fg_color="transparent", text_color="#aabbcc",
                              hover_color="#1a2a3a", height=45,
                              corner_radius=10,
                              command=lambda k=key: self._show_page(k))
            b.pack(fill="x", padx=12, pady=3)
            self.nav_btns[key] = b

        # Spacer
        ctk.CTkFrame(self.sidebar, height=1, fg_color="#1a2a3a").pack(
            fill="x", padx=20, pady=15)

        # Model status card
        status_card = ctk.CTkFrame(self.sidebar, fg_color="#0f1a2e",
                                    corner_radius=12)
        status_card.pack(fill="x", padx=12, pady=5)
        st = "✅ Online" if self.clf.model_loaded else "❌ Offline"
        sc = "#00ff88" if self.clf.model_loaded else "#ff4444"
        ctk.CTkLabel(status_card, text="Model Status",
                     font=ctk.CTkFont(size=10),
                     text_color="#667788").pack(padx=12, pady=(8, 0), anchor="w")
        ctk.CTkLabel(status_card, text=st,
                     font=ctk.CTkFont(size=14, weight="bold"),
                     text_color=sc).pack(padx=12, anchor="w")
        ctk.CTkLabel(status_card, text="MobileNetV2 TFLite",
                     font=ctk.CTkFont(size=10),
                     text_color="#556677").pack(padx=12, pady=(0, 8), anchor="w")

        # Classes count
        ctk.CTkLabel(self.sidebar, text=f"📦 {len(self.clf.labels)} Classes",
                     font=ctk.CTkFont(size=11),
                     text_color="#556677").pack(pady=(10, 2))
        ctk.CTkLabel(self.sidebar, text=f"🎯 93.4% Accuracy",
                     font=ctk.CTkFont(size=11),
                     text_color="#556677").pack()

        # Bottom
        ctk.CTkLabel(self.sidebar, text="Session 7 · v2.0",
                     font=ctk.CTkFont(size=10),
                     text_color="#334455").pack(side="bottom", pady=15)

    # ── PAGES ──
    def _build_pages(self):
        self.page_container = ctk.CTkFrame(self, fg_color="#0e1117", corner_radius=0)
        self.page_container.pack(side="right", fill="both", expand=True)

        self.pages = {}
        self._build_upload_page()
        self._build_live_page()
        self._build_stats_page()
        self._build_settings_page()

    def _show_page(self, name):
        if name != "live" and self.cam_on:
            self._cam_stop()
        for p in self.pages.values():
            p.pack_forget()
        self.pages[name].pack(fill="both", expand=True)
        for k, b in self.nav_btns.items():
            if k == name:
                b.configure(fg_color="#1a3a5a", text_color="#00d4ff")
            else:
                b.configure(fg_color="transparent", text_color="#aabbcc")

    # ════════════════════════════════════
    #  PAGE 1: IMAGE UPLOAD
    # ════════════════════════════════════
    def _build_upload_page(self):
        page = ctk.CTkFrame(self.page_container, fg_color="#0e1117")
        self.pages["upload"] = page

        # Header
        hdr = ctk.CTkFrame(page, fg_color="#0e1117", height=60)
        hdr.pack(fill="x", padx=20, pady=(15, 5))
        ctk.CTkLabel(hdr, text="📁 Image Upload & Classification",
                     font=ctk.CTkFont(size=22, weight="bold"),
                     text_color="#ffffff").pack(side="left")

        body = ctk.CTkFrame(page, fg_color="#0e1117")
        body.pack(fill="both", expand=True, padx=15, pady=5)
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        # Left: Image display
        left = ctk.CTkFrame(body, fg_color="#141922", corner_radius=15)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=5)

        self.up_canvas = ctk.CTkCanvas(left, bg="#0a0f18", highlightthickness=0)
        self.up_canvas.pack(fill="both", expand=True, padx=10, pady=10)
        self.up_photo = None
        self.up_canvas.bind('<Configure>', lambda e: self._up_placeholder())
        self.after(200, self._up_placeholder)

        # Buttons row 1
        btn_row = ctk.CTkFrame(left, fg_color="transparent")
        btn_row.pack(fill="x", padx=10, pady=(0, 3))
        ctk.CTkButton(btn_row, text="📤 Browse Image", height=40,
                      font=ctk.CTkFont(size=13, weight="bold"),
                      fg_color="#0066ff", hover_color="#0044cc",
                      corner_radius=10,
                      command=self._upload).pack(side="left", padx=5, expand=True, fill="x")
        ctk.CTkButton(btn_row, text="🔄 Clear", height=40, width=80,
                      font=ctk.CTkFont(size=12, weight="bold"),
                      fg_color="#cc6600", hover_color="#aa5500",
                      corner_radius=10,
                      command=self._clear_upload).pack(side="left", padx=5)

        # Buttons row 2
        btn_row2 = ctk.CTkFrame(left, fg_color="transparent")
        btn_row2.pack(fill="x", padx=10, pady=(0, 5))
        ctk.CTkButton(btn_row2, text="📸 Save Result", height=35, width=100,
                      fg_color="#1a5276", hover_color="#2980b9",
                      corner_radius=10,
                      command=lambda: self._screenshot("upload")).pack(side="left", padx=5, expand=True, fill="x")
        ctk.CTkButton(btn_row2, text="🔊 Speak", height=35, width=80,
                      fg_color="#1a5276", hover_color="#2980b9",
                      corner_radius=10,
                      command=lambda: self.tts.speak(
                          f"This is {self.cur_cls}" if self.cur_cls else "No result"
                      )).pack(side="left", padx=5, expand=True, fill="x")
        ctk.CTkButton(btn_row2, text="🚩 Flag", height=35, width=70,
                      fg_color="#8B0000", hover_color="#a02020",
                      corner_radius=10,
                      command=lambda: self._flag("upload")).pack(side="left", padx=5, expand=True, fill="x")

        # Image info label
        self.up_img_info = ctk.CTkLabel(left, text="",
                                         font=ctk.CTkFont(size=10),
                                         text_color="#556677")
        self.up_img_info.pack(pady=(0, 5))

        # Right: Results
        right = ctk.CTkFrame(body, fg_color="#141922", corner_radius=15)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 0), pady=5)

        # Result card
        self.up_card = ctk.CTkFrame(right, fg_color="#1a2332", corner_radius=12)
        self.up_card.pack(fill="x", padx=12, pady=(12, 5))

        self.up_emoji = ctk.CTkLabel(self.up_card, text="❓",
                                      font=ctk.CTkFont(size=42))
        self.up_emoji.pack(pady=(15, 0))
        self.up_cls_lbl = ctk.CTkLabel(self.up_card, text="Upload an Image",
                                        font=ctk.CTkFont(size=20, weight="bold"),
                                        text_color="#667788")
        self.up_cls_lbl.pack(pady=(5, 2))
        self.up_conf_lbl = ctk.CTkLabel(self.up_card, text="",
                                         font=ctk.CTkFont(size=14))
        self.up_conf_lbl.pack()
        self.up_tip_lbl = ctk.CTkLabel(self.up_card, text="",
                                        font=ctk.CTkFont(size=11),
                                        text_color="#44aa77")
        self.up_tip_lbl.pack(pady=(2, 12))

        # Status badge
        self.up_badge = ctk.CTkLabel(self.up_card, text="  Waiting  ",
                                      font=ctk.CTkFont(size=11, weight="bold"),
                                      fg_color="#333", corner_radius=8,
                                      text_color="#888")
        self.up_badge.pack(pady=(0, 15))

        # Confidence bar label
        ctk.CTkLabel(right, text="CLASS PROBABILITIES",
                     font=ctk.CTkFont(size=10, weight="bold"),
                     text_color="#556677").pack(padx=15, pady=(10, 5), anchor="w")

        # Prob bars
        self.up_bars = {}
        for cls in self.clf.labels:
            meta = CLASSES_META.get(cls, {'color': '#888', 'emoji': '•'})
            row = ctk.CTkFrame(right, fg_color="transparent", height=28)
            row.pack(fill="x", padx=12, pady=1)
            row.pack_propagate(False)

            ctk.CTkLabel(row, text=f"{meta['emoji']} {cls.capitalize()}",
                        font=ctk.CTkFont(size=11), text_color="#aab",
                        width=100, anchor="w").pack(side="left", padx=(5, 8))

            bar_bg = ctk.CTkFrame(row, fg_color="#1a1a2e", corner_radius=5,
                                   height=12)
            bar_bg.pack(side="left", fill="x", expand=True, pady=8)
            bar_bg.pack_propagate(False)

            bar_fill = tk.Frame(bar_bg, bg=meta['color'], width=0)
            bar_fill.place(x=0, y=0, relheight=1.0, width=0)

            pct = ctk.CTkLabel(row, text="0%", font=ctk.CTkFont(size=10),
                              text_color="#667", width=45, anchor="e")
            pct.pack(side="right", padx=5)

            self.up_bars[cls] = (bar_bg, bar_fill, meta['color'], pct)

        # Inference info
        self.up_time_lbl = ctk.CTkLabel(right, text="",
                                         font=ctk.CTkFont(size=10),
                                         text_color="#445566")
        self.up_time_lbl.pack(pady=(8, 5))

        # Scan counter badge
        self.up_scan_badge = ctk.CTkLabel(right, text="  📊 0 images scanned  ",
                                           font=ctk.CTkFont(size=10, weight="bold"),
                                           fg_color="#1a2a3a", corner_radius=8,
                                           text_color="#667788")
        self.up_scan_badge.pack(pady=(0, 10))

    # ════════════════════════════════════
    #  PAGE 2: LIVE DETECTION
    # ════════════════════════════════════
    def _build_live_page(self):
        page = ctk.CTkFrame(self.page_container, fg_color="#0e1117")
        self.pages["live"] = page

        hdr = ctk.CTkFrame(page, fg_color="#0e1117", height=60)
        hdr.pack(fill="x", padx=20, pady=(15, 5))
        ctk.CTkLabel(hdr, text="📹 Live Camera Detection",
                     font=ctk.CTkFont(size=22, weight="bold")).pack(side="left")
        self.live_fps = ctk.CTkLabel(hdr, text="FPS: —",
                                      font=ctk.CTkFont("Consolas", 14, "bold"),
                                      text_color="#00d4ff")
        self.live_fps.pack(side="right", padx=10)

        body = ctk.CTkFrame(page, fg_color="#0e1117")
        body.pack(fill="both", expand=True, padx=15, pady=5)
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        # Left: Video
        left = ctk.CTkFrame(body, fg_color="#141922", corner_radius=15)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=5)

        self.live_canvas = ctk.CTkCanvas(left, bg="#0a0f18", highlightthickness=0)
        self.live_canvas.pack(fill="both", expand=True, padx=10, pady=10)
        self.live_photo = None
        self.after(300, self._live_placeholder)

        # Camera buttons
        btn_row = ctk.CTkFrame(left, fg_color="transparent")
        btn_row.pack(fill="x", padx=10, pady=(0, 10))

        self.btn_cam_open = ctk.CTkButton(btn_row, text="📷 Open Camera",
            height=40, fg_color="#0066ff", hover_color="#0044cc",
            corner_radius=10, command=self._cam_open)
        self.btn_cam_open.pack(side="left", padx=3, expand=True, fill="x")

        self.btn_detect = ctk.CTkButton(btn_row, text="▶ Start Detection",
            height=40, fg_color="#00884a", hover_color="#006633",
            corner_radius=10, state="disabled", command=self._detect_start)
        self.btn_detect.pack(side="left", padx=3, expand=True, fill="x")

        self.btn_cam_stop = ctk.CTkButton(btn_row, text="⏹ Stop",
            height=40, width=80, fg_color="#555", hover_color="#666",
            corner_radius=10, state="disabled", command=self._cam_stop)
        self.btn_cam_stop.pack(side="left", padx=3)

        ctk.CTkButton(btn_row, text="📸", height=40, width=50,
                      fg_color="#1a5276", hover_color="#2980b9",
                      corner_radius=10,
                      command=lambda: self._screenshot("live")).pack(side="left", padx=3)

        ctk.CTkButton(btn_row, text="🔊 Speak", height=40, width=80,
                      font=ctk.CTkFont(size=12, weight="bold"),
                      fg_color="#8B5CF6", hover_color="#7C3AED",
                      corner_radius=10,
                      command=self._live_speak).pack(side="left", padx=3)

        # Right: Results
        right = ctk.CTkFrame(body, fg_color="#141922", corner_radius=15)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 0), pady=5)

        # Status indicator
        self.live_status_card = ctk.CTkFrame(right, fg_color="#1a2332",
                                              corner_radius=12)
        self.live_status_card.pack(fill="x", padx=12, pady=(12, 5))

        self.live_indicator = ctk.CTkLabel(self.live_status_card,
            text="● Camera Off", font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#666")
        self.live_indicator.pack(pady=8)

        # Result card
        self.live_card = ctk.CTkFrame(right, fg_color="#1a2332", corner_radius=12)
        self.live_card.pack(fill="x", padx=12, pady=5)

        self.lv_emoji = ctk.CTkLabel(self.live_card, text="📹",
                                      font=ctk.CTkFont(size=38))
        self.lv_emoji.pack(pady=(10, 0))
        self.lv_cls = ctk.CTkLabel(self.live_card, text="—",
                                    font=ctk.CTkFont(size=18, weight="bold"),
                                    text_color="#667788")
        self.lv_cls.pack(pady=2)
        self.lv_conf = ctk.CTkLabel(self.live_card, text="0%",
                                     font=ctk.CTkFont(size=13),
                                     text_color="#667788")
        self.lv_conf.pack()
        self.lv_tip = ctk.CTkLabel(self.live_card, text="",
                                    font=ctk.CTkFont(size=10),
                                    text_color="#44aa77")
        self.lv_tip.pack(pady=(2, 10))

        # Threshold
        ctk.CTkLabel(right, text="CONFIDENCE THRESHOLD",
                     font=ctk.CTkFont(size=10, weight="bold"),
                     text_color="#556677").pack(padx=15, pady=(10, 2), anchor="w")

        self.live_th_lbl = ctk.CTkLabel(right, text="60%",
                                         font=ctk.CTkFont(size=18, weight="bold"),
                                         text_color="#00d4ff")
        self.live_th_lbl.pack()

        self.live_slider = ctk.CTkSlider(right, from_=30, to=95,
                                          number_of_steps=13,
                                          command=self._on_live_th)
        self.live_slider.set(60)
        self.live_slider.pack(fill="x", padx=15, pady=5)

        self.live_autospeak = ctk.CTkSwitch(right, text="Auto-Speak",
                                             font=ctk.CTkFont(size=11))
        self.live_autospeak.select()
        self.live_autospeak.pack(padx=15, pady=5, anchor="w")

        # Prob bars
        ctk.CTkLabel(right, text="CLASS PROBABILITIES",
                     font=ctk.CTkFont(size=10, weight="bold"),
                     text_color="#556677").pack(padx=15, pady=(8, 3), anchor="w")

        self.lv_bars = {}
        for cls in self.clf.labels:
            meta = CLASSES_META.get(cls, {'color': '#888', 'emoji': '•'})
            row = ctk.CTkFrame(right, fg_color="transparent", height=24)
            row.pack(fill="x", padx=12, pady=1)
            row.pack_propagate(False)

            ctk.CTkLabel(row, text=f"{meta['emoji']} {cls[:7]}",
                        font=ctk.CTkFont(size=10), text_color="#99a",
                        width=80, anchor="w").pack(side="left", padx=(3, 5))

            bar_bg = ctk.CTkFrame(row, fg_color="#1a1a2e", corner_radius=4, height=10)
            bar_bg.pack(side="left", fill="x", expand=True, pady=6)
            bar_bg.pack_propagate(False)

            bar_fill = tk.Frame(bar_bg, bg=meta['color'], width=0)
            bar_fill.place(x=0, y=0, relheight=1.0, width=0)

            pct = ctk.CTkLabel(row, text="0%", font=ctk.CTkFont(size=9),
                              text_color="#556", width=40, anchor="e")
            pct.pack(side="right", padx=3)

            self.lv_bars[cls] = (bar_bg, bar_fill, meta['color'], pct)

        # Flag
        ctk.CTkButton(right, text="🚩 Flag Error", height=32,
                      fg_color="#8B0000", hover_color="#a02020",
                      corner_radius=8,
                      command=lambda: self._flag("live")).pack(
            fill="x", padx=12, pady=(8, 10))

    # ════════════════════════════════════
    #  PAGE 3: ANALYTICS
    # ════════════════════════════════════
    def _build_stats_page(self):
        page = ctk.CTkScrollableFrame(self.page_container, fg_color="#0e1117")
        self.pages["stats"] = page

        ctk.CTkLabel(page, text="📊 Analytics Dashboard",
                     font=ctk.CTkFont(size=22, weight="bold")).pack(
            padx=20, pady=(15, 10), anchor="w")

        # Summary cards row
        cards = ctk.CTkFrame(page, fg_color="transparent")
        cards.pack(fill="x", padx=15, pady=5)
        for i in range(4): cards.grid_columnconfigure(i, weight=1)

        card_data = [
            ("Total Scans", "0", "#0066ff", "🔍"),
            ("Top Class", "—", "#00aa55", "🏆"),
            ("Avg Confidence", "—", "#ff8800", "📈"),
            ("Feedbacks", "0", "#cc3355", "🚩"),
        ]
        self.stat_cards = {}
        for i, (title, val, color, icon) in enumerate(card_data):
            c = ctk.CTkFrame(cards, fg_color="#141922", corner_radius=12)
            c.grid(row=0, column=i, sticky="ew", padx=5, pady=5)
            ctk.CTkLabel(c, text=icon, font=ctk.CTkFont(size=28)).pack(
                padx=15, pady=(12, 0), anchor="w")
            lbl = ctk.CTkLabel(c, text=val,
                               font=ctk.CTkFont(size=24, weight="bold"),
                               text_color=color)
            lbl.pack(padx=15, anchor="w")
            ctk.CTkLabel(c, text=title, font=ctk.CTkFont(size=11),
                        text_color="#667788").pack(padx=15, pady=(0, 12), anchor="w")
            self.stat_cards[title] = lbl

        # Per-class breakdown
        ctk.CTkLabel(page, text="PER-CLASS DETECTIONS",
                     font=ctk.CTkFont(size=12, weight="bold"),
                     text_color="#667788").pack(padx=20, pady=(15, 5), anchor="w")

        self.stat_class_labels = {}
        for cls in self.clf.labels:
            meta = CLASSES_META.get(cls, {'color': '#888', 'emoji': '•', 'tip': ''})
            row = ctk.CTkFrame(page, fg_color="#141922", corner_radius=10, height=50)
            row.pack(fill="x", padx=15, pady=3)
            row.pack_propagate(False)

            ctk.CTkLabel(row, text=f"  {meta['emoji']}  {cls.upper()}",
                        font=ctk.CTkFont(size=13, weight="bold"),
                        text_color=meta['color']).pack(side="left", padx=10)

            cnt_lbl = ctk.CTkLabel(row, text="0 detections",
                                    font=ctk.CTkFont(size=12),
                                    text_color="#778899")
            cnt_lbl.pack(side="right", padx=15)
            self.stat_class_labels[cls] = cnt_lbl

        # Refresh button
        ctk.CTkButton(page, text="🔄 Refresh Stats", height=40,
                      fg_color="#1a5276", hover_color="#2980b9",
                      corner_radius=10,
                      command=self._refresh_stats).pack(padx=15, pady=15)

    # ════════════════════════════════════
    #  PAGE 4: SETTINGS
    # ════════════════════════════════════
    def _build_settings_page(self):
        page = ctk.CTkScrollableFrame(self.page_container, fg_color="#0e1117")
        self.pages["settings"] = page

        ctk.CTkLabel(page, text="⚙️ Settings",
                     font=ctk.CTkFont(size=22, weight="bold")).pack(
            padx=20, pady=(15, 10), anchor="w")

        # Model info card
        mc = ctk.CTkFrame(page, fg_color="#141922", corner_radius=12)
        mc.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(mc, text="🧠 Model Information",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(
            padx=15, pady=(12, 5), anchor="w")
        info = [
            f"Architecture: MobileNetV2",
            f"Format: TensorFlow Lite",
            f"Input Size: {IMG_SIZE}×{IMG_SIZE}×3",
            f"Classes: {len(self.clf.labels)}",
            f"Test Accuracy: 93.4%",
            f"Model Path: {TFLITE_MODEL}",
        ]
        for line in info:
            ctk.CTkLabel(mc, text=f"  {line}", font=ctk.CTkFont(size=11),
                        text_color="#8899aa").pack(padx=15, anchor="w")
        ctk.CTkLabel(mc, text="").pack(pady=5)

        # Detection settings
        ds = ctk.CTkFrame(page, fg_color="#141922", corner_radius=12)
        ds.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(ds, text="🎯 Detection Settings",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(
            padx=15, pady=(12, 5), anchor="w")

        ctk.CTkLabel(ds, text="Default Threshold",
                     font=ctk.CTkFont(size=11), text_color="#8899aa").pack(
            padx=15, anchor="w")
        self.set_th_slider = ctk.CTkSlider(ds, from_=30, to=95, number_of_steps=13)
        self.set_th_slider.set(60)
        self.set_th_slider.pack(fill="x", padx=15, pady=5)

        ctk.CTkLabel(ds, text="Smoothing Window (frames)",
                     font=ctk.CTkFont(size=11), text_color="#8899aa").pack(
            padx=15, pady=(5, 0), anchor="w")
        self.set_smooth = ctk.CTkOptionMenu(ds, values=["1", "3", "5", "7"],
                                             fg_color="#1a2a3a")
        self.set_smooth.set("3")
        self.set_smooth.pack(padx=15, pady=5, anchor="w")
        ctk.CTkLabel(ds, text="").pack(pady=3)

        # Audio settings
        aus = ctk.CTkFrame(page, fg_color="#141922", corner_radius=12)
        aus.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(aus, text="🔊 Audio Settings",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(
            padx=15, pady=(12, 5), anchor="w")
        self.set_tts = ctk.CTkSwitch(aus, text="Enable Text-to-Speech")
        self.set_tts.select()
        self.set_tts.pack(padx=15, pady=5, anchor="w")
        ctk.CTkLabel(aus, text="").pack(pady=3)

        # Paths
        ps = ctk.CTkFrame(page, fg_color="#141922", corner_radius=12)
        ps.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(ps, text="📂 File Paths",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(
            padx=15, pady=(12, 5), anchor="w")
        paths = [
            f"Screenshots: {os.path.abspath(DETECTION_FOLDER)}",
            f"Feedback: {os.path.abspath(FEEDBACK_FILE)}",
            f"Labels: {os.path.abspath(LABELS_FILE)}",
        ]
        for p in paths:
            ctk.CTkLabel(ps, text=f"  {p}", font=ctk.CTkFont(size=10),
                        text_color="#667788").pack(padx=15, anchor="w")
        ctk.CTkLabel(ps, text="").pack(pady=5)

        # About
        ab = ctk.CTkFrame(page, fg_color="#141922", corner_radius=12)
        ab.pack(fill="x", padx=15, pady=(5, 15))
        ctk.CTkLabel(ab, text="ℹ️ About",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(
            padx=15, pady=(12, 5), anchor="w")
        ctk.CTkLabel(ab, text="  WasteVision AI v2.0",
                     font=ctk.CTkFont(size=11),
                     text_color="#8899aa").pack(padx=15, anchor="w")
        ctk.CTkLabel(ab, text="  Session 7: GUI Development & System Integration",
                     font=ctk.CTkFont(size=11),
                     text_color="#667788").pack(padx=15, anchor="w")
        ctk.CTkLabel(ab, text="  Built with CustomTkinter + TensorFlow Lite",
                     font=ctk.CTkFont(size=11),
                     text_color="#667788").pack(padx=15, pady=(0, 12), anchor="w")

    # ════════════════════════════════════
    #  ACTIONS
    # ════════════════════════════════════
    def _upload(self):
        path = filedialog.askopenfilename(
            title="Select Waste Image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All", "*.*")])
        if not path: return

        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Error", f"Cannot load: {path}")
            return

        self.cur_img = img
        self.up_photo = self._show_on(self.up_canvas, img)

        t0 = time.time()
        probs = self.clf.predict(img)
        ms = (time.time() - t0) * 1000

        idx = np.argmax(probs)
        conf = float(probs[idx])
        cls = self.clf.labels[idx]
        self.cur_preds, self.cur_cls, self.cur_conf = probs, cls, conf

        meta = CLASSES_META.get(cls, {'color':'#888','emoji':'?','tip':''})
        self.up_emoji.configure(text=meta['emoji'])
        self.up_cls_lbl.configure(text=cls.upper(), text_color=meta['color'])
        self.up_conf_lbl.configure(text=f"{conf*100:.1f}% confidence",
                                    text_color="#00ff88" if conf>=self.threshold else "#ff9500")
        self.up_tip_lbl.configure(text=f"💡 {meta['tip']}")

        badge = "✅ DETECTED" if conf >= self.threshold else "🔍 LOW CONFIDENCE"
        bc = "#00bb55" if conf >= self.threshold else "#cc8800"
        self.up_badge.configure(text=f"  {badge}  ", fg_color=bc, text_color="#fff")

        self._update_bars(self.up_bars, probs, cls)
        self.up_time_lbl.configure(text=f"⏱ {ms:.0f}ms | {os.path.basename(path)}")

        # Show image info
        h, w = img.shape[:2]
        fsize = os.path.getsize(path) / 1024
        self.up_img_info.configure(text=f"📐 {w}×{h}px | {fsize:.0f} KB | {os.path.basename(path)}")

        self.total_scans += 1
        self.stats[cls] = self.stats.get(cls, 0) + 1
        self.up_scan_badge.configure(text=f"  📊 {self.total_scans} images scanned  ")

        if conf >= self.threshold:
            self.tts.speak(f"This is {cls}")

    def _cam_open(self):
        if self.cam_on: return
        self.cam = cv2.VideoCapture(0)
        self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.cam.isOpened():
            messagebox.showerror("Camera", "Cannot open webcam!")
            return
        self.cam_on = True
        self.detecting = False
        self.btn_cam_open.configure(state="disabled")
        self.btn_cam_stop.configure(state="normal")
        self.btn_detect.configure(state="normal", text="▶ Start Detection")
        self.live_indicator.configure(text="● Camera Preview", text_color="#00d4ff")
        self._cam_loop()

    def _cam_stop(self):
        self.cam_on = False
        self.detecting = False
        if self.cam: self.cam.release(); self.cam = None
        self.btn_cam_open.configure(state="normal")
        self.btn_cam_stop.configure(state="disabled")
        self.btn_detect.configure(state="disabled", text="▶ Start Detection")
        self.live_indicator.configure(text="● Camera Off", text_color="#666")
        self.live_fps.configure(text="FPS: —")
        self.after(100, self._live_placeholder)

    def _detect_start(self):
        if not self.cam_on: return
        self.detecting = not self.detecting
        self.smoother.reset()
        if self.detecting:
            self.btn_detect.configure(text="⏸ Pause Detection",
                                       fg_color="#cc6600", hover_color="#aa5500")
            self.live_indicator.configure(text="● AI Detection Active",
                                          text_color="#00ff88")
            self.tts.speak("Detection started")
        else:
            self.btn_detect.configure(text="▶ Start Detection",
                                       fg_color="#00884a", hover_color="#006633")
            self.live_indicator.configure(text="● Camera Preview",
                                          text_color="#00d4ff")
            self.lv_cls.configure(text="—", text_color="#667788")
            self.lv_conf.configure(text="0%", text_color="#667788")
            self.lv_emoji.configure(text="📹")
            self.tts.speak("Detection paused")

    def _cam_loop(self):
        if not self.cam_on or not self.cam: return
        t0 = time.time()

        ret, frame = self.cam.read()
        if not ret:
            self._cam_stop(); return

        self.cur_img = frame.copy()
        self.live_photo = self._show_on(self.live_canvas, frame)

        if self.detecting:
            probs = self.clf.predict(frame)
            self.smoother.add(probs)
            sm = self.smoother.get()
            if sm is not None:
                idx = np.argmax(sm)
                conf = float(sm[idx])
                cls = self.clf.labels[idx]
                self.cur_preds, self.cur_cls, self.cur_conf = sm, cls, conf

                meta = CLASSES_META.get(cls, {'color':'#888','emoji':'?','tip':''})
                self.lv_emoji.configure(text=meta['emoji'])
                self.lv_cls.configure(text=cls.upper(), text_color=meta['color'])
                self.lv_conf.configure(text=f"{conf*100:.1f}%",
                    text_color="#00ff88" if conf>=self.threshold else "#ff9500")
                self.lv_tip.configure(text=f"💡 {meta['tip']}")

                self._update_bars(self.lv_bars, sm, cls)

                # Auto-speak
                if self.live_autospeak.get() and conf >= self.threshold:
                    now = time.time()
                    if cls != self.last_spk or (now - self.last_spk_t) > 3.0:
                        self.tts.speak(f"Detected {cls}")
                        self.last_spk = cls
                        self.last_spk_t = now
                        self.total_scans += 1
                        self.stats[cls] = self.stats.get(cls, 0) + 1

        self.fps_t.append(time.time() - t0)
        self.fps = 1.0 / (sum(self.fps_t) / len(self.fps_t))
        self.live_fps.configure(text=f"FPS: {self.fps:.0f}")

        self.after(30, self._cam_loop)

    # ── HELPERS ──
    def _show_on(self, canvas, cv_img):
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        if cw < 10 or ch < 10: return None
        rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        ih, iw = rgb.shape[:2]
        s = min(cw/iw, ch/ih) * 0.95
        rgb = cv2.resize(rgb, (int(iw*s), int(ih*s)))
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        canvas.delete("all")
        canvas.create_image(cw//2, ch//2, anchor="center", image=photo)
        return photo

    def _update_bars(self, bars, probs, top):
        for i, cls in enumerate(self.clf.labels):
            bg, fill, color, pct = bars[cls]
            w = bg.winfo_width()
            if w < 5: w = 120
            fill.place(x=0, y=0, relheight=1.0, width=max(1, int(probs[i]*w)))
            pct.configure(text=f"{probs[i]*100:.1f}%",
                         text_color="#fff" if cls==top else "#556")

    def _live_speak(self):
        """Manual speak button for live detection."""
        if self.cur_cls and self.detecting:
            self.tts.speak(f"Detected {self.cur_cls}, confidence {self.cur_conf*100:.0f} percent")
        elif self.cur_cls:
            self.tts.speak(f"Last detected {self.cur_cls}")
        else:
            self.tts.speak("No detection yet")

    def _clear_upload(self):
        """Reset the upload dashboard for a new image."""
        self.cur_img = None
        self.cur_preds = None
        self.cur_cls = None
        self.cur_conf = 0.0
        self.up_photo = None
        self.up_emoji.configure(text="❓")
        self.up_cls_lbl.configure(text="Upload an Image", text_color="#667788")
        self.up_conf_lbl.configure(text="")
        self.up_tip_lbl.configure(text="")
        self.up_badge.configure(text="  Waiting  ", fg_color="#333", text_color="#888")
        self.up_time_lbl.configure(text="")
        self.up_img_info.configure(text="")
        for cls in self.clf.labels:
            bg, fill, color, pct = self.up_bars[cls]
            fill.place(x=0, y=0, relheight=1.0, width=0)
            pct.configure(text="0%", text_color="#667")
        self._up_placeholder()
        self.tts.speak("Cleared. Ready for new image.")

    def _up_placeholder(self):
        c = self.up_canvas
        w, h = c.winfo_width(), c.winfo_height()
        if w > 1 and h > 1:
            c.delete("all")
            c.create_text(w//2, h//2-30, text="📁", font=("Segoe UI", 44), fill="#2a2a3a")
            c.create_text(w//2, h//2+20, text="Click 'Browse Image' to upload",
                         font=("Segoe UI", 13), fill="#445")
            c.create_text(w//2, h//2+45, text="or drag and drop an image here",
                         font=("Segoe UI", 10), fill="#334")
            c.create_text(w//2, h//2+70, text="JPG · PNG · BMP · WEBP",
                         font=("Segoe UI", 9), fill="#2a2a3a")

    def _live_placeholder(self):
        c = self.live_canvas
        w, h = c.winfo_width(), c.winfo_height()
        if w > 1 and h > 1:
            c.delete("all")
            c.create_text(w//2, h//2-20, text="📹", font=("Segoe UI", 44), fill="#2a2a3a")
            c.create_text(w//2, h//2+25, text="Click 'Open Camera' to start",
                         font=("Segoe UI", 13), fill="#334")

    def _on_live_th(self, v):
        self.threshold = v / 100.0
        self.live_th_lbl.configure(text=f"{int(v)}%")

    def _screenshot(self, src):
        if self.cur_img is None:
            messagebox.showinfo("Screenshot", "No image!"); return
        self.ss_count += 1
        c = self.cur_cls or "unknown"
        fn = f"{time.strftime('%Y%m%d_%H%M%S')}_{c}_{self.ss_count}.jpg"
        cv2.imwrite(os.path.join(DETECTION_FOLDER, fn), self.cur_img)
        self.tts.speak("Screenshot saved")

    def _flag(self, src):
        if not self.cur_cls:
            messagebox.showinfo("Flag", "No prediction yet!"); return
        ans = simpledialog.askstring("Flag Misclassification",
            f"Predicted: {self.cur_cls.upper()} ({self.cur_conf*100:.1f}%)\n\n"
            f"Correct class?\n{', '.join(self.clf.labels)}", parent=self)
        if not ans: return
        ans = ans.strip().lower()
        if ans not in self.clf.labels:
            messagebox.showwarning("Invalid", f"Not a valid class: {ans}"); return

        entry = {"timestamp": datetime.now().isoformat(),
                 "predicted": self.cur_cls, "correct": ans,
                 "confidence": round(float(self.cur_conf), 4), "source": src}
        log = []
        if os.path.exists(FEEDBACK_FILE):
            try:
                with open(FEEDBACK_FILE) as f: log = json.load(f)
            except: pass
        log.append(entry)
        with open(FEEDBACK_FILE, 'w') as f: json.dump(log, f, indent=2)
        messagebox.showinfo("Thanks!", f"Recorded: {self.cur_cls} → {ans}\nTotal: {len(log)}")

    def _refresh_stats(self):
        self.stat_cards["Total Scans"].configure(text=str(self.total_scans))
        if self.total_scans > 0:
            top = max(self.stats, key=self.stats.get)
            self.stat_cards["Top Class"].configure(text=top.capitalize())
            self.stat_cards["Avg Confidence"].configure(
                text=f"{self.cur_conf*100:.0f}%" if self.cur_conf else "—")
        fb = 0
        if os.path.exists(FEEDBACK_FILE):
            try:
                with open(FEEDBACK_FILE) as f: fb = len(json.load(f))
            except: pass
        self.stat_cards["Feedbacks"].configure(text=str(fb))
        for cls in self.clf.labels:
            self.stat_class_labels[cls].configure(
                text=f"{self.stats.get(cls, 0)} detections")

    def _quit(self):
        self.cam_on = False
        self.detecting = False
        if self.cam: self.cam.release()
        self.tts.stop()
        self.destroy()


if __name__ == "__main__":
    app = App()
    app.mainloop()
