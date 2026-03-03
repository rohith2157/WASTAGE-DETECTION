"""
🗑️ WasteVision AI — Streamlit Web App
Smart Waste Classification using MobileNetV2 + TFLite
Deploy on Streamlit Cloud for free!
"""

import streamlit as st
import numpy as np
from PIL import Image
import os
import json

# ── Page Config ──
st.set_page_config(
    page_title="WasteVision AI — Smart Waste Classifier",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Paths ──
MODEL_PATH = os.path.join("trained_model_local", "waste_classifier.tflite")
LABELS_PATH = os.path.join("trained_model_local", "labels.txt")
METADATA_PATH = os.path.join("trained_model_local", "model_metadata.json")

# ── Waste Info ──
WASTE_INFO = {
    "battery":     {"emoji": "🔋", "color": "#FF4444", "bin": "⚠️ Hazardous Waste Bin", "tip": "Never throw in regular trash. Take to e-waste collection points."},
    "biological":  {"emoji": "🍂", "color": "#4CAF50", "bin": "🟢 Organic / Compost Bin", "tip": "Can be composted to create fertilizer."},
    "clothes":     {"emoji": "👕", "color": "#9C27B0", "bin": "👜 Textile / Donation Bin", "tip": "Donate if reusable, or recycle at textile bins."},
    "metal":       {"emoji": "🥫", "color": "#607D8B", "bin": "♻️ Metal Recycling Bin", "tip": "Rinse cans before recycling. Aluminum is infinitely recyclable!"},
    "paper":       {"emoji": "📄", "color": "#FF9800", "bin": "📦 Paper Recycling Bin", "tip": "Keep dry. Remove any plastic coating before recycling."},
    "plastic":     {"emoji": "🥤", "color": "#2196F3", "bin": "♻️ Plastic Recycling Bin", "tip": "Check the recycling number. Rinse containers before recycling."},
    "white-glass": {"emoji": "🍾", "color": "#E0E0E0", "bin": "🫙 Glass Recycling Bin", "tip": "Separate by color. Remove caps before recycling."},
}

# ── Custom CSS ──
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');

    .main { font-family: 'Inter', sans-serif; }

    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00C853 0%, #00BFA5 50%, #2196F3 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0;
    }

    .hero-sub {
        text-align: center;
        color: #aaa;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    .result-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 16px;
        padding: 2rem;
        border: 1px solid rgba(255,255,255,0.1);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }

    .class-name {
        font-size: 2rem;
        font-weight: 800;
        text-transform: uppercase;
    }

    .confidence-bar-bg {
        background: rgba(255,255,255,0.1);
        border-radius: 8px;
        height: 12px;
        margin: 4px 0;
    }

    .confidence-bar {
        height: 12px;
        border-radius: 8px;
        transition: width 0.5s ease;
    }

    .stat-box {
        background: rgba(255,255,255,0.05);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.08);
    }

    .stat-number {
        font-size: 1.8rem;
        font-weight: 800;
        color: #00C853;
    }
</style>
""", unsafe_allow_html=True)


# ── Load Model ──
@st.cache_resource
def load_model():
    """Load TFLite model and labels."""
    try:
        import tensorflow as tf
    except ImportError:
        try:
            import tflite_runtime.interpreter as tflite
            interpreter = tflite.Interpreter(model_path=MODEL_PATH)
            interpreter.allocate_tensors()
            with open(LABELS_PATH) as f:
                labels = [l.strip() for l in f if l.strip()]
            return interpreter, labels
        except ImportError:
            return None, None

    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    with open(LABELS_PATH) as f:
        labels = [l.strip() for l in f if l.strip()]
    return interpreter, labels


def predict(interpreter, image, labels):
    """Run inference on a single image."""
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_shape = input_details[0]['shape'][1:3]

    # Preprocess
    img = image.resize((input_shape[1], input_shape[0]))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Infer
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0]

    # Results
    top_idx = np.argmax(output)
    return labels[top_idx], float(output[top_idx]), {labels[i]: float(output[i]) for i in range(len(labels))}


# ══════════════════════════════════════════
#  UI
# ══════════════════════════════════════════

# ── Hero ──
st.markdown('<h1 class="hero-title">♻️ WasteVision AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-sub">Smart Waste Classification powered by MobileNetV2 • 93.4% Accuracy • 7 Categories</p>', unsafe_allow_html=True)

# ── Sidebar ──
with st.sidebar:
    st.markdown("## 🧠 Model Info")

    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH) as f:
            meta = json.load(f)
        st.markdown(f"""
        | Detail | Value |
        |--------|-------|
        | **Architecture** | {meta.get('model_type', 'MobileNetV2')} |
        | **Accuracy** | {meta.get('test_accuracy', 0)*100:.1f}% |
        | **Input Size** | {meta.get('input_size', [224,224,3])[0]}×{meta.get('input_size', [224,224,3])[1]} |
        | **Classes** | {len(meta.get('class_names', []))} |
        """)

    st.divider()
    st.markdown("## 🗂️ Waste Categories")
    for cls, info in WASTE_INFO.items():
        st.markdown(f"{info['emoji']} **{cls.replace('-', ' ').title()}** → {info['bin']}")

    st.divider()
    st.markdown("## 📊 Quick Stats")
    col1, col2 = st.columns(2)
    col1.metric("Categories", "7")
    col2.metric("Accuracy", "93.4%")

# ── Main ──
interpreter, labels = load_model()

if interpreter is None:
    st.error("❌ Model could not be loaded. Make sure `trained_model_local/waste_classifier.tflite` exists.")
    st.stop()

# Upload section
st.markdown("---")
col_upload, col_result = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown("### 📤 Upload Waste Image")
    uploaded = st.file_uploader(
        "Drag & drop or click to upload",
        type=["jpg", "jpeg", "png", "webp"],
        help="Supported: JPG, PNG, WEBP"
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)

with col_result:
    if uploaded:
        st.markdown("### 🔍 Classification Result")

        # Predict
        class_name, confidence, all_probs = predict(interpreter, image, labels)
        info = WASTE_INFO.get(class_name, {"emoji": "❓", "color": "#888", "bin": "Unknown", "tip": ""})

        # Result card
        st.markdown(f"""
        <div class="result-card">
            <div style="font-size: 3rem; text-align: center;">{info['emoji']}</div>
            <div class="class-name" style="text-align: center; color: {info['color']};">
                {class_name.replace('-', ' ')}
            </div>
            <div style="text-align: center; font-size: 1.4rem; color: #ccc; margin: 0.5rem 0;">
                Confidence: <strong style="color: {info['color']}">{confidence*100:.1f}%</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Disposal info
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.05); border-radius: 12px; padding: 1rem; margin: 1rem 0; border-left: 4px solid {info['color']};">
            <strong>🗑️ Dispose in:</strong> {info['bin']}<br/>
            <strong>💡 Tip:</strong> {info['tip']}
        </div>
        """, unsafe_allow_html=True)

        # All probabilities
        st.markdown("#### 📊 All Predictions")
        sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)
        for cls, prob in sorted_probs:
            ci = WASTE_INFO.get(cls, {"emoji": "❓", "color": "#888"})
            col_a, col_b, col_c = st.columns([1, 4, 1])
            col_a.markdown(f"{ci['emoji']} **{cls}**")
            col_b.progress(prob)
            col_c.markdown(f"**{prob*100:.1f}%**")
    else:
        st.markdown("### 🔍 Classification Result")
        st.info("👈 Upload a waste image to see the classification result!")

# ── Footer ──
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #666;'>Built with ❤️ by Rohith | MobileNetV2 + TFLite | "
    "<a href='https://github.com/rohith2157/WASTAGE-DECTION' target='_blank'>GitHub Repo</a></p>",
    unsafe_allow_html=True
)
