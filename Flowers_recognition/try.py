import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
import streamlit as st

# ---------- Page setup ----------
st.set_page_config(page_title="Flower Lens", page_icon="🌼", layout="centered")
st.title("🌼 Flower Lens — CNN Classifier (Upload or Camera)")

# Use only tf.keras to avoid version mix issues
FLOWER_NAMES = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']
IMG_SIZE = (180, 180)

# ---------- Sidebar: model config ----------
with st.sidebar:
    st.header("Model settings")
    default_model_path = r'C:\Users\Ankita\Desktop\Image_Classifier_Project\Flowers_recognition\Flower_Recog_Model.h5'
    default_weights_path = r'C:\Users\Ankita\Desktop\Image_Classifier_Project\Flowers_recognition\Flower_Recog_Model.weights.h5'

    model_path = st.text_input("Model (.h5) path", value=default_model_path)
    weights_path = st.text_input("Weights (.weights.h5) path (optional)", value=default_weights_path)
    topk = st.slider("Show top-k predictions", min_value=1, max_value=len(FLOWER_NAMES), value=3)

@st.cache_resource(show_spinner=False)
def load_flower_model(model_path: str, weights_path: str | None):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = keras.models.load_model(model_path)
    if weights_path and os.path.exists(weights_path):
        model.load_weights(weights_path)
    return model

# Try to load once and keep it cached
try:
    model = load_flower_model(model_path, weights_path if os.path.exists(weights_path) else None)
except Exception as e:
    st.error(str(e))
    st.stop()

# ---------- Prediction helpers ----------
def predict_topk(file_like, k=3):
    """
    file_like: path or file-like object (works for uploader and camera)
    returns: list of (label, prob) sorted desc
    """
    img = tf.keras.utils.load_img(file_like, target_size=IMG_SIZE)
    x = tf.keras.utils.img_to_array(img)
    # NOTE: If your model expects [0,1] scaling and you didn't include a Rescaling layer,
    # uncomment the next line.
    # x = x / 255.0
    x = tf.expand_dims(x, 0)  # (1, H, W, 3)
    preds = model.predict(x, verbose=0)[0]
    probs = tf.nn.softmax(preds).numpy()
    idxs = np.argsort(probs)[::-1][:k]
    return [(FLOWER_NAMES[i], float(probs[i])) for i in idxs]

def render_predictions(title, preds):
    st.subheader(title)
    best_label, best_p = preds[0]
    st.success(f"Prediction: **{best_label}** ({best_p*100:.2f}%)")
    st.write("Top results:")
    for label, p in preds:
        st.write(f"- {label}: {p*100:.2f}%")

# ---------- UI: Tabs for Upload vs Camera ----------
tab_upload, tab_camera = st.tabs(["📁 Upload image", "📷 Use camera"])

with tab_upload:
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None:
        st.image(uploaded, caption="Uploaded image", width=260)
        preds = predict_topk(uploaded, k=topk)
        render_predictions("Upload Prediction", preds)

with tab_camera:
    cam_img = st.camera_input("Take a photo")
    if cam_img is not None:
        st.image(cam_img, caption="Captured image", width=260)
        preds = predict_topk(cam_img, k=topk)
        render_predictions("Camera Prediction", preds)

st.caption("Tip: If accuracy looks off, check whether your training pipeline used Rescaling(1./255) and toggle the normalization line in code accordingly.")
