import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
import streamlit as st

# ---------- Page setup ----------
st.set_page_config(page_title="Fruit Lens", layout="centered")
st.title("Fruit Lens — CNN Classifier (Upload or Camera)")

FRUITS_NAMES = ['Apple', 'Banana', 'Grape', 'Mango']
IMG_SIZE = (180, 180)

model_path = r'C:\Users\Ankita\Desktop\Image_Classifier_Project\Fruit_Recog_Model.h5'
weights_path = r'C:\Users\Ankita\Desktop\Image_Classifier_Project\Fruit_Recog_Model.weights.h5'

@st.cache_resource(show_spinner=False)
def load_fruit_model(model_path: str, weights_path: str | None):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = keras.models.load_model(model_path)
    if weights_path and os.path.exists(weights_path):
        model.load_weights(weights_path)
    return model

try:
    model = load_fruit_model(model_path, weights_path if os.path.exists(weights_path) else None)
except Exception as e:
    st.error(str(e))
    st.stop()

# ---------- Prediction helpers ----------
def predict_topk(file_like, k=3):
    img = tf.keras.utils.load_img(file_like, target_size=IMG_SIZE)
    x = tf.keras.utils.img_to_array(img)
    # x = x / 255.0  # enable if model trained with normalization
    x = tf.expand_dims(x, 0)
    preds = model.predict(x, verbose=0)[0]
    probs = tf.nn.softmax(preds).numpy()
    idxs = np.argsort(probs)[::-1][:k]
    return [(FRUITS_NAMES[i], float(probs[i])) for i in idxs]

def render_predictions(title, preds):
    st.subheader(title)
    best_label, best_p = preds[0]
    st.success(f"Prediction: **{best_label}** ({best_p*100:.2f}%)")
    st.write("Top results:")
    for label, p in preds:
        st.write(f"- {label}: {p*100:.2f}%")

# ---------- UI ----------
# let user select how many top results to show
topk = st.slider("Select number of top predictions", 1, len(FRUITS_NAMES), 3)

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
