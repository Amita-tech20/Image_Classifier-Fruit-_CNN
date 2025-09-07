import streamlit as st

# ---------------- Page Styling ----------------
def set_bg():
    page_bg = f"""
    <style>
    .stApp {{
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        color: white;
    }}
    .stButton>button {{
        background: rgba(255, 255, 255, 0.2);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        color: white;
        font-size: 18px;
        border-radius: 10px;
        padding: 12px 24px;
        transition: 0.3s;
        box-shadow: 3px 3px 10px rgba(255, 255, 255, 0.2);
    }}
    .stButton>button:hover {{
        background: rgba(255, 255, 255, 0.4);
        transform: scale(1.05);
    }}
    .title-text {{
        text-align: center;
        font-size: 42px;
        font-weight: bold;
        color: #ffffff;
        text-shadow: 2px 2px 10px rgba(0, 0, 0, 0.5);
        padding-bottom: 20px;
    }}
    </style>
    """
    st.markdown(page_bg, unsafe_allow_html=True)


set_bg()

# ---------------- Title ----------------
st.markdown("<h1 class='title-text'>🌟 Image Classifier Dashboard</h1>", unsafe_allow_html=True)
st.markdown("### Select a Category to Start Classification")

# ---------------- Sidebar Navigation ----------------
selected_page = st.sidebar.radio("🔍 Navigation", ["🏠 Home", "📂 Image Classifier", "⚙ Settings"])

# ---------------- Home Page ----------------
if selected_page == "🏠 Home":
    st.markdown("""
    ### 📌 About Image Classification
    Image classification is a fundamental task in machine learning where a model is trained to recognize objects in images. 
    This project classifies images into different categories such as Flowers, Animals, Fruits, and more.
    
    ### 🔹 How It Works
    1. The model processes an input image.  
    2. It extracts features and compares them with the trained dataset.  
    3. It predicts the most relevant category with a confidence score.  
    """, unsafe_allow_html=True)

# ---------------- Image Classifier Page ----------------
elif selected_page == "📂 Image Classifier":
    st.markdown("""
    ### 🗂 Image Classification Information
    - Ensure that images are well-labeled and organized.  
    - The dataset should include multiple images per category for better accuracy.  
    - Users can upload new datasets to improve model training.  
    """, unsafe_allow_html=True)
    
    cols = st.columns(3)
    with cols[0]:
        if st.button("🌸 Start Flowers"):
            st.switch_page("pages/Flowers.py")

    with cols[1]:
        if st.button("🍎 Start Fruits"):
            st.switch_page("pages/Fruits.py")

# ---------------- Settings Page ----------------
elif selected_page == "⚙ Settings":
    st.markdown("""
    ### ⚙ Model Settings
    - Adjust parameters such as model type, confidence threshold, and dataset preferences.  
    - Users can fine-tune settings to improve classification accuracy.  
    - Upload custom images to test the classifier in real-time.  
    """, unsafe_allow_html=True)

# ---------------- Footer ----------------
st.markdown("""
    <div style="text-align: center; margin-top: 50px; font-size: 14px; color: #aaa;">
        © 2025 Image Classifier | Designed with ❤️ by Amita Pujare
    </div>
    """, unsafe_allow_html=True)
