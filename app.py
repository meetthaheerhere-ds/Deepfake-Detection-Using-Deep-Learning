# ============================================================
# Deepfake Detection using Deep Learning
# Streamlit Web Application
# ============================================================

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="Deepfake Detection",
    page_icon="🧠",
    layout="centered"
)

# ============================================================
# Custom CSS
# ============================================================

st.markdown("""
<style>

.main {
    background-color: #f8f9fa;
}

h1 {
    color: #0E76A8;
    text-align: center;
}

div.stButton > button:first-child{
    background-color:#0E76A8;
    color:white;
    width:100%;
    height:50px;
    border-radius:10px;
    font-size:18px;
}

div.stButton > button:hover{
    background-color:#095a7a;
    color:white;
}

[data-testid="stMetric"]{
    background:#f5f5f5;
    padding:15px;
    border-radius:10px;
}

.footer{
    text-align:center;
    color:gray;
    font-size:14px;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# Project Configuration
# ============================================================

MODEL_PATH = "Models/deepfake_mobilenetv2.keras"

IMAGE_SIZE = (224, 224)

# ============================================================
# Load Model
# ============================================================

@st.cache_resource
def load_deepfake_model():

    model = load_model(MODEL_PATH)

    return model

model = load_deepfake_model()

# ============================================================
# Image Preprocessing
# ============================================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(IMAGE_SIZE)

    image = np.array(image, dtype=np.float32)

    image = image / 255.0

    image = np.expand_dims(image, axis=0)

    return image

# ============================================================
# Prediction Function
# ============================================================

def predict_image(image):

    processed_image = preprocess_image(image)

    prediction = model.predict(processed_image, verbose=0)

    probability = prediction[0][0]

    if probability >= 0.5:

        label = "REAL"

        confidence = probability

    else:

        label = "FAKE"

        confidence = 1 - probability

    return label, confidence

# ============================================================
# Sidebar
# ============================================================

st.sidebar.title("🧠 Deepfake Detection")

st.sidebar.markdown("---")

st.sidebar.subheader("📌 Model Information")

st.sidebar.write("✅ Architecture : MobileNetV2")

st.sidebar.write("✅ Image Size : 224 × 224")

st.sidebar.write("✅ Classes : REAL / FAKE")

st.sidebar.write("✅ Framework : TensorFlow")

st.sidebar.write("✅ Interface : Streamlit")

st.sidebar.markdown("---")

st.sidebar.subheader("📊 Model Performance")

st.sidebar.metric("Accuracy", "99.10%")

st.sidebar.metric("Dataset", "5,557 Images")

st.sidebar.metric("Classes", "2")

st.sidebar.markdown("---")

st.sidebar.info(
"""
Upload a facial image and click **Predict**.

The model will classify the uploaded image as:

✅ REAL

❌ FAKE
"""
)

# ============================================================
# Main Title
# ============================================================

st.title("🧠 Deepfake Detection using Deep Learning")

st.write(
"""
This application uses a **MobileNetV2 Transfer Learning Model**
to detect whether an uploaded facial image is **REAL** or **FAKE**.
"""
)

st.markdown("---")

# ============================================================
# Upload Image
# ============================================================

uploaded_file = st.file_uploader(

    "📤 Upload a Face Image",

    type=["jpg", "jpeg", "png"]

)

# ============================================================
# Prediction
# ============================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(

        image,

        caption="🖼 Uploaded Image",

        width=350

    )

    st.write("")

    if st.button("🔍 Predict"):

        with st.spinner("🧠 Analyzing Image..."):

            label, confidence = predict_image(image)

        st.balloons()

        st.markdown("---")

        if label == "REAL":

            st.success("✅ Prediction : REAL")

        else:

            st.error("❌ Prediction : FAKE")

        st.metric(

            "🎯 Confidence Score",

            f"{confidence*100:.2f}%"

        )

        st.progress(float(confidence))

        st.markdown("---")

        st.subheader("📋 Prediction Summary")

        col1, col2 = st.columns(2)

        with col1:

            st.write("**Prediction**")

            st.write(label)

            st.write("**Model**")

            st.write("MobileNetV2")

        with col2:

            st.write("**Confidence**")

            st.write(f"{confidence*100:.2f}%")

            st.write("**Framework**")

            st.write("TensorFlow")

# ============================================================
# About Project
# ============================================================

st.markdown("---")

st.subheader("ℹ️ About Project")

st.write("""
This project uses **Transfer Learning (MobileNetV2)** for
Deepfake Detection.

### Features

- Face Image Classification
- Transfer Learning
- TensorFlow Deep Learning Model
- Streamlit Web Application
- MobileNetV2 Architecture

The uploaded facial image is resized to **224 × 224**,
normalized, and passed through the trained model to classify
whether it is **REAL** or **FAKE**.
""")

# ============================================================
# Footer
# ============================================================

st.markdown("---")

st.markdown(
"""
<div class="footer">

<b>Developed by Thaheer</b><br><br>

Deepfake Detection using Deep Learning<br>

GUVI Final Project<br><br>

Powered by TensorFlow • MobileNetV2 • Streamlit

</div>
""",
unsafe_allow_html=True
)