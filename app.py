# ============================================================
# Deepfake Detection using Deep Learning
# Streamlit Web Application
# ============================================================

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
import cv2
from insightface.app import FaceAnalysis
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
# Load InsightFace
# ============================================================

@st.cache_resource
def load_face_analyzer():

    app = FaceAnalysis(
        name="buffalo_l",
        providers=["CPUExecutionProvider"]
    )

    app.prepare(
        ctx_id=-1,
        det_size=(640, 640)
    )

    return app

face_app = load_face_analyzer()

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
# Age & Gender Prediction using InsightFace
# ============================================================

def predict_age_gender(image):

    img = np.array(image)

    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    faces = face_app.get(img)

    if not faces:
        return "Unknown", "Unknown"

    # Choose the largest detected face
    face = max(
        faces,
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
    )

    age = int(face.age)

    gender = "Male" if face.gender == 1 else "Female"

    return age, gender
    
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
to classify facial images as **REAL** or **FAKE**.

Additionally, **InsightFace** is used to estimate the person's
**Age** and **Gender** from the detected face.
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

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
    image,
    caption="🖼 Uploaded Image",
    use_container_width=True
)

    st.write("")

    if st.button("🔍 Predict"):

        with st.spinner("🧠 Detecting Deepfake and Analyzing Face..."):

            # Deepfake Prediction
            label, confidence = predict_image(image)

            # Age & Gender Prediction
            age, gender = predict_age_gender(image)

        st.balloons()

        st.markdown("---")

        # Prediction Result
        if label == "REAL":
            st.success("✅ Prediction : REAL")
        else:
            st.error("❌ Prediction : FAKE")

        # Confidence
        st.metric(
            "🎯 Confidence Score",
            f"{confidence*100:.2f}%"
        )

        st.progress(float(confidence))

        st.markdown("---")

               # ============================================================
        # Prediction Summary
        # ============================================================

        st.subheader("📋 Prediction Summary")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### 🧠 Deepfake Detection")

            st.write(f"**Prediction :** {label}")

            st.write(f"**Confidence :** {confidence*100:.2f}%")

            st.write("**Model :** MobileNetV2")

        with col2:

            st.markdown("### 👤 Face Attributes")

            st.write(f"**Gender :** {gender}")

            st.write(f"**Estimated Age :** {age} Years")

            st.write("**Framework :** TensorFlow")

# ============================================================
# About Project
# ============================================================

st.markdown("---")

st.subheader("ℹ️ About Project")

st.write("""
This project uses **Transfer Learning (MobileNetV2)** for
Deepfake Detection.

### Features

- Deepfake Detection using MobileNetV2
- Transfer Learning
- Face Age Estimation
- Gender Prediction
- Streamlit Web Application
- TensorFlow Deep Learning
- InsightFace Face Analysis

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