# 🧠 Deepfake Detection using Deep Learning

## 📌 Project Overview

This project detects whether a facial image is **REAL** or **FAKE** using a Deep Learning model built with **Transfer Learning (MobileNetV2)**.

The complete pipeline covers:

- Image Download from URLs
- Data Validation
- Image Preprocessing
- Transfer Learning using MobileNetV2
- Model Training
- Model Evaluation
- Real-Time Prediction using Streamlit

An interactive **Streamlit Web Application** allows users to upload a facial image and instantly classify it as **REAL** or **FAKE**, along with a confidence score.

---

## ⭐ Repository Highlights

- ✅ End-to-End Deep Learning Project
- ✅ Transfer Learning using MobileNetV2
- ✅ Image Download & Preprocessing Pipeline
- ✅ Deep Learning Model Training
- ✅ Comprehensive Model Evaluation
- ✅ Streamlit Web Application
- ✅ Professional Documentation
- ✅ Project Report & Presentation Included

---

## 🎯 Business Objective

With the rapid advancement of Artificial Intelligence, deepfake images have become increasingly realistic and pose significant challenges in areas such as cybersecurity, social media, digital forensics, identity verification, and misinformation.

This project aims to:

- Detect manipulated facial images
- Differentiate between REAL and FAKE images
- Demonstrate Transfer Learning for image classification
- Build a deployable Deep Learning application
- Reduce misinformation caused by AI-generated media

---

## 📊 Dataset Information

### Dataset Statistics

| Description | Count |
|------------|-------:|
| Total Dataset Records | **6,557** |
| Successfully Downloaded Images | **5,557** |
| Unavailable Image URLs | **1,000** |

### Dataset Features

- Image ID
- Image URL
- Label (REAL / FAKE)
- Gender
- Age Group

---

## 🧹 Data Preprocessing

The preprocessing pipeline includes:

- Verified downloaded images
- Removed unavailable image URLs
- Converted images to RGB format
- Resized images to **224 × 224**
- Normalized pixel values (0–1)
- Label Encoding
- Train / Validation / Test Split
- Saved processed datasets as NumPy arrays

---

## 🤖 Deep Learning Model

### Transfer Learning

- **MobileNetV2**
- Pre-trained on **ImageNet**

### Custom Classification Layers

- Global Average Pooling Layer
- Dense Layer (128 Units)
- Dropout Layer
- Output Layer (Sigmoid Activation)

---

## 📈 Model Performance

### Test Dataset Results

| Metric | Score |
|--------|-------:|
| Accuracy | **99.10%** |
| Precision | **98.24%** |
| Recall | **100.00%** |
| F1 Score | **99.11%** |

---

### Confusion Matrix

| Actual \ Predicted | FAKE | REAL |
|--------------------|-----:|-----:|
| **FAKE** | **544** | **10** |
| **REAL** | **0** | **558** |

The model correctly classified **1,102 out of 1,112** test images, achieving excellent generalization performance.

---

## 🌐 Streamlit Web Application

The Streamlit application provides an intuitive interface for real-time prediction.

### Features

### 📤 Image Upload

Supports:

- JPG
- JPEG
- PNG

### 🔍 Prediction

Predicts whether the uploaded facial image is:

- ✅ REAL
- ❌ FAKE

### 📊 Confidence Score

Displays:

- Prediction Confidence (%)
- Progress Bar
- Prediction Summary

### 📌 Sidebar Information

Displays:

- Model Architecture
- Dataset Information
- Model Accuracy
- Framework Used
- Project Description

---

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- TensorFlow
- Keras
- MobileNetV2
- Scikit-learn
- Pillow
- Streamlit
- Matplotlib
- Requests
- tqdm

---

## 📂 Project Structure

```text
Deepfake-Detection-Using-Deep-Learning/

├── Data/
│   ├── dataset.csv
│   └── failed_downloads.csv
│
├── Models/
│   └── (Place deepfake_mobilenetv2.keras here)
│
├── Notebooks/
│   ├── 01_Image_Download.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_Model_Building_Training.ipynb
│   └── 04_Model_Evaluation.ipynb
│
├── app.py
├── requirements.txt
├── README.md
├── Deepfake_Detection_Presentation.pptx
├── Deepfake Detection using Deep Learning.pdf
└── .gitignore
```

---

## 🚀 Run the Project

### 1️⃣ Create a Virtual Environment

```bash
python -m venv venv
```

### 2️⃣ Activate the Environment

```bash
venv\Scripts\activate
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run the Streamlit Application

```bash
streamlit run app.py
```

---

## 📸 Streamlit Application

The application enables users to:

- Upload a facial image
- Predict whether the image is REAL or FAKE
- View confidence score
- Obtain instant predictions using the trained MobileNetV2 model

---

## 📊 Project Workflow

1. Image Download
2. Dataset Validation
3. Image Preprocessing
4. Dataset Preparation
5. Transfer Learning using MobileNetV2
6. Model Training
7. Model Evaluation
8. Streamlit Deployment

---

## ⚠️ Important Note

Due to GitHub's file size limitations, some large project files are intentionally excluded from this repository.

The following files are **not included**:

### 📁 Models

- `deepfake_mobilenetv2.keras`

### 📁 Data

- `images/`
- `X_train.npy`
- `X_val.npy`
- `X_test.npy`
- `y_train.npy`
- `y_val.npy`
- `y_test.npy`

These files exceed GitHub's recommended repository size or are generated during preprocessing and model training.

To run this project successfully, place the required files inside their respective folders.

### Models Folder

```
Models/
└── deepfake_mobilenetv2.keras
```

### Data Folder

```
Data/
├── images/
├── X_train.npy
├── X_val.npy
├── X_test.npy
├── y_train.npy
├── y_val.npy
└── y_test.npy
```

The repository includes:

- Complete Jupyter Notebooks
- Data Preprocessing Pipeline
- Model Training Workflow
- Model Evaluation
- Streamlit Web Application
- Project Report
- PowerPoint Presentation
- Complete Source Code

This keeps the repository lightweight while providing everything needed to understand the complete project workflow.

---

## 🔮 Future Improvements

- Video Deepfake Detection
- Face Detection before Classification
- Grad-CAM Visualization
- Multi-Class Deepfake Classification
- REST API Development
- Cloud Deployment using Streamlit Community Cloud

---

## 📄 License

This project was developed for educational and portfolio purposes as part of the **GUVI Data Science Program**.

---

## 👨‍💻 Author

**Thaheer**
