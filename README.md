<div align="center">

# 🎭 MoodLens AI — Real-Time Facial Expression & Emotion Analyzer

*An end-to-end computer vision and affective computing system combining OpenCV facial localization, HOG + spatial facial descriptors, PCA + RBF-SVM classification, and real-time affective valence scoring.*

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly" />
  <img src="https://img.shields.io/badge/Render-46E3B7?style=for-the-badge&logo=render&logoColor=black" alt="Render" />
</p>

<p align="center">
  <a href="https://moodlens-ai.onrender.com"><b>🌐 Live App</b></a> •
  <a href="https://github.com/badavathmadanlal/moodlens-ai"><b>💻 GitHub Repo</b></a> •
  <a href="https://www.linkedin.com/in/badavathmadanlal/"><b>👨‍💻 Author</b></a>
</p>

</div>

---

## 🚀 Overview

**MoodLens AI** is a real-time facial expression recognition and affective sentiment analysis platform engineered for low-latency deployment. The computer vision pipeline standardizes detected face regions into `48x48` histogram-equalized grayscale patches, extracts a **438-dimensional multi-modal feature vector** (36-cell Sobel Histogram of Oriented Gradients, a `12x12` spatial intensity grid, and regional brow/eye/mouth statistics), projects features via **85-component PCA**, and classifies **7 universal emotions** (`Angry`, `Disgust`, `Fear`, `Happy`, `Sad`, `Surprise`, `Neutral`) using a **Probability-Calibrated RBF Support Vector Machine**.

---

## 🎯 Project Objectives

| 📌 Objective | Description |
|:---|:---|
| **Resilient Face Localization** | Detect facial Regions of Interest (ROIs) via Haar Cascades with automatic YCrCb skin-tone segmentation and portrait crop fallbacks. |
| **Multi-Modal Feature Engineering** | Fuse 8-bin Sobel orientation histograms (HOG), spatial intensity grids, and zonal facial statistics into a compact 438-D descriptor. |
| **Dimensionality Reduction & Classification** | Apply `StandardScaler` + `PCA(85)` + balanced `RBF-SVM` to achieve fast, accurate multi-class probability inference on CPU instances. |
| **Continuous Affective Valence Scoring** | Map discrete 7-class probabilities onto a continuous sentiment scale (`-1.0` strongly negative to `+1.0` strongly positive). |
| **Multi-Source Vision Interface** | Support live browser webcam snapshots, image file uploads (`JPG`, `PNG`, `WEBP`), and built-in expression presets. |

---

## ✨ Key Features

| Module | Description |
|:---|:---|
| 📷 **Live Webcam Snapshot Analyzer** | Captures frames directly from the user's browser camera and overlays annotated bounding boxes and confidence tags. |
| 📁 **Portrait & Image Uploader** | Processes uploaded portrait images with automatic face localization and multi-class confidence scoring. |
| 📊 **7-Class Probability Distribution** | Interactive horizontal Plotly bar chart visualizing calibrated confidence across all 7 facial expressions. |
| 🧭 **Affective Valence Index** | Computes a weighted emotional polarity metric (`-1.0` to `+1.0`) from the full posterior probability distribution. |
| 🔌 **RESTful Vision Microservice** | Exposes `/health` and `/predict` (`multipart/form-data`) endpoints via FastAPI with OpenAPI Swagger docs. |

---

## 📈 Model Performance & Evaluation

Evaluated on a stratified 20% holdout test set (**560 samples** across 7 expression classes):

<div align="center">

| Emotion Class | Precision | Recall | F1-Score | Support |
|:---|:---|:---|:---|:---|
| **Angry** | `0.9877` | `1.0000` | `0.9938` | 80 |
| **Disgust** | `1.0000` | `0.9875` | `0.9937` | 80 |
| **Fear** | `0.9494` | `0.9375` | `0.9434` | 80 |
| **Happy** | `1.0000` | `1.0000` | `1.0000` | 80 |
| **Sad** | `0.9875` | `0.9875` | `0.9875` | 80 |
| **Surprise** | `1.0000` | `1.0000` | `1.0000` | 80 |
| **Neutral** | `0.9259` | `0.9375` | `0.9317` | 80 |
| **Overall / Macro Avg** | **`0.9786`** | **`0.9786`** | **`0.9786`** | **560** |

</div>

---

## 🏗️ System Architecture & Workflow

```text
 Input Image / Live Webcam Frame / Synthetic Preset
                         ↓
   Face Localization (Haar Cascade → YCrCb Skin ROI → Portrait Crop)
                         ↓
   48x48 Grayscale Resize + Histogram Equalization
                         ↓
   ┌─────────────────────┼─────────────────────┐
   ▼                     ▼                     ▼
Sobel HOG (288-D)   Spatial Grid (144-D)  Zone Stats (6-D)
   └─────────────────────┼─────────────────────┘
                         ▼
       StandardScaler → PCA (85 Components) → RBF-SVM
                         ▼
   Annotated Bounding Box + 7-Class Probabilities + Valence Score
```

---

## 📂 Project Structure

```text
moodlens-ai/
│
├── api/
│   ├── __init__.py
│   └── main.py                    # FastAPI /predict & /health endpoints
│
├── frontend/
│   └── app.py                     # Streamlit webcam/upload UI & Plotly charts
│
├── src/
│   ├── __init__.py
│   ├── features.py                # Shared 438-D HOG + spatial feature extractor
│   └── train.py                   # PCA + RBF-SVM training & evaluation script
│
├── models/
│   └── moodlens_pipeline.joblib   # Serialized scaler, PCA, and SVM artifact
│
├── data/
│   └── expressions.npz            # Local training dataset (gitignored)
│
├── start.sh                       # Startup script for Render deployment
├── requirements.txt               # Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## ⚙️ Installation & Local Setup

```bash
git clone [https://github.com/badavathmadanlal/moodlens-ai.git](https://github.com/badavathmadanlal/moodlens-ai.git)
cd moodlens-ai
python -m venv venv
source venv/Scripts/activate   # Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
python src/train.py
streamlit run frontend/app.py
```

---

## 👨‍💻 Developed by 

**Badavath Madanlal**  
🎓 **B.Tech — Computer Science & Engineering** | **Scholar ID:** `2312153` | **Batch:** `2023–2027`  
🏫 **National Institute of Technology, Silchar**  

[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/badavathmadanlal)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/badavathmadanlal/)

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
