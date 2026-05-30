<div align="center">

# 🔬 Explainable Skin Lesion Segmentation

### Research Prototype for Medical Image Segmentation & Explainable AI

Deep learning framework for automated skin lesion segmentation using an MSRF-inspired architecture, uncertainty estimation, and explainability-driven analysis.

<br>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![MIT License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

</div>

---

<p align="center">
  <img src="screenshots/1.png" alt="Skin Lesion Segmentation Dashboard" width="100%">
</p>

---

## 📖 Overview

Skin lesion segmentation is a critical component of computer-aided dermatological analysis, enabling accurate lesion localization and supporting downstream clinical assessment.

This project presents an explainable deep learning framework that combines image enhancement, lesion segmentation, uncertainty estimation, boundary analysis, and visual interpretability into a unified workflow.

Built on an MSRF-inspired segmentation architecture, the system focuses not only on segmentation performance but also on transparency and trustworthiness through explainable AI techniques.

This repository showcases the inference and explainability system developed as part of a larger medical imaging research project.

---

## ✨ Key Features

### 🧠 Segmentation Engine

- Automated Skin Lesion Segmentation
- MSRF-Inspired CNN Architecture
- Edge-Aware Prediction Pipeline
- High-Resolution Segmentation Masks

### 🔍 Explainable AI

- Grad-CAM Visualization
- Grad-CAM++ Analysis
- Confidence Overlay Maps
- Error-Aware Explainability

### 📊 Reliability Analysis

- Monte Carlo Dropout
- Uncertainty Estimation
- Pixel-Wise Probability Inspection
- Boundary Confidence Analysis

### 🌐 Interactive Dashboard

- Streamlit Interface
- Adjustable Segmentation Threshold
- Real-Time Visual Feedback
- Research-Oriented Workflow

---

## 📈 Results

| Metric | Score |
|----------|----------|
| Dice Score | 0.8622 |
| IoU | 0.7640 |
| Precision | 0.8927 |
| Recall | 0.8438 |
| Best Validation Dice | 0.8657 |
| Inference Time | 11.50 ms |

---

## 🏗 Pipeline

```text
Dermoscopic Image
        │
        ▼
Image Enhancement
        │
        ▼
MSRF-Inspired CNN
        │
        ▼
Segmentation Mask
        │
        ├── Confidence Analysis
        ├── Uncertainty Estimation
        ├── Grad-CAM
        ├── Grad-CAM++
        └── Boundary Analysis
```

---

## 📸 Screenshots

### Segmentation Dashboard

![Dashboard](screenshots/1.png)

### Pixel-Wise Probability Inspection

![Probability](screenshots/2.png)

### Explainability Analysis

![Explainability](screenshots/3.png)

### Uncertainty & Boundary Analysis

![Boundary](screenshots/4.png)

---

## 🛠 Tech Stack

### Deep Learning

- TensorFlow
- Keras

### Computer Vision

- OpenCV
- NumPy

### Interface

- Streamlit

### Explainability

- Grad-CAM
- Grad-CAM++
- Monte Carlo Dropout

---

## 🚀 Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

---

## 🎓 Learning Outcomes

- Medical Image Segmentation
- Explainable AI (XAI)
- Deep Learning for Healthcare
- CNN Architecture Design
- Uncertainty Quantification
- Computer Vision Research

---

## 🔮 Future Work

- Transformer-Based Segmentation Models
- Advanced Uncertainty Estimation
- Multi-Class Lesion Analysis
- Cross-Dataset Validation
- Clinical Decision Support Systems

---

## 📄 License

This project is licensed under the MIT License.

See the LICENSE file for details.