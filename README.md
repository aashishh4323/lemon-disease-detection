# 🍋 Lemon Leaf Disease Detection

An AI-powered web application for detecting and classifying lemon leaf diseases using **YOLOv10** and **DenseNet121**.

## Overview

This project combines object detection and image classification to identify diseases in lemon leaves.

* **YOLOv10**: Detects disease regions and generates bounding boxes.
* **DenseNet121**: Classifies the detected disease.
* **FastAPI**: Backend API service.
* **React.js**: Modern frontend dashboard.

---

## Features

* Upload lemon leaf images
* Real-time disease detection
* Bounding box visualization
* Disease classification
* Confidence score reporting
* Inference time monitoring
* Modern responsive dashboard

---

## Tech Stack

### Frontend

* React.js
* Vite
* CSS

### Backend

* FastAPI
* Pytorch / ConvNextv2
* Ultralytics YOLOv26
* OpenCV
* NumPy

---

## Project Structure

```text
project/
│
├── frontend/
├── backend/
│   ├── models/
│   │   ├── DenseNet121.keras
│   │   └── best.pt
│   ├── uploads/
│   ├── results/
│   └── main.py
│
├── README.md
└── requirements.txt
```

---

## Workflow

1. Upload image
2. Image preprocessing
3. YOLOv10 disease localization
4. DenseNet121 disease classification
5. Confidence score generation
6. Results displayed on dashboard

---

## Model Architecture

```text
Input Image
      │
      ▼
YOLOv10 Detection
      │
      ▼
Disease Region
      │
      ▼
DenseNet121 Classification
      │
      ▼
Prediction + Confidence
      │
      ▼
Results Dashboard
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/aashishh4323/lemon-disease-detection.git
cd lemon-disease-detection
```

### Backend Setup

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

---

## Example Result

* Prediction: Disease Class
* Confidence: 78.42%
* Bounding Box Detection
* Inference Time

---

## Future Improvements

* SHAP Explainability
* Mobile Application
* Cloud Deployment
* Real-Time Camera Detection

---

## Author

Ashish Kumar

B.Tech Student | AI/ML Developer
