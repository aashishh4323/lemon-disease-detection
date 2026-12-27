# 🍋 Lemon Leaf Disease Detection

An AI-powered web application for detecting and classifying lemon leaf diseases using **YOLOv26n** and **ConvNextv2**.

## Overview

This project combines object detection and image classification to identify diseases in lemon leaves.

* **YOLOv26n**: Detects disease regions and generates bounding boxes.
* **ConvNextv2**: Classifies the detected disease.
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
│   │   ├── ConvNextv2
│   │   └── yolov26n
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
3. YOLOv26n disease localization
4. ConvNextv2 disease classification
5. Confidence score generation
6. Results displayed on dashboard

---

## Model Architecture

```text
Input Image
      │
      ▼
YOLOv26n Detection
      │
      ▼
Disease Region
      │
      ▼
ConvNextv2 Classification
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
Link of the Dataset Which has been used to train the model 

https://universe.roboflow.com/yolo-sfvlm/lemon-leaf-vfjna/dataset/9/download/yolo26
## Author

Ashish Kumar

B.Tech Student | AI/ML Developer
