
# ValgusAI – Genu Valgum Detection Using Computer Vision and Machine Learning

## Overview
ValgusAI is a computer vision-based academic prototype designed to assess knee alignment and identify potential genu valgum using pose estimation and biomechanical analysis.

The application uses MediaPipe Pose to extract body landmarks and calculates biomechanical parameters to assess knee alignment.

## Features
- Webcam-based image capture
- Image upload and analysis
- Pose estimation using MediaPipe
- Detection of hip, knee and ankle landmarks
- Tibiofemoral angle calculation
- Knee lateral deviation analysis
- Inter-knee-to-ankle ratio calculation
- Rule-based severity classification
- Machine learning model integration
- Visualisation of detected landmarks and assessment results

## Methodology
1. Image acquisition through webcam or image upload.
2. Pose landmark extraction using MediaPipe Pose.
3. Biomechanical feature calculation.
4. Rule-based assessment of knee alignment.
5. Random Forest model integration for prediction confidence when the trained model is available.
6. Display of assessment results through a Streamlit interface.

## Technologies Used
- Python
- Streamlit
- MediaPipe Pose
- OpenCV
- NumPy
- Scikit-learn
- Joblib
- Pillow

## Project Structure
- `app.py` – Main Streamlit application
- `knee_valgus_model.pkl` – Trained machine learning model
- `knee_valgus_scaler.pkl` – Feature scaler
- `requirements.txt` – Required dependencies

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Disclaimer
This project is an academic screening prototype and is not intended to replace professional clinical assessment or diagnosis.
