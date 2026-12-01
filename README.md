
# Genu Valgum Detection Using Computer Vision and Machine Learning

A computer vision and machine learning-based approach for detecting genu valgum using MediaPipe Pose, OpenCV, and Random Forest classification.

## Overview
This project explores the use of computer vision and machine learning to assess knee alignment from images and video. MediaPipe Pose is used to extract body landmarks, from which biomechanical features are calculated and used for classification.

## Methodology
1. **Pose Estimation:** Extracts 33 body landmarks using MediaPipe Pose.
2. **Feature Extraction:** Calculates biomechanical features, including Q-angle, lateral deviation, and knee alignment ratios.
3. **Classification:** Uses a Random Forest model to classify knee alignment.
4. **Prediction Stabilization:** Applies rolling prediction smoothing for more stable video-based results.

## Technologies Used
- Python
- MediaPipe Pose
- OpenCV
- NumPy
- Scikit-learn
- Joblib
- Streamlit

## Key Features
- Image-based pose landmark detection
- Biomechanical feature extraction
- Q-angle calculation
- Machine learning-based classification
- Real-time video processing

## Project Structure
- `pose_test.py` – Video-based knee alignment detection
- `knee_valgus_model.pkl` – Trained classification model
- `knee_valgus_scaler.pkl` – Feature scaling model
- `requirements.txt` – Python dependencies

## Disclaimer
This is an academic research prototype intended for exploratory knee alignment assessment. It is not a substitute for professional clinical evaluation.
