# Genu Valgum Detection Using MediaPipe and Machine Learning
## Live Demo

[Click here to try Genu Valgum Detection]([YOUR_STREAMLIT_URL](https://genu-valgum-detection-7kugfhjsa2k9jzqwkcazzf.streamlit.app/))
## Overview
This project focuses on detecting Genu Valgum (Knock Knees) using computer vision and machine learning techniques.

The system uses MediaPipe Pose to extract human body landmarks, calculates geometric features related to knee alignment, and employs a Random Forest classifier to identify normal and genu valgum alignment patterns.

A Streamlit web application is developed to provide an interactive interface for image upload, pose detection, and prediction.

## Objectives
- Detect knee alignment patterns using computer vision.
- Extract body landmarks using MediaPipe Pose.
- Perform geometric feature extraction.
- Classify knee alignment using a Random Forest model.
- Develop a user-friendly Streamlit application.

## Technologies Used
- Python
- MediaPipe Pose
- OpenCV
- NumPy
- Scikit-learn
- Random Forest Classifier
- Joblib
- Streamlit

## Methodology
1. **Image Acquisition:** Collection of normal and genu valgum images.
2. **Pose Estimation:** Detection of 33 body landmarks using MediaPipe Pose.
3. **Feature Extraction:** Calculation of geometric features related to lower-limb alignment.
4. **Preprocessing:** Standardization of extracted features.
5. **Classification:** Random Forest model for alignment classification.
6. **Visualization:** Display of pose landmarks and prediction results through Streamlit.

## Dataset
- Original images: 72
- Normal alignment: 36 images
- Genu valgum: 36 images
- Augmented images: 720
- Valid pose detections: 167

## Model Performance
- Algorithm: Random Forest Classifier
- Cross-validation accuracy: 63.4%
- Genu valgum recall: 70%

*These are experimental results from model development and do not represent clinical diagnostic accuracy.*

## Application Screenshots

### Homepage
![Homepage](screenshots/01_homepage.png)

### Image Upload
![Image Upload](screenshots/02_image_upload.png)

### Pose Detection
![Pose Detection](screenshots/03_pose_detection.png)

### Prediction Results
![Prediction Results](screenshots/04_prediction.png)

### Development Environment
![VS Code](screenshots/05_code_structure.png)

## Installation and Execution

**1. Clone the repository**

```bash
git clone https://github.com/jdmadhumita/genu-valgum-detection.git
cd genu-valgum-detection
```

**2. Navigate to the project directory**

```bash
cd genu-valgum-detection
```

**3. Create a virtual environment**

```bash
python -m venv .venv
```

**4. Activate the environment (Windows)**

```bash
.venv\Scripts\activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the application**

```bash
streamlit run app.py
```

## Project Structure

```text
genu-valgum-detection/
│
├── app.py
├── knee_valgus_model.pkl
├── knee_valgus_scaler.pkl
├── requirements.txt
├── README.md
│
└── screenshots/
```

## Limitations
- Performance depends on image quality and landmark detection.
- The dataset is relatively small.
- Camera angle, posture, and occlusion can affect predictions.
- This is an experimental academic prototype, not a clinically validated diagnostic system.

## Future Scope
- Expand the dataset.
- Improve classification performance.
- Evaluate using independent test data.
- Explore video-based knee alignment assessment.
- Improve robustness under different imaging conditions.

## Disclaimer
This project is developed for academic and research purposes only. It is not intended to replace professional medical assessment.

## Authors
- Madhu Mita J D
- Imrana Fathima A
- Tarun SK

**Department of Biomedical Engineering**  
**Sona College of Technology**
