# AI Real-Time Hand Gesture Volume Controller 🖐️🔊

An end-to-end Computer Vision and Deep Learning system that controls Windows system master volume in real-time using hand gestures. Powered by a custom **CNN model** trained on the **HaGRID dataset** combined with **Google MediaPipe Hand Landmarker** for full-screen dynamic hand tracking and **PyCAW** for Windows audio integration.

Developed by **[Talha Adnan](https://github.com/talha-ai-spec)**.

---

## ✨ Features

- 🎯 **Full-Screen Dynamic Hand Tracking**: Automatically detects and tracks your hand anywhere on screen using MediaPipe Tasks (with OpenCV skin-contour fallback).
- 🧠 **Custom Deep CNN Model**: High-accuracy CNN trained on the HaGRID dataset for 6 volume levels (Mute to 100%).
- 🔊 **Windows Audio Integration**: Dynamically adjusts system master volume via PyCAW based on predicted gesture confidence.
- 📊 **Real-Time Visual Overlay**: Displays bounding box tracking, gesture classification, volume percentage, and prediction confidence on the webcam feed.

---

## 🎛️ Volume Gesture Mapping

| Class Index | Gesture Description | Volume Action |
| :---: | :---: | :---: |
| **0** | `fist` | 🔇 **Mute (0%)** |
| **1** | `one` (1 Finger) | 🔊 **20% Volume** |
| **2** | `peace` / `two_up` (2 Fingers) | 🔊 **40% Volume** |
| **3** | `three` / `three2` (3 Fingers) | 🔊 **60% Volume** |
| **4** | `four` (4 Fingers) | 🔊 **80% Volume** |
| **5** | `palm` (Open Hand) | 🔊 **Max (100%)** |

---

## 📁 Repository Structure

```
.
├── live_controller.py             # Real-Time Webcam Application (MediaPipe + PyCAW + CNN)
├── Computer_Vision_Project.ipynb  # Jupyter Notebook for Model Training & Evaluation
├── pro_hagrid_model.h5            # Pre-trained Keras CNN Model (HaGRID Dataset)
├── hand_landmarker.task           # MediaPipe Hand Landmarker Task Model
├── .gitignore                     # Git ignore rules
└── README.md                      # Project Documentation
```

---

## 🚀 Getting Started

### 1. **Prerequisites**
- Windows OS (for PyCAW master audio control)
- Python 3.9+
- Webcam

### 2. **Installation**
Clone the repository and install required dependencies:
```bash
git clone https://github.com/talha-ai-spec/ai-gesture-volume-controller.git
cd ai-gesture-volume-controller
pip install opencv-python mediapipe pycaw comtypes tensorflow numpy matplotlib seaborn scikit-learn
```

### 3. **Run Real-Time Volume Controller**
Execute the live webcam controller:
```bash
python live_controller.py
```
- Show your hand in front of the webcam to adjust volume dynamically.
- Press **`q`** to quit the application.

---

## 👤 Author
**Talha Adnan**
- **GitHub**: [@talha-ai-spec](https://github.com/talha-ai-spec)
- **Role**: AI/ML Engineer & AI Automation Specialist
