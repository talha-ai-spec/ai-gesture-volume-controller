"""
Real-Time Gesture Volume Controller (Full-Screen Hand Detection)
----------------------------------------------------------------
Captures video feed from local webcam, dynamically detects hand position 
anywhere on screen using MediaPipe Tasks (or OpenCV contours fallback), 
crops hand Region of Interest (ROI), predicts hand gesture using trained 
CNN model (pro_hagrid_model.h5), and adjusts Windows system master volume dynamically via PyCAW.

Author: Talha Adnan (https://github.com/talha-ai-spec)
"""

import os
import urllib.request
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# Import MediaPipe Tasks API (Compatible with MediaPipe 0.10.x & 1.0+ on Python 3.13)
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "pro_hagrid_model.h5"
LANDMARKER_PATH = "hand_landmarker.task"
LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

# Volume level map (Class Index -> Volume Scalar 0.0 to 1.0)
VOLUME_MAP = {
    0: 0.0,   # Mute
    1: 0.20,  # 20%
    2: 0.40,  # 40%
    3: 0.60,  # 60%
    4: 0.80,  # 80%
    5: 1.00   # 100%
}

def ensure_landmarker_model():
    """Downloads hand_landmarker.task if not present."""
    if not os.path.exists(LANDMARKER_PATH):
        print(f"Downloading MediaPipe Hand Landmarker model to '{LANDMARKER_PATH}'...")
        try:
            urllib.request.urlretrieve(LANDMARKER_URL, LANDMARKER_PATH)
            print("Download complete.")
        except Exception as e:
            print(f"Failed to download landmarker model: {e}")
            return False
    return True

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found in current directory.")
        return

    print("Loading Gesture Recognition Model...")
    model = load_model(MODEL_PATH)

    print("Connecting to Windows Audio Interface (PyCAW)...")
    devices = AudioUtilities.GetSpeakers()
    volume = devices.EndpointVolume

    use_mediapipe = ensure_landmarker_model()
    detector = None

    if use_mediapipe:
        try:
            base_options = python.BaseOptions(model_asset_path=LANDMARKER_PATH)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=1,
                min_hand_detection_confidence=0.5
            )
            detector = vision.HandLandmarker.create_from_options(options)
            print("MediaPipe Hand Detector initialized.")
        except Exception as e:
            print(f"Warning: Could not initialize MediaPipe detector ({e}). Falling back to OpenCV contour detection.")
            use_mediapipe = False

    print("Starting Webcam Stream... Press 'q' to exit.")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break

        # Flip horizontally for natural mirror feel
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        hand_found = False
        x1, y1, x2, y2 = 0, 0, 0, 0

        if use_mediapipe and detector is not None:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = detector.detect(mp_image)

            if detection_result.hand_landmarks:
                hand_landmarks = detection_result.hand_landmarks[0]
                x_coords = [int(lm.x * w) for lm in hand_landmarks]
                y_coords = [int(lm.y * h) for lm in hand_landmarks]

                # Draw landmark points
                for x_pt, y_pt in zip(x_coords, y_coords):
                    cv2.circle(frame, (x_pt, y_pt), 3, (0, 255, 255), -1)

                padding = 35
                x1 = max(0, min(x_coords) - padding)
                y1 = max(0, min(y_coords) - padding)
                x2 = min(w, max(x_coords) + padding)
                y2 = min(h, max(y_coords) + padding)
                hand_found = True

        # Fallback to OpenCV YCrCb skin contour detection if MediaPipe failed or disabled
        if not hand_found:
            ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.erode(mask, kernel, iterations=2)
            mask = cv2.dilate(mask, kernel, iterations=2)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                if cv2.contourArea(largest_contour) > 4000:
                    bx, by, bw, bh = cv2.boundingRect(largest_contour)
                    padding = 20
                    x1 = max(0, bx - padding)
                    y1 = max(0, by - padding)
                    x2 = min(w, bx + bw + padding)
                    y2 = min(h, by + bh + padding)
                    hand_found = True

        status_text = "No Hand Detected"
        color = (0, 165, 255)
        confidence = 0.0

        if hand_found and (x2 > x1) and (y2 > y1):
            # Draw bounding box around detected hand
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, "Tracking Hand", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # Crop dynamic ROI for gesture evaluation
            roi = frame[y1:y2, x1:x2]
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            roi_resized = cv2.resize(roi_gray, (64, 64))

            # Format input tensor: (1, 64, 64, 1) normalized [0, 1]
            input_tensor = np.expand_dims(roi_resized, axis=-1)
            input_tensor = np.expand_dims(input_tensor, axis=0) / 255.0

            # Predict gesture
            prediction = model.predict(input_tensor, verbose=0)
            predicted_class = np.argmax(prediction)
            confidence = np.max(prediction) * 100.0

            # Apply volume change if confidence exceeds threshold
            if confidence >= 50.0:
                target_volume = VOLUME_MAP[predicted_class]
                volume.SetMasterVolumeLevelScalar(target_volume, None)
                status_text = f"Fingers: {predicted_class} | Vol: {int(target_volume * 100)}%"
                color = (0, 255, 0)
            else:
                status_text = "Detecting Gesture..."
                color = (0, 165, 255)

        # Draw UI Status Overlay
        cv2.putText(frame, status_text, (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(frame, f"Confidence: {confidence:.1f}%", (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Display window
        cv2.imshow("AI Real-Time Gesture Volume Controller", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    if detector is not None:
        detector.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Application closed successfully.")

if __name__ == "__main__":
    main()