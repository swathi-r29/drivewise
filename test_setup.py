import cv2
import mediapipe as mp
import streamlit
import numpy as np

print("✅ OpenCV:", cv2.__version__)
print("✅ MediaPipe:", mp.__version__)
print("✅ Streamlit installed")
print("✅ NumPy:", np.__version__)

# Test webcam
cap = cv2.VideoCapture(0)
if cap.isOpened():
    print("✅ Webcam working!")
    cap.release()
else:
    print("❌ Webcam not found")

print("\n🎉 ALL READY!")