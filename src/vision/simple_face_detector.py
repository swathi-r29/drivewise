"""
OpenCV DNN Face Detector

Simple, fast, and reliable face detection using OpenCV's DNN module.
This is a lightweight alternative to MediaPipe that works consistently.
"""

import cv2
import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.utils import default_logger as logger


@dataclass
class SimpleFaceResult:
    """Result from simple face detection"""
    face_found: bool
    face_bbox: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)
    confidence: float = 0.0


class SimpleFaceDetector:
    """
    Simple face detector using OpenCV DNN
    
    Uses a pre-trained Caffe model for fast face detection.
    No landmarks, but very reliable and fast.
    """
    
    def __init__(self, confidence_threshold: float = 0.5):
        """
        Initialize simple face detector
        
        Args:
            confidence_threshold: Minimum confidence for detection
        """
        self.confidence_threshold = confidence_threshold
        
        # Try to load DNN face detector
        try:
            # Use OpenCV's built-in face detector
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            logger.info("Simple face detector initialized (OpenCV Haar Cascade)")
            
        except Exception as e:
            logger.error(f"Failed to load face detector: {e}")
            raise
    
    def detect(self, frame: np.ndarray) -> SimpleFaceResult:
        """
        Detect face in frame
        
        Args:
            frame: Input frame (BGR format)
        
        Returns:
            SimpleFaceResult with bounding box
        """
        if frame is None or frame.size == 0:
            return SimpleFaceResult(face_found=False)
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        if len(faces) == 0:
            return SimpleFaceResult(face_found=False)
        
        # Get largest face (closest to camera)
        largest_face = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = largest_face
        
        return SimpleFaceResult(
            face_found=True,
            face_bbox=(int(x), int(y), int(w), int(h)),
            confidence=1.0
        )
    
    def draw_face_box(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        """
        Draw bounding box around face
        
        Args:
            frame: Input frame
            bbox: Bounding box (x, y, w, h)
            color: Box color (BGR)
            thickness: Line thickness
        
        Returns:
            Frame with box drawn
        """
        x, y, w, h = bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
        cv2.putText(
            frame,
            "Face Detected",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )
        return frame


# Test function
if __name__ == "__main__":
    print("Testing Simple Face Detector...")
    
    detector = SimpleFaceDetector()
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("ERROR: Cannot open webcam")
        exit(1)
    
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        result = detector.detect(frame)
        
        if result.face_found:
            frame = detector.draw_face_box(frame, result.face_bbox)
        else:
            cv2.putText(frame, "No face detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow('Simple Face Detector Test', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Test complete!")
