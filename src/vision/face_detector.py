"""
Face Detector Module

Detects faces in video frames using MediaPipe Face Mesh.
Provides 468 facial landmarks for detailed analysis.
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, List, Tuple
from dataclasses import dataclass

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.constants import FaceLandmarks
from core.utils import default_logger as logger


@dataclass
class FaceDetectionResult:
    """Result from face detection"""
    face_found: bool
    landmarks: Optional[np.ndarray] = None
    face_bbox: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)
    confidence: float = 0.0


class FaceDetector:
    """
    Face detection using MediaPipe Face Mesh
    
    Detects faces and extracts 468 facial landmarks for detailed analysis.
    """
    
    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_faces: int = 1,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5
    ):
        """
        Initialize face detector
        
        Args:
            static_image_mode: Whether to treat input as static images
            max_num_faces: Maximum number of faces to detect
            refine_landmarks: Whether to refine landmarks around eyes and lips
            min_detection_confidence: Minimum confidence for detection
            min_tracking_confidence: Minimum confidence for tracking
        """
        # Use old MediaPipe API (more reliable)
        try:
            self.mp_face_mesh = mp.solutions.face_mesh
            self.mp_drawing = mp.solutions.drawing_utils
            self.mp_drawing_styles = mp.solutions.drawing_styles
            
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=static_image_mode,
                max_num_faces=max_num_faces,
                refine_landmarks=refine_landmarks,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
            
            logger.info("Face detector initialized (MediaPipe Face Mesh)")
            
        except AttributeError as e:
            logger.error(f"MediaPipe not properly configured: {e}")
            logger.error("Try: python -m pip install mediapipe==0.10.32")
            raise
        
        self.min_detection_confidence = min_detection_confidence
        
        logger.info("✅ Face detector initialized (MediaPipe Face Mesh)")
    
    def detect(self, frame: np.ndarray) -> FaceDetectionResult:
        """
        Detect face in frame
        
        Args:
            frame: Input frame (BGR format)
        
        Returns:
            FaceDetectionResult with landmarks and bounding box
        """
        if frame is None or frame.size == 0:
            return FaceDetectionResult(face_found=False)
        
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return FaceDetectionResult(face_found=False)
        
        # Get first face (we only track one driver)
        face_landmarks = results.multi_face_landmarks[0]
        
        # Convert landmarks to numpy array
        h, w = frame.shape[:2]
        landmarks = []
        
        for landmark in face_landmarks.landmark:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            z = landmark.z
            landmarks.append([x, y, z])
        
        landmarks = np.array(landmarks)
        
        # Calculate bounding box
        x_coords = landmarks[:, 0]
        y_coords = landmarks[:, 1]
        
        x_min, x_max = int(np.min(x_coords)), int(np.max(x_coords))
        y_min, y_max = int(np.min(y_coords)), int(np.max(y_coords))
        
        bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
        
        return FaceDetectionResult(
            face_found=True,
            landmarks=landmarks,
            face_bbox=bbox,
            confidence=1.0  # MediaPipe doesn't provide confidence scores
        )
    
    def get_landmark_points(
        self,
        landmarks: np.ndarray,
        indices: List[int]
    ) -> np.ndarray:
        """
        Get specific landmark points by indices
        
        Args:
            landmarks: All facial landmarks
            indices: List of landmark indices to extract
        
        Returns:
            Array of selected landmark points
        """
        return landmarks[indices]
    
    def get_eye_landmarks(self, landmarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get left and right eye landmarks
        
        Args:
            landmarks: All facial landmarks
        
        Returns:
            Tuple of (left_eye_points, right_eye_points)
        """
        left_eye = self.get_landmark_points(landmarks, FaceLandmarks.LEFT_EYE)
        right_eye = self.get_landmark_points(landmarks, FaceLandmarks.RIGHT_EYE)
        
        return left_eye, right_eye
    
    def get_mouth_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Get mouth landmarks
        
        Args:
            landmarks: All facial landmarks
        
        Returns:
            Mouth landmark points
        """
        return self.get_landmark_points(landmarks, FaceLandmarks.MOUTH_OUTER)
    
    def draw_landmarks(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        draw_connections: bool = True
    ) -> np.ndarray:
        """
        Draw facial landmarks on frame
        
        Args:
            frame: Input frame
            landmarks: Facial landmarks
            draw_connections: Whether to draw connections between landmarks
        
        Returns:
            Frame with landmarks drawn
        """
        # Draw landmark points
        for point in landmarks:
            x, y = int(point[0]), int(point[1])
            cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)
        
        return frame
    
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
        
        return frame
    
    def __del__(self):
        """Cleanup resources"""
        try:
            if hasattr(self, 'face_mesh') and self.face_mesh is not None:
                self.face_mesh.close()
        except:
            pass  # Ignore cleanup errors


# Convenience function
def detect_face(frame: np.ndarray) -> FaceDetectionResult:
    """
    Convenience function to detect face in a single frame
    
    Args:
        frame: Input frame
    
    Returns:
        FaceDetectionResult
    """
    detector = FaceDetector()
    result = detector.detect(frame)
    del detector
    return result
