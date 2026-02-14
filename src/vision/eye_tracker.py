"""
Eye Tracker Module

Tracks eyes and calculates Eye Aspect Ratio (EAR) for drowsiness detection.
EAR < 0.25 for extended period indicates drowsiness.
"""

import cv2
import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass
from collections import deque

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.constants import FaceLandmarks
from core.utils import default_logger as logger


@dataclass
class EyeTrackingResult:
    """Result from eye tracking"""
    left_ear: float
    right_ear: float
    avg_ear: float
    eyes_closed: bool
    consecutive_frames_closed: int


class EyeTracker:
    """
    Eye tracking and drowsiness detection using Eye Aspect Ratio (EAR)
    
    EAR formula:
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    
    Where p1-p6 are the 6 eye landmarks (3 vertical, 2 horizontal)
    """
    
    def __init__(
        self,
        ear_threshold: float = Config.EAR_THRESHOLD,
        consecutive_frames: int = Config.EAR_CONSEC_FRAMES
    ):
        """
        Initialize eye tracker
        
        Args:
            ear_threshold: EAR threshold below which eyes are considered closed
            consecutive_frames: Number of consecutive frames for drowsiness alert
        """
        self.ear_threshold = ear_threshold
        self.consecutive_frames = consecutive_frames
        
        # Track consecutive frames with closed eyes
        self.closed_frames_count = 0
        
        # History for smoothing
        self.ear_history = deque(maxlen=10)
        
        logger.info(f"✅ Eye tracker initialized (EAR threshold: {ear_threshold})")
    
    def calculate_ear(self, eye_landmarks: np.ndarray) -> float:
        """
        Calculate Eye Aspect Ratio for one eye
        
        Args:
            eye_landmarks: 6 landmark points for one eye [(x,y,z), ...]
        
        Returns:
            Eye Aspect Ratio (0.0 - 1.0, typically 0.2-0.4)
        """
        if len(eye_landmarks) != 6:
            return 0.0
        
        # Vertical distances
        v1 = np.linalg.norm(eye_landmarks[1][:2] - eye_landmarks[5][:2])
        v2 = np.linalg.norm(eye_landmarks[2][:2] - eye_landmarks[4][:2])
        
        # Horizontal distance
        h = np.linalg.norm(eye_landmarks[0][:2] - eye_landmarks[3][:2])
        
        # Calculate EAR
        if h == 0:
            return 0.0
        
        ear = (v1 + v2) / (2.0 * h)
        
        return ear
    
    def track(
        self,
        left_eye_landmarks: np.ndarray,
        right_eye_landmarks: np.ndarray
    ) -> EyeTrackingResult:
        """
        Track both eyes and detect drowsiness
        
        Args:
            left_eye_landmarks: Left eye landmark points
            right_eye_landmarks: Right eye landmark points
        
        Returns:
            EyeTrackingResult with EAR values and drowsiness status
        """
        # Calculate EAR for each eye
        left_ear = self.calculate_ear(left_eye_landmarks)
        right_ear = self.calculate_ear(right_eye_landmarks)
        
        # Average EAR
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Add to history for smoothing
        self.ear_history.append(avg_ear)
        smoothed_ear = np.mean(self.ear_history)
        
        # Check if eyes are closed
        eyes_closed = smoothed_ear < self.ear_threshold
        
        # Update consecutive frames counter
        if eyes_closed:
            self.closed_frames_count += 1
        else:
            self.closed_frames_count = 0
        
        return EyeTrackingResult(
            left_ear=left_ear,
            right_ear=right_ear,
            avg_ear=smoothed_ear,
            eyes_closed=eyes_closed,
            consecutive_frames_closed=self.closed_frames_count
        )
    
    def is_drowsy(self, result: EyeTrackingResult) -> bool:
        """
        Determine if driver is drowsy based on eye tracking
        
        Args:
            result: EyeTrackingResult from track()
        
        Returns:
            True if drowsy, False otherwise
        """
        return result.consecutive_frames_closed >= self.consecutive_frames
    
    def draw_eyes(
        self,
        frame: np.ndarray,
        left_eye: np.ndarray,
        right_eye: np.ndarray,
        result: EyeTrackingResult
    ) -> np.ndarray:
        """
        Draw eye landmarks and EAR values on frame
        
        Args:
            frame: Input frame
            left_eye: Left eye landmarks
            right_eye: Right eye landmarks
            result: EyeTrackingResult
        
        Returns:
            Frame with eye visualization
        """
        # Draw eye contours
        for eye in [left_eye, right_eye]:
            points = eye[:, :2].astype(np.int32)
            cv2.polylines(frame, [points], True, (0, 255, 0), 1)
        
        # Draw EAR values
        color = (0, 0, 255) if result.eyes_closed else (0, 255, 0)
        
        cv2.putText(
            frame,
            f"EAR: {result.avg_ear:.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )
        
        if result.eyes_closed:
            cv2.putText(
                frame,
                f"Eyes Closed: {result.consecutive_frames_closed} frames",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )
        
        return frame
    
    def reset(self):
        """Reset tracking state"""
        self.closed_frames_count = 0
        self.ear_history.clear()


# Convenience function
def calculate_eye_aspect_ratio(eye_landmarks: np.ndarray) -> float:
    """
    Calculate EAR for a single eye
    
    Args:
        eye_landmarks: 6 landmark points
    
    Returns:
        Eye Aspect Ratio
    """
    tracker = EyeTracker()
    return tracker.calculate_ear(eye_landmarks)
