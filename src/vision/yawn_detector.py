"""
Yawn Detector Module

Detects yawning using Mouth Aspect Ratio (MAR).
MAR > 0.6 indicates mouth is open (yawning).
"""

import cv2
import numpy as np
from typing import Tuple
from dataclasses import dataclass
from collections import deque

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.utils import default_logger as logger


@dataclass
class YawnDetectionResult:
    """Result from yawn detection"""
    mar: float
    mouth_open: bool
    yawning: bool
    consecutive_frames_yawning: int


class YawnDetector:
    """
    Yawn detection using Mouth Aspect Ratio (MAR)
    
    MAR formula:
    MAR = (||p2-p8|| + ||p3-p7|| + ||p4-p6||) / (2 * ||p1-p5||)
    
    Where p1-p8 are mouth landmarks
    """
    
    def __init__(
        self,
        mar_threshold: float = Config.MAR_THRESHOLD,
        consecutive_frames: int = Config.MAR_CONSEC_FRAMES
    ):
        """
        Initialize yawn detector
        
        Args:
            mar_threshold: MAR threshold above which mouth is considered open
            consecutive_frames: Number of consecutive frames to confirm yawn
        """
        self.mar_threshold = mar_threshold
        self.consecutive_frames = consecutive_frames
        
        # Track consecutive frames with open mouth
        self.open_frames_count = 0
        
        # History for smoothing
        self.mar_history = deque(maxlen=10)
        
        # Yawn counter
        self.total_yawns = 0
        
        logger.info(f"✅ Yawn detector initialized (MAR threshold: {mar_threshold})")
    
    def calculate_mar(self, mouth_landmarks: np.ndarray) -> float:
        """
        Calculate Mouth Aspect Ratio
        
        Args:
            mouth_landmarks: Mouth landmark points
        
        Returns:
            Mouth Aspect Ratio (0.0 - 1.0+)
        """
        if len(mouth_landmarks) < 8:
            return 0.0
        
        # Use first 8 points for MAR calculation
        points = mouth_landmarks[:8]
        
        # Vertical distances (3 measurements)
        v1 = np.linalg.norm(points[1][:2] - points[7][:2])
        v2 = np.linalg.norm(points[2][:2] - points[6][:2])
        v3 = np.linalg.norm(points[3][:2] - points[5][:2])
        
        # Horizontal distance
        h = np.linalg.norm(points[0][:2] - points[4][:2])
        
        # Calculate MAR
        if h == 0:
            return 0.0
        
        mar = (v1 + v2 + v3) / (2.0 * h)
        
        return mar
    
    def detect(self, mouth_landmarks: np.ndarray) -> YawnDetectionResult:
        """
        Detect yawning
        
        Args:
            mouth_landmarks: Mouth landmark points
        
        Returns:
            YawnDetectionResult with MAR and yawning status
        """
        # Calculate MAR
        mar = self.calculate_mar(mouth_landmarks)
        
        # Add to history for smoothing
        self.mar_history.append(mar)
        smoothed_mar = np.mean(self.mar_history)
        
        # Check if mouth is open
        mouth_open = smoothed_mar > self.mar_threshold
        
        # Update consecutive frames counter
        if mouth_open:
            self.open_frames_count += 1
        else:
            # If mouth was open and now closed, count as yawn
            if self.open_frames_count >= self.consecutive_frames:
                self.total_yawns += 1
            self.open_frames_count = 0
        
        # Determine if currently yawning
        yawning = self.open_frames_count >= self.consecutive_frames
        
        return YawnDetectionResult(
            mar=smoothed_mar,
            mouth_open=mouth_open,
            yawning=yawning,
            consecutive_frames_yawning=self.open_frames_count
        )
    
    def draw_mouth(
        self,
        frame: np.ndarray,
        mouth_landmarks: np.ndarray,
        result: YawnDetectionResult
    ) -> np.ndarray:
        """
        Draw mouth landmarks and MAR values on frame
        
        Args:
            frame: Input frame
            mouth_landmarks: Mouth landmarks
            result: YawnDetectionResult
        
        Returns:
            Frame with mouth visualization
        """
        # Draw mouth contour
        points = mouth_landmarks[:, :2].astype(np.int32)
        cv2.polylines(frame, [points], True, (0, 255, 255), 1)
        
        # Draw MAR value
        color = (0, 0, 255) if result.yawning else (0, 255, 0)
        
        cv2.putText(
            frame,
            f"MAR: {result.mar:.2f}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )
        
        if result.yawning:
            cv2.putText(
                frame,
                "YAWNING DETECTED!",
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )
        
        # Display total yawns
        cv2.putText(
            frame,
            f"Total Yawns: {self.total_yawns}",
            (10, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )
        
        return frame
    
    def reset(self):
        """Reset detection state"""
        self.open_frames_count = 0
        self.mar_history.clear()
        self.total_yawns = 0
    
    def get_yawn_count(self) -> int:
        """Get total number of yawns detected"""
        return self.total_yawns


# Convenience function
def calculate_mouth_aspect_ratio(mouth_landmarks: np.ndarray) -> float:
    """
    Calculate MAR for mouth landmarks
    
    Args:
        mouth_landmarks: Mouth landmark points
    
    Returns:
        Mouth Aspect Ratio
    """
    detector = YawnDetector()
    return detector.calculate_mar(mouth_landmarks)
