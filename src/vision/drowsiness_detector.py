"""
Drowsiness Detector Module

Combines eye tracking and yawn detection for comprehensive drowsiness monitoring.
Integrates EAR, MAR, and temporal patterns.
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass
from collections import deque

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.constants import DrowsinessState
from core.utils import default_logger as logger

from .eye_tracker import EyeTracker, EyeTrackingResult
from .yawn_detector import YawnDetector, YawnDetectionResult


@dataclass
class DrowsinessResult:
    """Comprehensive drowsiness detection result"""
    state: DrowsinessState
    eye_result: Optional[EyeTrackingResult]
    yawn_result: Optional[YawnDetectionResult]
    drowsiness_score: float  # 0-100
    alert_required: bool


class DrowsinessDetector:
    """
    Comprehensive drowsiness detection combining multiple signals:
    - Eye closure (EAR)
    - Yawning frequency (MAR)
    - Temporal patterns
    """
    
    def __init__(self):
        """Initialize drowsiness detector"""
        self.eye_tracker = EyeTracker()
        self.yawn_detector = YawnDetector()
        
        # Track yawn frequency (yawns per minute)
        self.yawn_timestamps = deque(maxlen=10)
        
        # Drowsiness score history
        self.score_history = deque(maxlen=30)  # 1 second at 30 FPS
        
        logger.info("✅ Drowsiness detector initialized")
    
    def detect(
        self,
        left_eye_landmarks: np.ndarray,
        right_eye_landmarks: np.ndarray,
        mouth_landmarks: np.ndarray,
        timestamp: float
    ) -> DrowsinessResult:
        """
        Detect drowsiness from facial landmarks
        
        Args:
            left_eye_landmarks: Left eye landmarks
            right_eye_landmarks: Right eye landmarks
            mouth_landmarks: Mouth landmarks
            timestamp: Current timestamp
        
        Returns:
            DrowsinessResult with comprehensive analysis
        """
        # Track eyes
        eye_result = self.eye_tracker.track(left_eye_landmarks, right_eye_landmarks)
        
        # Detect yawning
        yawn_result = self.yawn_detector.detect(mouth_landmarks)
        
        # Track yawn timestamps
        if yawn_result.yawning and (
            not self.yawn_timestamps or 
            timestamp - self.yawn_timestamps[-1] > 1.0
        ):
            self.yawn_timestamps.append(timestamp)
        
        # Calculate drowsiness score (0-100)
        score = self._calculate_drowsiness_score(
            eye_result,
            yawn_result,
            timestamp
        )
        
        # Add to history
        self.score_history.append(score)
        
        # Determine drowsiness state
        state = self._determine_state(score, eye_result, yawn_result)
        
        # Check if alert required
        alert_required = (
            state in [DrowsinessState.DROWSY, DrowsinessState.MICROSLEEP] or
            self.eye_tracker.is_drowsy(eye_result)
        )
        
        return DrowsinessResult(
            state=state,
            eye_result=eye_result,
            yawn_result=yawn_result,
            drowsiness_score=score,
            alert_required=alert_required
        )
    
    def _calculate_drowsiness_score(
        self,
        eye_result: EyeTrackingResult,
        yawn_result: YawnDetectionResult,
        timestamp: float
    ) -> float:
        """
        Calculate overall drowsiness score (0-100)
        
        Args:
            eye_result: Eye tracking result
            yawn_result: Yawn detection result
            timestamp: Current timestamp
        
        Returns:
            Drowsiness score (0-100, higher = more drowsy)
        """
        score = 0.0
        
        # Eye closure contribution (0-50 points)
        if eye_result.eyes_closed:
            # More points for longer closure
            closure_score = min(50, eye_result.consecutive_frames_closed / 2)
            score += closure_score
        else:
            # Low EAR even with open eyes indicates tiredness
            if eye_result.avg_ear < 0.3:
                score += 20
        
        # Yawning contribution (0-30 points)
        if yawn_result.yawning:
            score += 30
        
        # Yawn frequency contribution (0-20 points)
        # More than 2 yawns per minute is concerning
        recent_yawns = sum(
            1 for t in self.yawn_timestamps
            if timestamp - t < 60.0
        )
        yawn_freq_score = min(20, recent_yawns * 10)
        score += yawn_freq_score
        
        # Clamp to 0-100
        score = max(0, min(100, score))
        
        return score
    
    def _determine_state(
        self,
        score: float,
        eye_result: EyeTrackingResult,
        yawn_result: YawnDetectionResult
    ) -> DrowsinessState:
        """
        Determine drowsiness state from score and signals
        
        Args:
            score: Drowsiness score
            eye_result: Eye tracking result
            yawn_result: Yawn detection result
        
        Returns:
            DrowsinessState
        """
        # Microsleep: eyes closed for extended period
        if eye_result.consecutive_frames_closed > Config.EAR_ALERT_FRAMES:
            return DrowsinessState.MICROSLEEP
        
        # Drowsy: high score or multiple indicators
        if score >= 60:
            return DrowsinessState.DROWSY
        
        # Slightly drowsy: moderate score or single indicator
        if score >= 30 or yawn_result.yawning:
            return DrowsinessState.SLIGHTLY_DROWSY
        
        # Alert: low score, no indicators
        return DrowsinessState.ALERT
    
    def get_yawn_frequency(self, window_seconds: float = 60.0) -> float:
        """
        Get yawn frequency (yawns per minute)
        
        Args:
            window_seconds: Time window to consider
        
        Returns:
            Yawns per minute
        """
        if not self.yawn_timestamps:
            return 0.0
        
        import time
        current_time = time.time()
        
        recent_yawns = sum(
            1 for t in self.yawn_timestamps
            if current_time - t < window_seconds
        )
        
        return (recent_yawns / window_seconds) * 60.0
    
    def get_average_drowsiness_score(self) -> float:
        """Get average drowsiness score over recent history"""
        if not self.score_history:
            return 0.0
        return np.mean(self.score_history)
    
    def reset(self):
        """Reset all tracking state"""
        self.eye_tracker.reset()
        self.yawn_detector.reset()
        self.yawn_timestamps.clear()
        self.score_history.clear()


# Convenience function
def detect_drowsiness(
    left_eye: np.ndarray,
    right_eye: np.ndarray,
    mouth: np.ndarray,
    timestamp: float
) -> DrowsinessResult:
    """
    Detect drowsiness from facial landmarks
    
    Args:
        left_eye: Left eye landmarks
        right_eye: Right eye landmarks
        mouth: Mouth landmarks
        timestamp: Current timestamp
    
    Returns:
        DrowsinessResult
    """
    detector = DrowsinessDetector()
    return detector.detect(left_eye, right_eye, mouth, timestamp)
