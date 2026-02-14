"""
Video Analyzer Module for DriveWise

This module provides video analysis capabilities including:
- Optical flow motion detection
- Speed estimation from motion
- Harsh maneuver detection (acceleration, braking)
- Lane change detection
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple
import time

class VideoAnalyzer:
    """Analyzes dashcam videos for vehicle dynamics and driver behavior"""
    
    def __init__(self):
        self.fps = 30
        self.calibration_factor = 1.0
        
    def extract_frames(self, video_path: str, sample_rate: int = 1) -> Tuple[List[np.ndarray], Dict]:
        """
        Extract frames from video file
        
        Args:
            video_path: Path to video file
            sample_rate: Process every Nth frame (1 = all frames)
            
        Returns:
            frames: List of frames as numpy arrays
            metadata: Video metadata (fps, duration, resolution)
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Get video metadata
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = frame_count / fps if fps > 0 else 0
        
        metadata = {
            'fps': fps,
            'frame_count': frame_count,
            'width': width,
            'height': height,
            'duration': duration
        }
        
        frames = []
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Sample frames based on sample_rate
            if frame_idx % sample_rate == 0:
                frames.append(frame)
            
            frame_idx += 1
        
        cap.release()
        self.fps = fps
        
        return frames, metadata
    
    def calculate_optical_flow(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> np.ndarray:
        """
        Calculate dense optical flow between two frames
        
        Args:
            prev_gray: Previous frame (grayscale)
            curr_gray: Current frame (grayscale)
            
        Returns:
            flow: Optical flow field (H x W x 2)
        """
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )
        return flow
    
    def estimate_speed_from_flow(self, flow: np.ndarray) -> float:
        """
        Estimate relative speed from optical flow
        
        Args:
            flow: Optical flow field
            
        Returns:
            speed: Estimated speed (relative units)
        """
        # Calculate magnitude of flow vectors
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        # Use median to reduce noise
        avg_magnitude = np.median(magnitude)
        
        # Convert to speed estimate (relative units)
        # This would need calibration for real km/h
        speed_estimate = avg_magnitude * self.fps * self.calibration_factor
        
        return float(speed_estimate)
    
    def detect_harsh_acceleration(self, speed_data: List[float], threshold: float = 2.5) -> List[int]:
        """
        Detect harsh acceleration events
        
        Args:
            speed_data: List of speed values over time
            threshold: Acceleration threshold (m/s²)
            
        Returns:
            indices: Frame indices where harsh acceleration occurred
        """
        if len(speed_data) < 2:
            return []
        
        # Calculate acceleration (change in speed)
        acceleration = np.diff(speed_data) * self.fps
        
        # Find indices where acceleration exceeds threshold
        harsh_accel_indices = np.where(acceleration > threshold)[0].tolist()
        
        return harsh_accel_indices
    
    def detect_harsh_braking(self, speed_data: List[float], threshold: float = -3.0) -> List[int]:
        """
        Detect harsh braking events
        
        Args:
            speed_data: List of speed values over time
            threshold: Braking threshold (m/s²)
            
        Returns:
            indices: Frame indices where harsh braking occurred
        """
        if len(speed_data) < 2:
            return []
        
        # Calculate acceleration (negative = braking)
        acceleration = np.diff(speed_data) * self.fps
        
        # Find indices where braking exceeds threshold
        harsh_brake_indices = np.where(acceleration < threshold)[0].tolist()
        
        return harsh_brake_indices
    
    def detect_lane_changes(self, flow_history: List[np.ndarray], threshold: float = 5.0) -> List[int]:
        """
        Detect lane changes from lateral motion
        
        Args:
            flow_history: List of optical flow fields
            threshold: Lateral motion threshold
            
        Returns:
            indices: Frame indices where lane changes occurred
        """
        if len(flow_history) < 2:
            return []
        
        lateral_motion = []
        
        for flow in flow_history:
            # Calculate average horizontal (lateral) motion
            lateral = np.mean(np.abs(flow[..., 0]))
            lateral_motion.append(lateral)
        
        # Detect sudden lateral shifts
        lateral_motion = np.array(lateral_motion)
        lane_change_indices = np.where(lateral_motion > threshold)[0].tolist()
        
        return lane_change_indices
    
    def detect_erratic_steering(self, flow_history: List[np.ndarray], window_size: int = 10) -> List[int]:
        """
        Detect erratic steering from high variance in lateral motion
        
        Args:
            flow_history: List of optical flow fields
            window_size: Window size for variance calculation
            
        Returns:
            indices: Frame indices with erratic steering
        """
        if len(flow_history) < window_size:
            return []
        
        lateral_motion = []
        for flow in flow_history:
            lateral = np.mean(flow[..., 0])
            lateral_motion.append(lateral)
        
        erratic_indices = []
        
        # Calculate rolling variance
        for i in range(len(lateral_motion) - window_size):
            window = lateral_motion[i:i+window_size]
            variance = np.var(window)
            
            if variance > 2.0:  # Threshold for erratic steering
                erratic_indices.append(i)
        
        return erratic_indices
    
    def analyze_video(self, video_path: str, progress_callback=None) -> Dict:
        """
        Analyze video for vehicle dynamics
        
        Args:
            video_path: Path to video file
            progress_callback: Optional callback for progress updates
            
        Returns:
            results: Dictionary with analysis results
        """
        print(f"📹 Analyzing video: {video_path}")
        
        # Extract frames
        if progress_callback:
            progress_callback("Extracting frames...", 0.1)
        
        frames, metadata = self.extract_frames(video_path, sample_rate=2)  # Every 2nd frame
        print(f"✅ Extracted {len(frames)} frames")
        
        # Analyze motion
        if progress_callback:
            progress_callback("Analyzing motion...", 0.3)
        
        speed_data = []
        flow_history = []
        
        for i in range(1, len(frames)):
            # Convert to grayscale
            prev_gray = cv2.cvtColor(frames[i-1], cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
            
            # Calculate optical flow
            flow = self.calculate_optical_flow(prev_gray, curr_gray)
            flow_history.append(flow)
            
            # Estimate speed
            speed = self.estimate_speed_from_flow(flow)
            speed_data.append(speed)
            
            # Progress update
            if progress_callback and i % 10 == 0:
                progress = 0.3 + (i / len(frames)) * 0.4
                progress_callback(f"Processing frame {i}/{len(frames)}", progress)
        
        print(f"✅ Motion analysis complete")
        
        # Detect harsh maneuvers
        if progress_callback:
            progress_callback("Detecting harsh maneuvers...", 0.8)
        
        harsh_accel = self.detect_harsh_acceleration(speed_data)
        harsh_brake = self.detect_harsh_braking(speed_data)
        lane_changes = self.detect_lane_changes(flow_history)
        erratic_steering = self.detect_erratic_steering(flow_history)
        
        print(f"✅ Detected {len(harsh_accel)} harsh acceleration events")
        print(f"✅ Detected {len(harsh_brake)} harsh braking events")
        print(f"✅ Detected {len(lane_changes)} lane changes")
        print(f"✅ Detected {len(erratic_steering)} erratic steering events")
        
        # Calculate statistics
        avg_speed = np.mean(speed_data) if speed_data else 0
        max_speed = np.max(speed_data) if speed_data else 0
        
        results = {
            'metadata': metadata,
            'speed_data': speed_data,
            'flow_history': flow_history,
            'harsh_acceleration': harsh_accel,
            'harsh_braking': harsh_brake,
            'lane_changes': lane_changes,
            'erratic_steering': erratic_steering,
            'avg_speed': avg_speed,
            'max_speed': max_speed,
            'total_events': len(harsh_accel) + len(harsh_brake) + len(lane_changes) + len(erratic_steering)
        }
        
        if progress_callback:
            progress_callback("Analysis complete!", 1.0)
        
        return results
    
    def calculate_risk_score(self, results: Dict) -> int:
        """
        Calculate overall risk score from analysis results
        
        Args:
            results: Analysis results dictionary
            
        Returns:
            risk_score: Risk score (0-100)
        """
        base_risk = 10
        
        # Add risk for harsh maneuvers
        base_risk += len(results['harsh_acceleration']) * 5
        base_risk += len(results['harsh_braking']) * 8
        base_risk += len(results['lane_changes']) * 3
        base_risk += len(results['erratic_steering']) * 10
        
        # Cap at 100
        risk_score = min(100, base_risk)
        
        return risk_score
