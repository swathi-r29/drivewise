"""
Main System Integration

Integrates all DriveWise components into a unified real-time monitoring system.
This is the main entry point for running the complete system.
"""

import cv2
import time
import numpy as np
from pathlib import Path
import sys
from typing import Optional

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.core.config import Config
from src.core.constants import TimeOfDay, WeatherCondition, RoadType
from src.core.utils import FPSCounter, default_logger as logger

# Vision components
from src.vision.face_detector import FaceDetector
from src.vision.eye_tracker import EyeTracker
from src.vision.yawn_detector import YawnDetector
from src.vision.drowsiness_detector import DrowsinessDetector
from src.vision.behavior_classifier import BehaviorClassifier

# Risk components
from src.risk.risk_calculator import RiskCalculator

# Alert components
from src.alerts.alert_manager import AlertManager

# Simulation components
from src.data.simulation_engine import SimulationEngine


class DriveWiseSystem:
    """
    Main DriveWise monitoring system
    
    Integrates all components for real-time driver safety monitoring
    """
    
    def __init__(self, use_webcam: bool = True):
        """
        Initialize DriveWise system
        
        Args:
            use_webcam: Whether to use webcam (True) or load video file (False)
        """
        logger.info("=" * 70)
        logger.info("🚗 Initializing DriveWise System")
        logger.info("=" * 70)
        
        # Initialize vision components
        logger.info("\n📷 Initializing vision components...")
        self.face_detector = FaceDetector()
        self.eye_tracker = EyeTracker()
        self.yawn_detector = YawnDetector()
        self.drowsiness_detector = DrowsinessDetector()
        self.behavior_classifier = BehaviorClassifier()
        
        # Initialize risk calculator
        logger.info("\n⚠️  Initializing risk assessment...")
        self.risk_calculator = RiskCalculator()
        
        # Initialize alert manager
        logger.info("\n🔔 Initializing alert system...")
        self.alert_manager = AlertManager()
        
        # Initialize simulation engine
        logger.info("\n🎮 Initializing sensor simulation...")
        self.simulation = SimulationEngine()
        self.simulation.load_default_scenario('highway')
        
        # Camera setup
        self.use_webcam = use_webcam
        self.cap = None
        
        # FPS counter
        self.fps_counter = FPSCounter()
        
        # Session tracking
        self.session_start = None
        self.frame_count = 0
        
        logger.info("\n✅ DriveWise system initialized successfully!")
    
    def start_camera(self):
        """Start camera capture"""
        if self.use_webcam:
            logger.info("\n📹 Opening webcam...")
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if not self.cap or not self.cap.isOpened():
            logger.error("❌ Failed to open camera!")
            return False
        
        logger.info("✅ Camera opened successfully")
        return True
    
    def process_frame(self, frame: np.ndarray, timestamp: float) -> dict:
        """
        Process a single frame
        
        Args:
            frame: Input frame
            timestamp: Current timestamp
        
        Returns:
            Dictionary with processing results
        """
        results = {
            'face_found': False,
            'drowsiness_score': 0.0,
            'behavior_class': 0,
            'behavior_confidence': 0.0,
            'risk_score': 0.0,
            'alerts': []
        }
        
        # 1. Detect face
        face_result = self.face_detector.detect(frame)
        
        if not face_result.face_found:
            return results
        
        results['face_found'] = True
        
        # Draw face box
        frame = self.face_detector.draw_face_box(frame, face_result.face_bbox)
        
        # 2. Get facial landmarks
        left_eye, right_eye = self.face_detector.get_eye_landmarks(face_result.landmarks)
        mouth = self.face_detector.get_mouth_landmarks(face_result.landmarks)
        
        # 3. Track eyes and detect yawning
        eye_result = self.eye_tracker.track(left_eye, right_eye)
        yawn_result = self.yawn_detector.detect(mouth)
        
        # Draw eye and mouth tracking
        frame = self.eye_tracker.draw_eyes(frame, left_eye, right_eye, eye_result)
        frame = self.yawn_detector.draw_mouth(frame, mouth, yawn_result)
        
        # 4. Detect drowsiness
        drowsiness_result = self.drowsiness_detector.detect(
            left_eye, right_eye, mouth, timestamp
        )
        
        results['drowsiness_score'] = drowsiness_result.drowsiness_score
        
        # 5. Classify behavior
        behavior_pred = self.behavior_classifier.predict(frame)
        frame = self.behavior_classifier.draw_prediction(frame, behavior_pred)
        
        results['behavior_class'] = behavior_pred.class_id
        results['behavior_confidence'] = behavior_pred.confidence
        
        # 6. Get simulation state
        sim_state = self.simulation.get_current_state()
        
        speed = sim_state.sensor_data.speed if sim_state else 60.0
        speed_limit = sim_state.speed_limit if sim_state else 60.0
        
        # 7. Calculate comprehensive risk
        risk_assessment = self.risk_calculator.calculate_comprehensive_risk(
            behavior_class=behavior_pred.class_id,
            behavior_confidence=behavior_pred.confidence,
            current_speed=speed,
            speed_limit=speed_limit,
            drowsiness_score=drowsiness_result.drowsiness_score
        )
        
        results['risk_score'] = risk_assessment.overall_risk_score
        
        # 8. Check and trigger alerts
        alerts = self.alert_manager.check_and_trigger_alerts(
            risk_assessment.overall_risk_score,
            risk_assessment.overall_risk_level,
            drowsiness_result.drowsiness_score,
            behavior_pred.is_distraction,
            risk_assessment.violations
        )
        
        results['alerts'] = alerts
        
        # 9. Draw risk information
        self._draw_risk_info(frame, risk_assessment, drowsiness_result)
        
        return results
    
    def _draw_risk_info(self, frame, risk_assessment, drowsiness_result):
        """Draw risk information on frame"""
        h, w = frame.shape[:2]
        
        # Risk score gauge
        risk_color = risk_assessment.overall_risk_level.get_color()
        cv2.rectangle(frame, (w-200, 10), (w-10, 100), (0, 0, 0), -1)
        cv2.putText(
            frame,
            f"Risk: {risk_assessment.overall_risk_score:.1f}/100",
            (w-190, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            risk_color,
            2
        )
        cv2.putText(
            frame,
            risk_assessment.overall_risk_level.name,
            (w-190, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            risk_color,
            2
        )
        
        # Drowsiness state
        drowsiness_color = (0, 0, 255) if drowsiness_result.alert_required else (0, 255, 0)
        cv2.putText(
            frame,
            f"Drowsiness: {drowsiness_result.state.name}",
            (10, h - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            drowsiness_color,
            2
        )
    
    def run(self):
        """Run the main monitoring loop"""
        if not self.start_camera():
            return
        
        logger.info("\n" + "=" * 70)
        logger.info("▶️  DriveWise Monitoring Started")
        logger.info("=" * 70)
        logger.info("Press 'q' to quit\n")
        
        self.session_start = time.time()
        self.simulation.start()
        
        try:
            while True:
                # Read frame
                ret, frame = self.cap.read()
                
                if not ret:
                    logger.warning("Failed to read frame")
                    break
                
                # Update FPS
                fps = self.fps_counter.update()
                
                # Process frame
                timestamp = time.time()
                results = self.process_frame(frame, timestamp)
                
                # Draw FPS
                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
                
                # Display frame
                cv2.imshow('DriveWise - Driver Safety Monitor', frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                self.frame_count += 1
        
        except KeyboardInterrupt:
            logger.info("\n⏹️  Monitoring stopped by user")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Cleanup resources"""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        
        # Print session summary
        if self.session_start:
            duration = time.time() - self.session_start
            logger.info("\n" + "=" * 70)
            logger.info("📊 Session Summary")
            logger.info("=" * 70)
            logger.info(f"Duration: {duration/60:.1f} minutes")
            logger.info(f"Frames processed: {self.frame_count}")
            logger.info(f"Average FPS: {self.frame_count/duration:.1f}")
            logger.info(f"Total yawns: {self.yawn_detector.get_yawn_count()}")
            
            alert_summary = self.alert_manager.get_alert_summary()
            logger.info(f"Total alerts: {alert_summary['total_alerts']}")


if __name__ == "__main__":
    # Ensure directories exist
    Config.ensure_directories()
    
    # Create and run system
    system = DriveWiseSystem(use_webcam=True)
    system.run()
