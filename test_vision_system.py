"""
Vision System Test Script

Tests all vision components:
- Face detection
- Eye tracking (EAR)
- Yawn detection (MAR)
- Drowsiness detection
- Behavior classification (when model is trained)
"""

import cv2
import numpy as np
import time
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from vision.face_detector import FaceDetector
from vision.eye_tracker import EyeTracker
from vision.yawn_detector import YawnDetector
from vision.drowsiness_detector import DrowsinessDetector
from vision.behavior_classifier import BehaviorClassifier
from core.utils import FPSCounter, default_logger as logger


def test_vision_system():
    """Test complete vision system with webcam"""
    
    logger.info("=" * 70)
    logger.info("🧪 DriveWise Vision System Test")
    logger.info("=" * 70)
    
    # Initialize components
    logger.info("\n📦 Initializing vision components...")
    face_detector = FaceDetector()
    eye_tracker = EyeTracker()
    yawn_detector = YawnDetector()
    drowsiness_detector = DrowsinessDetector()
    behavior_classifier = BehaviorClassifier()
    
    # Initialize webcam
    logger.info("\n📷 Opening webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        logger.error("❌ Failed to open webcam!")
        logger.error("Please check:")
        logger.error("  1. Camera permissions")
        logger.error("  2. Other apps using camera")
        logger.error("  3. Camera index (try changing from 0 to 1)")
        return
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    logger.info("✅ Webcam opened successfully")
    logger.info("\n🎬 Starting vision test...")
    logger.info("Press 'q' to quit\n")
    
    # FPS counter
    fps_counter = FPSCounter()
    
    try:
        while True:
            # Read frame
            ret, frame = cap.read()
            
            if not ret:
                logger.warning("Failed to read frame")
                break
            
            # Update FPS
            fps = fps_counter.update()
            
            # Detect face
            face_result = face_detector.detect(frame)
            
            if face_result.face_found:
                # Draw face box
                frame = face_detector.draw_face_box(frame, face_result.face_bbox)
                
                # Get eye and mouth landmarks
                left_eye, right_eye = face_detector.get_eye_landmarks(face_result.landmarks)
                mouth = face_detector.get_mouth_landmarks(face_result.landmarks)
                
                # Track eyes
                eye_result = eye_tracker.track(left_eye, right_eye)
                frame = eye_tracker.draw_eyes(frame, left_eye, right_eye, eye_result)
                
                # Detect yawning
                yawn_result = yawn_detector.detect(mouth)
                frame = yawn_detector.draw_mouth(frame, mouth, yawn_result)
                
                # Detect drowsiness
                drowsiness_result = drowsiness_detector.detect(
                    left_eye, right_eye, mouth, time.time()
                )
                
                # Draw drowsiness status
                drowsiness_color = (0, 0, 255) if drowsiness_result.alert_required else (0, 255, 0)
                cv2.putText(
                    frame,
                    f"Drowsiness: {drowsiness_result.state.name}",
                    (10, frame.shape[0] - 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    drowsiness_color,
                    2
                )
                cv2.putText(
                    frame,
                    f"Score: {drowsiness_result.drowsiness_score:.1f}/100",
                    (10, frame.shape[0] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    drowsiness_color,
                    2
                )
                
                # Classify behavior (if model is loaded)
                behavior_pred = behavior_classifier.predict(frame)
                frame = behavior_classifier.draw_prediction(frame, behavior_pred)
                
            else:
                # No face detected
                cv2.putText(
                    frame,
                    "No face detected",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )
            
            # Draw FPS
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (frame.shape[1] - 120, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            
            # Display frame
            cv2.imshow('DriveWise Vision Test', frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    except KeyboardInterrupt:
        logger.info("\n⏹️  Test interrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        logger.info("\n" + "=" * 70)
        logger.info("✅ Vision System Test Complete")
        logger.info("=" * 70)
        logger.info(f"Average FPS: {fps:.1f}")
        logger.info(f"Total yawns detected: {yawn_detector.get_yawn_count()}")


if __name__ == "__main__":
    test_vision_system()
