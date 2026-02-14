"""
Simple Vision Test - With Progress Indicators

This is a simplified test that shows progress during initialization.
TensorFlow/MediaPipe can take 1-2 minutes to load on first run.
"""

import sys
from pathlib import Path

print("=" * 70)
print("🧪 DriveWise Simple Vision Test")
print("=" * 70)
print("\n⏳ Loading libraries (this may take 1-2 minutes)...\n")

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

print("✓ Step 1/6: Importing OpenCV...")
import cv2

print("✓ Step 2/6: Importing NumPy...")
import numpy as np
import time

print("✓ Step 3/6: Importing MediaPipe (slow - please wait)...")
from vision.face_detector import FaceDetector

print("✓ Step 4/6: Importing Eye Tracker...")
from vision.eye_tracker import EyeTracker

print("✓ Step 5/6: Importing Yawn Detector...")
from vision.yawn_detector import YawnDetector

print("✓ Step 6/6: Importing Drowsiness Detector...")
from vision.drowsiness_detector import DrowsinessDetector

print("\n✅ All libraries loaded successfully!\n")

def test_simple():
    """Simple test with minimal features"""
    
    print("=" * 70)
    print("📦 Initializing Components")
    print("=" * 70)
    
    # Initialize components
    print("\n1. Initializing Face Detector...")
    face_detector = FaceDetector()
    print("   ✅ Face Detector ready")
    
    print("\n2. Initializing Eye Tracker...")
    eye_tracker = EyeTracker()
    print("   ✅ Eye Tracker ready")
    
    print("\n3. Initializing Yawn Detector...")
    yawn_detector = YawnDetector()
    print("   ✅ Yawn Detector ready")
    
    print("\n4. Initializing Drowsiness Detector...")
    drowsiness_detector = DrowsinessDetector()
    print("   ✅ Drowsiness Detector ready")
    
    # Initialize webcam
    print("\n" + "=" * 70)
    print("📷 Opening Webcam")
    print("=" * 70)
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("\n❌ ERROR: Failed to open webcam!")
        print("\nPossible solutions:")
        print("  1. Check if another app is using the camera")
        print("  2. Check camera permissions in Windows Settings")
        print("  3. Try unplugging and replugging USB camera")
        print("  4. Restart your computer")
        return
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("\n✅ Webcam opened successfully!")
    print("\n" + "=" * 70)
    print("🎬 Starting Live Test")
    print("=" * 70)
    print("\nInstructions:")
    print("  • Position your face in front of the camera")
    print("  • Try closing your eyes to test drowsiness detection")
    print("  • Try yawning to test yawn detection")
    print("  • Press 'q' to quit\n")
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            # Read frame
            ret, frame = cap.read()
            
            if not ret:
                print("⚠️  Warning: Failed to read frame")
                break
            
            frame_count += 1
            
            # Detect face
            face_result = face_detector.detect(frame)
            
            if face_result.face_found:
                # Draw face box
                frame = face_detector.draw_face_box(frame, face_result.face_bbox)
                
                # Get landmarks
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
                
                # Draw status
                h = frame.shape[0]
                color = (0, 0, 255) if drowsiness_result.alert_required else (0, 255, 0)
                
                cv2.putText(frame, f"State: {drowsiness_result.state.name}", 
                           (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(frame, f"Score: {drowsiness_result.drowsiness_score:.1f}/100", 
                           (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                # Print status every 30 frames
                if frame_count % 30 == 0:
                    print(f"Frame {frame_count}: "
                          f"EAR={eye_result.ear:.3f}, "
                          f"MAR={yawn_result.mar:.3f}, "
                          f"Drowsiness={drowsiness_result.drowsiness_score:.1f}, "
                          f"Yawns={yawn_detector.get_yawn_count()}")
            
            else:
                # No face
                cv2.putText(frame, "No face detected - move closer", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Calculate FPS
            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0
            
            # Draw FPS
            cv2.putText(frame, f"FPS: {fps:.1f}", 
                       (frame.shape[1] - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display
            cv2.imshow('DriveWise Simple Test', frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    except KeyboardInterrupt:
        print("\n\n⏹️  Test stopped by user")
    
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Summary
        elapsed = time.time() - start_time
        print("\n" + "=" * 70)
        print("📊 Test Summary")
        print("=" * 70)
        print(f"Duration: {elapsed:.1f} seconds")
        print(f"Frames processed: {frame_count}")
        print(f"Average FPS: {fps:.1f}")
        print(f"Total yawns detected: {yawn_detector.get_yawn_count()}")
        print("\n✅ Test complete!")


if __name__ == "__main__":
    test_simple()
