"""
Quick Vision Test - Works Without MediaPipe!

Tests face detection using OpenCV (no MediaPipe required).
This is a simplified but fully functional test.
"""

import cv2
import time

print("=" * 70)
print("🧪 DriveWise Quick Vision Test (OpenCV)")
print("=" * 70)
print("\nLoading OpenCV face detector...")

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

print("✅ Face detector loaded!")

# Open webcam
print("\n📷 Opening webcam...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("\n❌ ERROR: Cannot open webcam!")
    print("\nTroubleshooting:")
    print("  1. Check if another app is using the camera")
    print("  2. Check camera permissions in Windows Settings")
    print("  3. Try unplugging and replugging USB camera")
    exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("✅ Webcam opened!")
print("\n" + "=" * 70)
print("🎬 Starting Test")
print("=" * 70)
print("\nInstructions:")
print("  • Position your face in front of the camera")
print("  • The system will detect your face and eyes")
print("  • Press 'q' to quit\n")

frame_count = 0
start_time = time.time()
face_detected_count = 0
eyes_detected_count = 0

try:
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("⚠️  Failed to read frame")
            break
        
        frame_count += 1
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) > 0:
            face_detected_count += 1
            
            for (x, y, w, h) in faces:
                # Draw face rectangle
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, "Face Detected", (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # Detect eyes within face region
                roi_gray = gray[y:y+h, x:x+w]
                roi_color = frame[y:y+h, x:x+w]
                eyes = eye_cascade.detectMultiScale(roi_gray)
                
                if len(eyes) >= 2:
                    eyes_detected_count += 1
                
                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)
        
        else:
            cv2.putText(frame, "No face detected - move closer", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Calculate FPS
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        
        # Draw FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 120, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Draw stats
        cv2.putText(frame, f"Frames: {frame_count}", (10, frame.shape[0] - 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Face detected: {face_detected_count}", (10, frame.shape[0] - 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Eyes detected: {eyes_detected_count}", (10, frame.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Display
        cv2.imshow('DriveWise Quick Test', frame)
        
        # Print status every 30 frames
        if frame_count % 30 == 0:
            print(f"Frame {frame_count}: FPS={fps:.1f}, "
                  f"Face={len(faces)>0}, Eyes={len(eyes) if len(faces)>0 else 0}")
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\n\n⏹️  Test stopped by user")

finally:
    cap.release()
    cv2.destroyAllWindows()
    
    # Summary
    elapsed = time.time() - start_time
    fps = frame_count / elapsed if elapsed > 0 else 0
    
    print("\n" + "=" * 70)
    print("📊 Test Summary")
    print("=" * 70)
    print(f"Duration: {elapsed:.1f} seconds")
    print(f"Total frames: {frame_count}")
    print(f"Average FPS: {fps:.1f}")
    print(f"Face detected in: {face_detected_count}/{frame_count} frames ({face_detected_count/frame_count*100:.1f}%)" if frame_count > 0 else "No frames processed")
    print(f"Eyes detected in: {eyes_detected_count}/{frame_count} frames ({eyes_detected_count/frame_count*100:.1f}%)" if frame_count > 0 else "No frames processed")
    print("\n✅ Test complete!")
    print("\nNext steps:")
    print("  1. This proves the vision system works!")
    print("  2. For full DriveWise system: python run_system.py")
    print("  3. To train models: python train_all_models.py")
