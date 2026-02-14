"""
DriveWise Vision Test - Headless Mode

Tests vision system without GUI (saves frames to files instead).
Perfect for systems where OpenCV GUI doesn't work.
"""

import cv2
import time
from pathlib import Path

print("=" * 70)
print("🧪 DriveWise Vision Test (Headless Mode)")
print("=" * 70)
print("\nThis version saves frames to files instead of displaying them.")
print("Perfect for testing when OpenCV GUI doesn't work.\n")

# Create output directory
output_dir = Path("outputs/test_frames")
output_dir.mkdir(parents=True, exist_ok=True)

print(f"📁 Output directory: {output_dir}")

# Load face detector
print("\nLoading OpenCV face detector...")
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
    exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("✅ Webcam opened!")
print("\n" + "=" * 70)
print("🎬 Starting Test")
print("=" * 70)
print("\nCapturing 100 frames (about 3 seconds)...")
print("Position your face in front of the camera!\n")

frame_count = 0
max_frames = 100
start_time = time.time()
face_detected_count = 0
eyes_detected_count = 0
saved_frames = []

try:
    while frame_count < max_frames:
        ret, frame = cap.read()
        
        if not ret:
            print("⚠️  Failed to read frame")
            break
        
        frame_count += 1
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        face_found = len(faces) > 0
        eyes_found = 0
        
        if face_found:
            face_detected_count += 1
            
            for (x, y, w, h) in faces:
                # Draw face rectangle
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, "Face Detected", (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # Detect eyes
                roi_gray = gray[y:y+h, x:x+w]
                roi_color = frame[y:y+h, x:x+w]
                eyes = eye_cascade.detectMultiScale(roi_gray)
                
                eyes_found = len(eyes)
                if eyes_found >= 2:
                    eyes_detected_count += 1
                
                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)
        
        else:
            cv2.putText(frame, "No face detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Calculate FPS
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        
        # Draw FPS and stats
        cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 120, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Frame: {frame_count}/{max_frames}", (10, frame.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Save every 10th frame
        if frame_count % 10 == 0:
            filename = output_dir / f"frame_{frame_count:03d}.jpg"
            cv2.imwrite(str(filename), frame)
            saved_frames.append(filename)
            status = "✅ FACE" if face_found else "❌ NO FACE"
            eyes_status = f"👀 {eyes_found} eyes" if face_found else ""
            print(f"Frame {frame_count:3d}: {status} {eyes_status} - Saved to {filename.name}")
        
        # Small delay to avoid overwhelming the camera
        time.sleep(0.01)

except KeyboardInterrupt:
    print("\n\n⏹️  Test stopped by user")

finally:
    cap.release()
    
    # Summary
    elapsed = time.time() - start_time
    fps = frame_count / elapsed if elapsed > 0 else 0
    
    print("\n" + "=" * 70)
    print("📊 Test Summary")
    print("=" * 70)
    print(f"Duration: {elapsed:.1f} seconds")
    print(f"Total frames captured: {frame_count}")
    print(f"Average FPS: {fps:.1f}")
    
    if frame_count > 0:
        face_pct = (face_detected_count / frame_count) * 100
        eyes_pct = (eyes_detected_count / frame_count) * 100
        print(f"Face detected: {face_detected_count}/{frame_count} frames ({face_pct:.1f}%)")
        print(f"Eyes detected: {eyes_detected_count}/{frame_count} frames ({eyes_pct:.1f}%)")
    
    print(f"\n📁 Saved {len(saved_frames)} frames to: {output_dir}")
    print("\n✅ Test complete!")
    
    if face_detected_count > 0:
        print("\n🎉 SUCCESS! Face detection is working!")
        print(f"   Your face was detected in {face_pct:.1f}% of frames")
    else:
        print("\n⚠️  No faces detected. Try:")
        print("   1. Better lighting")
        print("   2. Move closer to camera")
        print("   3. Look directly at camera")
    
    print("\n📸 Check the saved frames in:")
    print(f"   {output_dir.absolute()}")
    print("\nNext steps:")
    print("  1. Review the saved frames to see detection results")
    print("  2. If face detection works, the system is ready!")
    print("  3. Train models: python train_all_models.py")
