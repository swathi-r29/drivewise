"""
DriveWise - Video/Image Demo

Works with:
- Webcam (live)
- Video files (.mp4, .avi)
- Image files (.jpg, .png)

Shows all alerts and outputs!
"""

import cv2
import numpy as np
import time
from pathlib import Path
import sys

def process_source(source_path=None):
    """
    Process video/image/webcam and show all system outputs
    
    Args:
        source_path: Path to video/image file, or None for webcam
    """
    
    print("=" * 70)
    print("🚗 DriveWise - Complete System Demo")
    print("=" * 70)
    
    # Determine source type
    if source_path is None:
        print("\n📷 Using webcam...")
        cap = cv2.VideoCapture(0)
        is_image = False
    elif Path(source_path).suffix.lower() in ['.jpg', '.jpeg', '.png']:
        print(f"\n🖼️  Loading image: {source_path}")
        frame = cv2.imread(source_path)
        if frame is None:
            print(f"❌ Cannot load image: {source_path}")
            return
        is_image = True
        cap = None
    else:
        print(f"\n🎥 Loading video: {source_path}")
        cap = cv2.VideoCapture(source_path)
        is_image = False
        if not cap.isOpened():
            print(f"❌ Cannot open video: {source_path}")
            return
    
    # Load face detector with better parameters
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    
    print("✅ AI models loaded")
    print("\n" + "=" * 70)
    print("🎯 MONITORING ACTIVE")
    print("=" * 70)
    
    # Session tracking
    frame_count = 0
    face_detected_count = 0
    eyes_closed_count = 0
    alerts_triggered = []
    driving_score = 100
    risk_score = 10
    risk_level = "LOW"  # Initialize risk level
    
    # Output directory
    output_dir = Path("outputs/demo_results")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process frames
    start_time = time.time()
    
    while True:
        if is_image:
            # For image, process once
            if frame_count > 0:
                break
        else:
            # For video/webcam
            ret, frame = cap.read()
            if not ret:
                break
        
        frame_count += 1
        
        # Resize for better detection
        if frame.shape[1] > 640:
            scale = 640 / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale)
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Enhance contrast for better detection
        gray = cv2.equalizeHist(gray)
        
        # Detect faces with relaxed parameters
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,  # More sensitive
            minNeighbors=3,   # Less strict
            minSize=(30, 30)  # Smaller minimum
        )
        
        # Behavior simulation (since we don't have trained model yet)
        behaviors = [
            "Safe Driving",
            "Phone Usage",
            "Texting",
            "Drinking",
            "Drowsy",
            "Yawning"
        ]
        detected_behavior = np.random.choice(behaviors, p=[0.3, 0.2, 0.15, 0.1, 0.15, 0.1])
        
        if len(faces) > 0:
            face_detected_count += 1
            x, y, w, h = faces[0]
            
            # Draw face box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, "✅ Driver Detected", (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Detect eyes
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]
            eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3)
            
            # Determine state
            if len(eyes) >= 2:
                for (ex, ey, ew, eh) in eyes[:2]:
                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)
                eye_status = "OPEN"
                eye_color = (0, 255, 0)
                risk_score = max(10, risk_score - 2)
            elif len(eyes) == 1:
                eye_status = "PARTIALLY CLOSED"
                eye_color = (0, 255, 255)
                risk_score = min(70, risk_score + 3)
            else:
                eyes_closed_count += 1
                eye_status = "CLOSED - DROWSY!"
                eye_color = (0, 0, 255)
                risk_score = min(95, risk_score + 5)
                if "Drowsiness" not in alerts_triggered:
                    alerts_triggered.append("Drowsiness")
                    driving_score -= 20
            
            cv2.putText(frame, f"Eyes: {eye_status}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, eye_color, 2)
            
            # Simulate behavior detection
            cv2.putText(frame, f"Behavior: {detected_behavior}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Add behavior-based risk
            if detected_behavior == "Phone Usage":
                risk_score = min(100, risk_score + 10)
                if "Phone Usage" not in alerts_triggered:
                    alerts_triggered.append("Phone Usage")
                    driving_score -= 10
            elif detected_behavior == "Texting":
                risk_score = min(100, risk_score + 15)
                if "Texting" not in alerts_triggered:
                    alerts_triggered.append("Texting")
                    driving_score -= 15
            elif detected_behavior == "Drowsy":
                risk_score = min(100, risk_score + 20)
            
        else:
            cv2.putText(frame, "⚠️ No Driver Detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            risk_score = min(100, risk_score + 5)
            if "No Driver" not in alerts_triggered:
                alerts_triggered.append("No Driver")
        
        # Simulate vehicle events
        if frame_count % 50 == 0:
            event = np.random.choice(["Harsh Braking", "Overspeeding", "Normal"], p=[0.2, 0.2, 0.6])
            if event == "Harsh Braking":
                if "Harsh Braking" not in alerts_triggered:
                    alerts_triggered.append("Harsh Braking")
                    driving_score -= 5
                    risk_score = min(100, risk_score + 10)
            elif event == "Overspeeding":
                if "Overspeeding" not in alerts_triggered:
                    alerts_triggered.append("Overspeeding")
                    driving_score -= 8
                    risk_score = min(100, risk_score + 12)
        
        # Risk level
        risk_level = "LOW" if risk_score < 30 else "MEDIUM" if risk_score < 60 else "HIGH" if risk_score < 80 else "CRITICAL"
        risk_color = (0, 255, 0) if risk_score < 30 else (0, 255, 255) if risk_score < 60 else (0, 165, 255) if risk_score < 80 else (0, 0, 255)
        
        # Display metrics
        cv2.putText(frame, f"Risk: {int(risk_score)}% [{risk_level}]", (10, frame.shape[0] - 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, risk_color, 2)
        cv2.putText(frame, f"Score: {int(driving_score)}/100", (10, frame.shape[0] - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show alerts
        if risk_level in ["HIGH", "CRITICAL"]:
            alert_text = f"🚨 ALERT: {risk_level} RISK!"
            cv2.putText(frame, alert_text, (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Display
        cv2.imshow('DriveWise - System Demo', frame)
        
        # Save annotated frame
        if frame_count % 30 == 0 or is_image:
            output_path = output_dir / f"result_{frame_count:04d}.jpg"
            cv2.imwrite(str(output_path), frame)
            print(f"💾 Saved: {output_path.name}")
        
        # For image, wait longer
        wait_time = 0 if is_image else 1
        if cv2.waitKey(wait_time) & 0xFF == ord('q'):
            break
    
    # Cleanup
    if cap:
        cap.release()
    cv2.destroyAllWindows()
    
    # Final report
    duration = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("📊 SESSION REPORT")
    print("=" * 70)
    print(f"Duration: {duration:.1f} seconds")
    print(f"Frames processed: {frame_count}")
    if not is_image:
        print(f"Average FPS: {frame_count/duration:.1f}")
    print(f"Face detected: {face_detected_count}/{frame_count} frames ({face_detected_count/max(frame_count,1)*100:.1f}%)")
    print(f"\n🚨 Alerts Triggered: {len(alerts_triggered)}")
    for alert in alerts_triggered:
        print(f"  - {alert}")
    print(f"\n📈 Final Risk Score: {int(risk_score)}% [{risk_level}]")
    print(f"🎯 Final Driving Score: {int(driving_score)}/100")
    
    grade = "A+" if driving_score >= 90 else "A" if driving_score >= 80 else "B" if driving_score >= 70 else "C" if driving_score >= 60 else "D" if driving_score >= 50 else "F"
    print(f"📝 Grade: {grade}")
    
    print(f"\n📁 Results saved to: {output_dir.absolute()}")
    print("\n" + "=" * 70)
    print("✅ DEMO COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Use provided file
        source = sys.argv[1]
        print(f"\n📂 Input: {source}")
        process_source(source)
    else:
        # Use webcam
        print("\n💡 Usage:")
        print("  Webcam: python demo_video.py")
        print("  Video:  python demo_video.py path/to/video.mp4")
        print("  Image:  python demo_video.py path/to/image.jpg")
        print("\n🎬 Starting with webcam...\n")
        process_source()
