# DriveWise Demo - Quick Guide

## 🎬 How to Use

### Option 1: Webcam (Live)
```bash
python demo_video.py
```

### Option 2: Upload Image
```bash
python demo_video.py path/to/your/image.jpg
```

### Option 3: Upload Video
```bash
python demo_video.py path/to/your/video.mp4
```

## 📊 What You'll See

### On Screen:
- ✅ Face detection box (green)
- 👁️ Eye status (OPEN/CLOSED)
- 🎭 Behavior detection (Safe/Phone/Texting/Drowsy)
- 📈 Risk Score (0-100%)
- 🎯 Driving Score (0-100)
- 🚨 Real-time alerts

### Alerts Triggered:
- **DROWSINESS** - Eyes closed detected
- **PHONE USAGE** - Phone in hand
- **TEXTING** - Texting while driving
- **HARSH BRAKING** - Sudden deceleration
- **OVERSPEEDING** - Speed limit violation
- **NO DRIVER** - Driver not in seat

### Final Report Shows:
- Total frames processed
- Face detection rate
- All alerts triggered
- Final risk score & level
- Final driving score & grade
- Saved output images

## 💾 Outputs

Results saved to: `outputs/demo_results/`
- Annotated images with all detections
- Shows risk scores and alerts

## 🎯 Example Commands

```bash
# Test with your photo
python demo_video.py C:\Users\Swathi\Pictures\selfie.jpg

# Test with driving video
python demo_video.py C:\Users\Swathi\Videos\driving.mp4

# Live webcam
python demo_video.py
```

Press 'q' to quit anytime!
