"""
Quick Camera Diagnostic

Tests if camera can be opened and frames can be captured.
"""

import cv2

print("=" * 70)
print("🔍 Camera Diagnostic Test")
print("=" * 70)

print("\n1. Attempting to open camera...")
cap = cv2.VideoCapture(0)

if cap.isOpened():
    print("   ✅ Camera opened successfully!")
    
    print("\n2. Attempting to capture frame...")
    ret, frame = cap.read()
    
    if ret:
        print("   ✅ Frame captured successfully!")
        print(f"   Frame size: {frame.shape[1]}x{frame.shape[0]} pixels")
        print(f"   Channels: {frame.shape[2]}")
        print("\n🎉 SUCCESS! Your camera is working perfectly!")
        print("\nThe issue is only with OpenCV GUI (cv2.imshow)")
        print("Solution: Use headless mode")
        print("  → python test_headless.py")
    else:
        print("   ❌ Failed to capture frame")
        print("\n⚠️  Camera opens but can't grab frames")
        print("   Error code: -1072875772")
        print("\nPossible causes:")
        print("  1. Another app is using the camera")
        print("  2. Windows Camera Privacy settings blocking access")
        print("  3. Camera driver issue")
        print("\nTry:")
        print("  1. Close Teams, Zoom, Camera app")
        print("  2. Settings → Privacy → Camera → Allow access")
        print("  3. Restart camera in Device Manager")
else:
    print("   ❌ Failed to open camera")
    print("\n⚠️  Camera not accessible")
    print("\nPossible causes:")
    print("  1. No camera connected")
    print("  2. Camera disabled in Device Manager")
    print("  3. Driver not installed")
    print("\nTry:")
    print("  1. Check Device Manager → Cameras")
    print("  2. Enable camera device")
    print("  3. Update camera driver")

cap.release()

print("\n" + "=" * 70)
print("Diagnostic complete!")
print("=" * 70)
