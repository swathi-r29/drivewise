"""
Test script for video analyzer module

This script tests the video analysis functionality without Streamlit
"""

import cv2
import numpy as np
from video_analyzer import VideoAnalyzer

def create_test_video(filename='test_video.mp4', duration=5):
    """Create a simple test video with motion"""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, 30.0, (640, 480))
    
    for i in range(duration * 30):  # 30 FPS
        # Create frame with moving rectangle
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        x = int((i / (duration * 30)) * 500)
        cv2.rectangle(frame, (x, 200), (x+100, 300), (255, 255, 255), -1)
        out.write(frame)
    
    out.release()
    print(f"✅ Created test video: {filename}")
    return filename

def test_video_analyzer():
    """Test the VideoAnalyzer class"""
    print("=" * 80)
    print("Testing Video Analyzer Module")
    print("=" * 80)
    
    # Create test video
    video_path = create_test_video()
    
    # Initialize analyzer
    analyzer = VideoAnalyzer()
    
    # Analyze video
    print("\n📹 Analyzing video...")
    results = analyzer.analyze_video(video_path)
    
    # Display results
    print("\n" + "=" * 80)
    print("Analysis Results")
    print("=" * 80)
    
    print(f"\n📊 Metadata:")
    print(f"  - Duration: {results['metadata']['duration']:.2f}s")
    print(f"  - FPS: {results['metadata']['fps']}")
    print(f"  - Resolution: {results['metadata']['width']}x{results['metadata']['height']}")
    print(f"  - Frames: {results['metadata']['frame_count']}")
    
    print(f"\n🚗 Speed Analysis:")
    print(f"  - Average Speed: {results['avg_speed']:.2f}")
    print(f"  - Max Speed: {results['max_speed']:.2f}")
    print(f"  - Speed Data Points: {len(results['speed_data'])}")
    
    print(f"\n🚨 Detected Events:")
    print(f"  - Harsh Acceleration: {len(results['harsh_acceleration'])}")
    print(f"  - Harsh Braking: {len(results['harsh_braking'])}")
    print(f"  - Lane Changes: {len(results['lane_changes'])}")
    print(f"  - Erratic Steering: {len(results['erratic_steering'])}")
    print(f"  - Total Events: {results['total_events']}")
    
    risk_score = analyzer.calculate_risk_score(results)
    print(f"\n⚠️ Risk Score: {risk_score}/100")
    
    print("\n" + "=" * 80)
    print("✅ Test Complete!")
    print("=" * 80)

if __name__ == "__main__":
    test_video_analyzer()
