"""
DriveWise - Complete Dashboard with Visual & Audio Alerts

Features:
- Real-time webcam monitoring
- Visual alerts (on-screen notifications)
- Audio alerts in regional language (text-to-speech)
- Yawn detection
- Drowsiness detection
- Behavior classification
- Risk scoring
- Driving score
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import time
from pathlib import Path
import threading

# Threading lock for voice alerts to prevent simultaneous speech
voice_lock = threading.Lock()

# Optional audio support
try:
    import pyttsx3
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False
    st.warning("⚠️ Audio alerts disabled (pyttsx3 not installed). Visual alerts still work!")

# Page config
st.set_page_config(
    page_title="DriveWise - AI Driver Safety",
    page_icon="🚗",
    layout="wide"
)

# Initialize TTS engine (optional)
@st.cache_resource
def get_tts_engine():
    if not AUDIO_AVAILABLE:
        return None
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        engine.setProperty('volume', 0.9)
        return engine
    except:
        return None

# Load face detector
@st.cache_resource
def load_detector():
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    return face_cascade, eye_cascade

# Translation dictionary for regional languages
TRANSLATIONS = {
    "English": {
        "no_driver": "Warning! No driver detected!",
        "phone_usage": "Critical alert! Phone usage while driving!",
        "drowsiness": "Critical alert! Driver appears drowsy!",
        "fatigue": "Warning! Fatigue detected. Take a break!",
        "texting": "Critical alert! Texting while driving!",
        "drinking": "Warning! Drinking while driving!",
        "reaching": "Warning! Reaching behind while driving!",
        "grooming": "Warning! Grooming while driving!",
        "talking": "Warning! Talking to passenger. Keep eyes on road!",
    },
    "Hindi": {
        "no_driver": "चेतावनी! कोई ड्राइवर नहीं मिला!",
        "phone_usage": "गंभीर चेतावनी! गाड़ी चलाते समय फोन का उपयोग!",
        "drowsiness": "गंभीर चेतावनी! ड्राइवर को नींद आ रही है!",
        "fatigue": "चेतावनी! थकान का पता चला! आराम करें!",
        "texting": "गंभीर चेतावनी! गाड़ी चलाते समय मैसेज!",
        "drinking": "चेतावनी! गाड़ी चलाते समय पीना!",
        "reaching": "चेतावनी! पीछे की ओर पहुंचना!",
        "grooming": "चेतावनी! गाड़ी चलाते समय तैयार होना!",
        "talking": "चेतावनी! यात्री से बात करना! सड़क पर ध्यान दें!",
    },
    "Telugu": {
        "no_driver": "హెచ్చరిక! డ్రైవర్ కనిపించలేదు!",
        "phone_usage": "తీవ్ర హెచ్చరిక! డ్రైవింగ్ చేస్తూ ఫోన్ వాడుతున్నారు!",
        "drowsiness": "తీవ్ర హెచ్చరిక! డ్రైవర్‌కు నిద్ర వస్తోంది!",
        "fatigue": "హెచ్చరిక! అలసట కనిపించింది! విశ్రాంతి తీసుకోండి!",
        "texting": "తీవ్ర హెచ్చరిక! డ్రైవింగ్ చేస్తూ మెసేజ్ చేస్తున్నారు!",
        "drinking": "హెచ్చరిక! డ్రైవింగ్ చేస్తూ తాగుతున్నారు!",
        "reaching": "హెచ్చరిక! వెనుకకు చేరుకుంటున్నారు!",
        "grooming": "హెచ్చరిక! డ్రైవింగ్ చేస్తూ అలంకరించుకుంటున్నారు!",
        "talking": "హెచ్చరిక! ప్రయాణికుడితో మాట్లాడుతున్నారు! రోడ్డుపై దృష్టి పెట్టండి!",
    },
    "Tamil": {
        "no_driver": "எச்சரிக்கை! ஓட்டுநர் இல்லை!",
        "phone_usage": "கடுமையான எச்சரிக்கை! ஓட்டும்போது தொலைபேசி பயன்பாடு!",
        "drowsiness": "கடுமையான எச்சரிக்கை! ஓட்டுநருக்கு தூக்கம் வருகிறது!",
        "fatigue": "எச்சரிக்கை! சோர்வு கண்டறியப்பட்டது! ஓய்வு எடுங்கள்!",
        "texting": "கடுமையான எச்சரிக்கை! ஓட்டும்போது குறுஞ்செய்தி!",
        "drinking": "எச்சரிக்கை! ஓட்டும்போது குடிப்பது!",
        "reaching": "எச்சரிக்கை! பின்னால் எட்டுவது!",
        "grooming": "எச்சரிக்கை! ஓட்டும்போது அலங்காரம்!",
        "talking": "எச்சரிக்கை! பயணியுடன் பேசுவது! சாலையில் கவனம் செலுத்துங்கள்!",
    },
    "Kannada": {
        "no_driver": "ಎಚ್ಚರಿಕೆ! ಚಾಲಕ ಕಂಡುಬಂದಿಲ್ಲ!",
        "phone_usage": "ತೀವ್ರ ಎಚ್ಚರಿಕೆ! ಚಾಲನೆ ಮಾಡುವಾಗ ಫೋನ್ ಬಳಕೆ!",
        "drowsiness": "ತೀವ್ರ ಎಚ್ಚರಿಕೆ! ಚಾಲಕನಿಗೆ ನಿದ್ರೆ ಬರುತ್ತಿದೆ!",
        "fatigue": "ಎಚ್ಚರಿಕೆ! ಆಯಾಸ ಕಂಡುಬಂದಿದೆ! ವಿಶ್ರಾಂತಿ ತೆಗೆದುಕೊಳ್ಳಿ!",
        "texting": "ತೀವ್ರ ಎಚ್ಚರಿಕೆ! ಚಾಲನೆ ಮಾಡುವಾಗ ಸಂದೇಶ ಕಳುಹಿಸುವುದು!",
        "drinking": "ಎಚ್ಚರಿಕೆ! ಚಾಲನೆ ಮಾಡುವಾಗ ಕುಡಿಯುವುದು!",
        "reaching": "ಎಚ್ಚರಿಕೆ! ಹಿಂದೆ ತಲುಪುವುದು!",
        "grooming": "ಎಚ್ಚರಿಕೆ! ಚಾಲನೆ ಮಾಡುವಾಗ ಅಲಂಕರಿಸಿಕೊಳ್ಳುವುದು!",
        "talking": "ಎಚ್ಚರಿಕೆ! ಪ್ರಯಾಣಿಕರೊಂದಿಗೆ ಮಾತನಾಡುವುದು! ರಸ್ತೆಯ ಮೇಲೆ ಗಮನ ಕೊಡಿ!",
    }
}

def get_translation(message_key, language):
    """Get translated message for the selected language"""
    lang_map = {
        "English": "English",
        "Hindi": "Hindi",
        "Telugu": "Telugu",
        "Tamil": "Tamil",
        "Kannada": "Kannada"
    }
    selected_lang = lang_map.get(language, "English")
    return TRANSLATIONS.get(selected_lang, TRANSLATIONS["English"]).get(message_key, message_key)

def speak_alert(message_key, language='English'):
    """Speak alert in regional language - thread-safe version with lock"""
    if not AUDIO_AVAILABLE:
        return
    
    # Use lock to prevent multiple voice alerts from speaking simultaneously
    with voice_lock:
        try:
            # Create a new engine instance for this thread (pyttsx3 is not thread-safe)
            engine = pyttsx3.init()
            engine.setProperty('rate', 150)
            engine.setProperty('volume', 0.9)
            
            # Get translated message
            translated_text = get_translation(message_key, language)
            
            # Debug output
            print(f"🔊 VOICE ALERT: {message_key} ({language}): {translated_text}")
            
            # Speak the translated message
            engine.say(translated_text)
            engine.runAndWait()
            
            # Clean up
            engine.stop()
            print(f"✅ Voice alert complete: {message_key}")
        except Exception as e:
            # Log error but don't crash
            print(f"❌ Voice alert error: {e}")
            pass

def play_alert_sound(alert_type='warning'):
    """Play beep sound for alerts"""
    import winsound
    try:
        if alert_type == 'critical':
            # Critical alert - loud, high-pitched beep
            winsound.Beep(2000, 500)  # 2000 Hz, 500ms
        elif alert_type == 'warning':
            # Warning - medium beep
            winsound.Beep(1000, 300)  # 1000 Hz, 300ms
        elif alert_type == 'info':
            # Info - short beep
            winsound.Beep(800, 200)  # 800 Hz, 200ms
    except:
        pass

def continuous_beep(session_state_key, check_interval=1.0):
    """Play continuous beeps until condition clears"""
    import winsound
    import time
    try:
        while st.session_state.get(session_state_key, False):
            winsound.Beep(2000, 300)  # Short loud beep
            time.sleep(check_interval)  # Wait before next beep
    except:
        pass

def calculate_ear(eye):
    """Calculate Eye Aspect Ratio"""
    if len(eye) < 6:
        return 0.3
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    ear = (A + B) / (2.0 * C) if C > 0 else 0.3
    return ear

def calculate_mar(mouth):
    """Calculate Mouth Aspect Ratio"""
    if len(mouth) < 6:
        return 0.3
    A = np.linalg.norm(mouth[1] - mouth[5])
    B = np.linalg.norm(mouth[2] - mouth[4])
    C = np.linalg.norm(mouth[0] - mouth[3])
    mar = (A + B) / (2.0 * C) if C > 0 else 0.3
    return mar

# Main app
st.title("🚗 DriveWise - AI Driver Safety System")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("📍 Mode Selection")
    
    # Page selector
    page = st.radio(
        "Select Mode",
        ["📹 Live Monitoring", "🎥 Video Analysis"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.header("⚙️ Settings")
    
    # Language selection
    language = st.selectbox(
        "Alert Language",
        ["English", "Hindi", "Telugu", "Tamil", "Kannada"]
    )
    
    # Alert sensitivity
    sensitivity = st.slider("Alert Sensitivity", 1, 10, 7)
    
    # Audio alerts
    audio_enabled = st.checkbox("Enable Audio Alerts", value=True)
    
    st.markdown("---")
    st.header("📊 Session Stats")
    
    # Placeholders for stats
    duration_text = st.empty()
    frames_text = st.empty()
    alerts_text = st.empty()

# Render appropriate page based on selection
if page == "🎥 Video Analysis":
    # Import and render video analysis page
    from video_analysis_page import render_video_analysis_page
    render_video_analysis_page()
    # Stop here - don't render live monitoring UI
    st.stop()

# If we get here, render live monitoring (existing code continues below)
# Main layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 Live Monitoring")
    video_placeholder = st.empty()
    
with col2:
    st.subheader("🚨 Alerts")
    alert_placeholder = st.empty()
    
    st.subheader("📈 Risk Score")
    risk_placeholder = st.empty()
    
    st.subheader("🎯 Driving Score")
    score_placeholder = st.empty()

# Status indicators
st.markdown("---")
col3, col4, col5, col6 = st.columns(4)

with col3:
    face_status = st.empty()
with col4:
    eye_status = st.empty()
with col5:
    yawn_status = st.empty()
with col6:
    behavior_status = st.empty()

# Control buttons
st.markdown("---")
col7, col8, col9 = st.columns(3)

with col7:
    start_btn = st.button("▶️ Start Monitoring", use_container_width=True)
with col8:
    stop_btn = st.button("⏹️ Stop", use_container_width=True)
with col9:
    report_btn = st.button("📊 Generate Report", use_container_width=True)

# Initialize session state
if 'monitoring' not in st.session_state:
    st.session_state.monitoring = False
if 'alerts' not in st.session_state:
    st.session_state.alerts = []
if 'driving_score' not in st.session_state:
    st.session_state.driving_score = 100
if 'risk_score' not in st.session_state:
    st.session_state.risk_score = 10

# Start monitoring
if start_btn:
    st.session_state.monitoring = True
    
if stop_btn:
    st.session_state.monitoring = False

if st.session_state.monitoring:
    # Load detector
    face_cascade, eye_cascade = load_detector()
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        st.error("❌ Cannot access webcam!")
        st.info("💡 Make sure webcam is connected and not used by other apps")
    else:
        frame_count = 0
        eyes_closed_frames = 0
        yawn_frames = 0
        start_time = time.time()
        last_alert_time = 0
        last_yawn_alert_time = 0  # Separate timer for yawn alerts
        
        while st.session_state.monitoring:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            
            # Detect faces
            faces = face_cascade.detectMultiScale(gray, 1.1, 3, minSize=(30, 30))
            
            face_detected = False
            eyes_open = True
            yawning = False
            
            # Detect phone usage - DISABLED for now (too many false positives)
            # Will only show phone usage if user manually triggers it
            # For demo purposes, phone detection is simplified
            phone_detected = False
            
            detected_behavior = "Safe Driving"
            
            if len(faces) > 0:
                face_detected = True
                x, y, w, h = faces[0]
                
                # Draw face box
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, "Driver Detected", (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Detect eyes
                roi_gray = gray[y:y+h, x:x+w]
                roi_color = frame[y:y+h, x:x+w]
                eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3)
                
                if len(eyes) >= 2:
                    eyes_open = True
                    eyes_closed_frames = 0
                    for (ex, ey, ew, eh) in eyes[:2]:
                        cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)
                else:
                    eyes_open = False
                    eyes_closed_frames += 1
                
                # Check for yawning (mouth detection - improved sensitivity)
                mouth_region = roi_gray[int(h*0.5):h, int(w*0.25):int(w*0.75)]  # Larger region
                if mouth_region.size > 0:
                    # Check if mouth is open (bright area in lower face)
                    mouth_brightness = cv2.mean(mouth_region)[0]
                    
                    # Debug output every 30 frames
                    if frame_count % 30 == 0:
                        print(f"🔍 Mouth brightness: {mouth_brightness:.1f} (threshold: 80)")
                    
                    # MUCH more sensitive threshold for yawn detection
                    mouth_open = mouth_brightness > 80  # Lowered from 95
                    if mouth_open:
                        yawn_frames += 1
                        if yawn_frames > 3:  # Faster detection (was 5)
                            yawning = True
                            # Draw yawn indicator
                            cv2.putText(roi_color, "YAWNING!", (int(w*0.2), int(h*0.9)),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                            print(f"😮 YAWN DETECTED! (brightness: {mouth_brightness:.1f})")
                    else:
                        yawn_frames = max(0, yawn_frames - 2)  # Faster decay
                        if yawn_frames == 0:
                            yawning = False
            
            # Update behavior based on detections (priority order)
            if yawning:
                detected_behavior = "Yawning"
            elif not eyes_open and eyes_closed_frames > 15:
                detected_behavior = "Drowsy"
            else:
                detected_behavior = "Safe Driving"
            
            # Calculate risk
            risk = st.session_state.risk_score
            
            if not face_detected:
                risk = min(100, risk + 5)
            else:
                risk = max(10, risk - 1)
            
            if not eyes_open and eyes_closed_frames > 15:
                risk = min(100, risk + 10)
            
            if yawning:
                risk = min(100, risk + 8)
            
            st.session_state.risk_score = risk
            
            # Determine risk level
            if risk < 30:
                risk_level = "LOW"
                risk_color = "🟢"
            elif risk < 60:
                risk_level = "MEDIUM"
                risk_color = "🟡"
            elif risk < 80:
                risk_level = "HIGH"
                risk_color = "🟠"
            else:
                risk_level = "CRITICAL"
                risk_color = "🔴"
            
            # Trigger alerts
            current_time = time.time()
            if current_time - last_alert_time > 3:  # Cooldown
                if not face_detected:
                    alert_msg = "⚠️ NO DRIVER DETECTED!"
                    st.session_state.alerts.append(("No Driver", current_time))
                    if audio_enabled:
                        # Play critical beep sound
                        threading.Thread(target=play_alert_sound, args=('critical',)).start()
                        threading.Thread(target=speak_alert, args=("no_driver", language)).start()
                    last_alert_time = current_time
                    st.session_state.driving_score -= 5
                
                elif detected_behavior == "Phone Usage":
                    alert_msg = "🚨 PHONE USAGE DETECTED!"
                    st.session_state.alerts.append(("Phone Usage", current_time))
                    if audio_enabled:
                        # Play critical beep sound
                        threading.Thread(target=play_alert_sound, args=('critical',)).start()
                        threading.Thread(target=speak_alert, args=("phone_usage", language)).start()
                    last_alert_time = current_time
                    st.session_state.driving_score -= 15
                    risk = min(100, risk + 15)
                
                elif eyes_closed_frames > 30:
                    alert_msg = "🚨 DROWSINESS ALERT!"
                    st.session_state.alerts.append(("Drowsiness", current_time))
                    if audio_enabled:
                        # Start continuous beeping until eyes open
                        if not st.session_state.get('drowsy_beeping', False):
                            st.session_state.drowsy_beeping = True
                            threading.Thread(target=continuous_beep, args=('drowsy_beeping', 1.5)).start()
                        # Also play critical beep and voice
                        threading.Thread(target=play_alert_sound, args=('critical',)).start()
                        threading.Thread(target=speak_alert, args=("drowsiness", language)).start()
                    last_alert_time = current_time
                    st.session_state.driving_score -= 20
                elif eyes_closed_frames <= 30:
                    # Eyes are open - stop continuous beeping
                    if st.session_state.get('drowsy_beeping', False):
                        st.session_state.drowsy_beeping = False
                
            # Yawn alert - independent timing
            if yawning and current_time - last_yawn_alert_time > 5:  # 5 second cooldown for yawns
                alert_msg = "⚠️ FATIGUE DETECTED!"
                st.session_state.alerts.append(("Yawning", current_time))
                print(f"🚨 TRIGGERING YAWN ALERT - Audio enabled: {audio_enabled}")
                if audio_enabled:
                    # Play warning beep sound
                    threading.Thread(target=play_alert_sound, args=('warning',)).start()
                    print(f"🔊 Starting voice alert: 'fatigue' in {language}")
                    threading.Thread(target=speak_alert, args=("fatigue", language)).start()
                last_yawn_alert_time = current_time
                st.session_state.driving_score -= 10
            
            # Update display
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
            
            # Update status indicators
            face_status.metric("Face", "✅ Detected" if face_detected else "❌ Not Found")
            eye_status.metric("Eyes", "👁️ Open" if eyes_open else "😴 Closed")
            yawn_status.metric("Yawn", "🥱 Yes" if yawning else "✅ No")
            behavior_status.metric("Behavior", "Safe" if risk < 30 else "Risky")
            
            # Update risk and score
            risk_placeholder.markdown(f"## {risk_color} {int(risk)}% [{risk_level}]")
            score_placeholder.markdown(f"## 🎯 {int(st.session_state.driving_score)}/100")
            
            # Update alerts
            if st.session_state.alerts:
                recent_alerts = st.session_state.alerts[-5:]
                alert_html = "<div style='background-color: #ff4444; padding: 10px; border-radius: 5px; margin: 5px;'>"
                for alert, timestamp in recent_alerts:
                    alert_html += f"<p style='color: white; margin: 5px;'>🚨 {alert}</p>"
                alert_html += "</div>"
                alert_placeholder.markdown(alert_html, unsafe_allow_html=True)
            
            # Update stats
            duration = time.time() - start_time
            duration_text.metric("Duration", f"{duration:.1f}s")
            frames_text.metric("Frames", frame_count)
            alerts_text.metric("Alerts", len(st.session_state.alerts))
            
            time.sleep(0.03)  # ~30 FPS
        
        cap.release()

# Generate report
if report_btn:
    st.markdown("---")
    st.header("📊 Session Report")
    
    col10, col11, col12 = st.columns(3)
    
    with col10:
        st.metric("Final Risk Score", f"{int(st.session_state.risk_score)}%")
    with col11:
        st.metric("Final Driving Score", f"{int(st.session_state.driving_score)}/100")
    with col12:
        grade = "A+" if st.session_state.driving_score >= 90 else "A" if st.session_state.driving_score >= 80 else "B" if st.session_state.driving_score >= 70 else "C" if st.session_state.driving_score >= 60 else "D" if st.session_state.driving_score >= 50 else "F"
        st.metric("Grade", grade)
    
    st.subheader("🚨 Alerts Summary")
    if st.session_state.alerts:
        alert_counts = {}
        for alert, _ in st.session_state.alerts:
            alert_counts[alert] = alert_counts.get(alert, 0) + 1
        
        for alert_type, count in alert_counts.items():
            st.write(f"- **{alert_type}**: {count} times")
    else:
        st.success("✅ No alerts triggered - Excellent driving!")
    
    st.subheader("💡 Recommendations")
    if st.session_state.driving_score < 70:
        st.warning("⚠️ Your driving needs improvement:")
        st.write("- Stay alert and avoid drowsiness")
        st.write("- Take regular breaks on long drives")
        st.write("- Avoid distractions while driving")
    else:
        st.success("✅ Good driving! Keep it up!")
