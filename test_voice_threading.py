"""
Test the fixed voice alert system with threading
"""

import threading
import time

# Import the translation system
TRANSLATIONS = {
    "English": {
        "no_driver": "Warning! No driver detected!",
        "phone_usage": "Critical alert! Phone usage while driving!",
        "drowsiness": "Critical alert! Driver appears drowsy!",
        "fatigue": "Warning! Fatigue detected. Take a break!",
    },
    "Hindi": {
        "no_driver": "चेतावनी! कोई ड्राइवर नहीं मिला!",
        "phone_usage": "गंभीर चेतावनी! गाड़ी चलाते समय फोन का उपयोग!",
        "drowsiness": "गंभीर चेतावनी! ड्राइवर को नींद आ रही है!",
        "fatigue": "चेतावनी! थकान का पता चला! आराम करें!",
    }
}

def get_translation(message_key, language):
    """Get translated message for the selected language"""
    return TRANSLATIONS.get(language, TRANSLATIONS["English"]).get(message_key, message_key)

def speak_alert(message_key, language='English'):
    """Speak alert in regional language - thread-safe version"""
    try:
        import pyttsx3
        # Create a new engine instance for this thread
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        engine.setProperty('volume', 0.9)
        
        # Get translated message
        translated_text = get_translation(message_key, language)
        
        print(f"🔊 Speaking ({language}): {translated_text}")
        
        # Speak the translated message
        engine.say(translated_text)
        engine.runAndWait()
        
        # Clean up
        engine.stop()
        print(f"✅ Finished speaking: {message_key}")
    except Exception as e:
        print(f"❌ Voice alert error: {e}")

# Test 1: Single alert
print("=" * 80)
print("TEST 1: Single Voice Alert (English)")
print("=" * 80)
speak_alert("fatigue", "English")
time.sleep(1)

# Test 2: Multiple alerts in threads (simulating real dashboard)
print("\n" + "=" * 80)
print("TEST 2: Multiple Alerts in Threads (like dashboard)")
print("=" * 80)

thread1 = threading.Thread(target=speak_alert, args=("drowsiness", "English"))
thread2 = threading.Thread(target=speak_alert, args=("fatigue", "Hindi"))

thread1.start()
time.sleep(0.5)  # Small delay
thread2.start()

thread1.join()
thread2.join()

print("\n" + "=" * 80)
print("✅ All tests complete!")
print("If you heard the voice alerts, the fix is working!")
print("=" * 80)
