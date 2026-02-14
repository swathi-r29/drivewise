"""
DriveWise - Multi-Language Alert System Demo

This demonstrates the regional language support for voice alerts.
All alerts are translated and spoken in the user's selected language.
"""

# Translation dictionary (same as in dashboard.py)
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
    },
    "Telugu": {
        "no_driver": "హెచ్చరిక! డ్రైవర్ కనిపించలేదు!",
        "phone_usage": "తీవ్ర హెచ్చరిక! డ్రైవింగ్ చేస్తూ ఫోన్ వాడుతున్నారు!",
        "drowsiness": "తీవ్ర హెచ్చరిక! డ్రైవర్‌కు నిద్ర వస్తోంది!",
        "fatigue": "హెచ్చరిక! అలసట కనిపించింది! విశ్రాంతి తీసుకోండి!",
    },
    "Tamil": {
        "no_driver": "எச்சரிக்கை! ஓட்டுநர் இல்லை!",
        "phone_usage": "கடுமையான எச்சரிக்கை! ஓட்டும்போது தொலைபேசி பயன்பாடு!",
        "drowsiness": "கடுமையான எச்சரிக்கை! ஓட்டுநருக்கு தூக்கம் வருகிறது!",
        "fatigue": "எச்சரிக்கை! சோர்வு கண்டறியப்பட்டது! ஓய்வு எடுங்கள்!",
    },
    "Kannada": {
        "no_driver": "ಎಚ್ಚರಿಕೆ! ಚಾಲಕ ಕಂಡುಬಂದಿಲ್ಲ!",
        "phone_usage": "ತೀವ್ರ ಎಚ್ಚರಿಕೆ! ಚಾಲನೆ ಮಾಡುವಾಗ ಫೋನ್ ಬಳಕೆ!",
        "drowsiness": "ತೀವ್ರ ಎಚ್ಚರಿಕೆ! ಚಾಲಕನಿಗೆ ನಿದ್ರೆ ಬರುತ್ತಿದೆ!",
        "fatigue": "ಎಚ್ಚರಿಕೆ! ಆಯಾಸ ಕಂಡುಬಂದಿದೆ! ವಿಶ್ರಾಂತಿ ತೆಗೆದುಕೊಳ್ಳಿ!",
    }
}

def get_translation(message_key, language):
    """Get translated message for the selected language"""
    return TRANSLATIONS.get(language, TRANSLATIONS["English"]).get(message_key, message_key)

# Demo: Show how alerts appear in different languages
print("=" * 80)
print("DriveWise Multi-Language Alert System")
print("=" * 80)
print()

alert_types = ["no_driver", "phone_usage", "drowsiness", "fatigue"]
languages = ["English", "Hindi", "Telugu", "Tamil", "Kannada"]

for alert in alert_types:
    print(f"\n📢 Alert Type: {alert.upper().replace('_', ' ')}")
    print("-" * 80)
    for lang in languages:
        translated = get_translation(alert, lang)
        print(f"  {lang:10s}: {translated}")

print("\n" + "=" * 80)
print("✅ All alerts are automatically translated and spoken in the selected language!")
print("=" * 80)
