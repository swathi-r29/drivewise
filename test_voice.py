"""
Test script to verify pyttsx3 text-to-speech is working
"""

try:
    import pyttsx3
    print("✅ pyttsx3 is installed")
    
    # Initialize engine
    engine = pyttsx3.init()
    print("✅ TTS engine initialized")
    
    # Set properties
    engine.setProperty('rate', 150)
    engine.setProperty('volume', 0.9)
    print("✅ Engine properties set")
    
    # Test English
    print("\n🔊 Testing English...")
    engine.say("Warning! Fatigue detected. Take a break!")
    engine.runAndWait()
    print("✅ English test complete")
    
    # Test Hindi
    print("\n🔊 Testing Hindi...")
    engine.say("चेतावनी! थकान का पता चला! आराम करें!")
    engine.runAndWait()
    print("✅ Hindi test complete")
    
    # Test Telugu
    print("\n🔊 Testing Telugu...")
    engine.say("హెచ్చరిక! అలసట కనిపించింది! విశ్రాంతి తీసుకోండి!")
    engine.runAndWait()
    print("✅ Telugu test complete")
    
    print("\n✅ All voice tests completed successfully!")
    print("If you heard the voice alerts, pyttsx3 is working correctly.")
    
except ImportError:
    print("❌ pyttsx3 is NOT installed")
    print("Install it with: pip install pyttsx3")
except Exception as e:
    print(f"❌ Error: {e}")
