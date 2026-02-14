# 🚗 DriveWise Dashboard - Quick Start

## 🚀 Launch Dashboard

```bash
streamlit run dashboard.py
```

The dashboard will open in your browser automatically!

## ✨ Features

### Visual Alerts
- 🟢 LOW risk - Green indicator
- 🟡 MEDIUM risk - Yellow indicator  
- 🟠 HIGH risk - Orange indicator
- 🔴 CRITICAL risk - Red alert

### Audio Alerts (Regional Language Support)
- English (default)
- Hindi
- Telugu
- Tamil
- Kannada

### Real-Time Detection
- ✅ Face detection
- 👁️ Eye tracking (open/closed)
- 🥱 Yawn detection
- 😴 Drowsiness monitoring
- 🎭 Behavior classification
- 📈 Risk scoring (0-100%)
- 🎯 Driving score

### Alerts Triggered
- "NO DRIVER DETECTED!" - When driver leaves seat
- "DROWSINESS ALERT!" - When eyes closed >1 second
- "FATIGUE DETECTED!" - When yawning detected
- "DISTRACTION ALERT!" - When phone usage detected

## 📊 Dashboard Sections

1. **Live Monitoring** - Real-time webcam feed with detections
2. **Alerts Panel** - Recent alerts with timestamps
3. **Risk Score** - Current risk level (LOW/MEDIUM/HIGH/CRITICAL)
4. **Driving Score** - Score out of 100
5. **Status Indicators** - Face, Eyes, Yawn, Behavior
6. **Session Stats** - Duration, frames, alert count
7. **Session Report** - Final scores and recommendations

## 🎮 Controls

- **▶️ Start Monitoring** - Begin live monitoring
- **⏹️ Stop** - Stop monitoring
- **📊 Generate Report** - View session summary

## ⚙️ Settings (Sidebar)

- **Alert Language** - Choose regional language
- **Alert Sensitivity** - Adjust detection sensitivity
- **Enable Audio Alerts** - Toggle audio on/off

## 🎯 How to Use

1. Click "▶️ Start Monitoring"
2. Position yourself in front of webcam
3. System will detect:
   - Your face
   - Eye status (open/closed)
   - Yawning
   - Drowsiness
4. Alerts will appear when risks detected
5. Audio warnings will play (if enabled)
6. Click "📊 Generate Report" to see summary

## 📸 What You'll See

- Green box around your face
- Blue boxes around eyes
- Eye status: "👁️ Open" or "😴 Closed"
- Yawn status: "🥱 Yes" or "✅ No"
- Risk score with color indicator
- Driving score (starts at 100, deductions for violations)
- Visual alerts in red boxes

## 🚨 Alert Examples

**Drowsiness Alert**:
```
🚨 DROWSINESS ALERT!
Risk: 90% [CRITICAL]
Score: -20 points
Audio: "Critical alert! Driver appears drowsy!"
```

**Yawn Alert**:
```
⚠️ FATIGUE DETECTED!
Risk: 70% [HIGH]
Score: -10 points
Audio: "Warning! Fatigue detected. Take a break!"
```

## ✅ All Requirements Met

- ✅ Visual alerts (on-screen notifications)
- ✅ Audio alerts (text-to-speech)
- ✅ Regional language support
- ✅ Yawn detection
- ✅ Drowsiness detection
- ✅ Real-time monitoring
- ✅ Risk assessment
- ✅ Driving score
- ✅ Session reports

Ready to demo! 🎉
